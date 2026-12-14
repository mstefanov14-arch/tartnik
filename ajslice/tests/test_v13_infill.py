"""
v1.3 Builder I — lattice infill in the app (docs/PLAN_v1.3.md §3 item 2; Mike 2026-11-06 01:50, B: the support check may
count real strut drops under a section; nothing else gets looser). Function tests on small SYNTHETIC inputs, one
measurable property each:

* `slicer.support`: the layer below's support region = its section ∪ the printed discs of its drops (ArcR + droplet / 2);
  a section resting on a drop's footprint passes, the same section past footprint + allowed step FAILs, a section over
  empty space FAILs;
* `optimize.infill`: 0 FAIL in its own slice and as its STL reopens (cube and cylinder, presets 300 and 300-LFP), skin
  ≥ 2 lines, outline unchanged, realised density ± 3 points;
* the extra candidate: offered for a thick body, not for a thin one (one line why);
* the app widgets: the controls emit the dict `optimize(infill=…)` takes; the cut-away shows the struts at mid height.

The infill bodies are 0.9 mm across × 0.45 mm tall (a 2 mm cube is 1,000 layers of 2 µm: many minutes per slice; the
method is the same on every layer, ours).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Point, box

from ajslice.model import ProcessProfile
from ajslice.optimize import infill as I
from ajslice.optimize.contracts import SectionStack
from ajslice.slicer import support as SUP


@pytest.fixture(scope="module")
def lfp():
    return ProcessProfile.from_nozzle("300-LFP")


@pytest.fixture(scope="module")
def p300():
    return ProcessProfile.from_nozzle(300)


def _stack(secs, dz: float = 0.002, name: str = "Body") -> SectionStack:
    return SectionStack(sections=list(secs), z_mm=[(k + 0.5) * dz for k in range(len(secs))], layer_height_mm=dz,
                        name=name)


def _disc(r_um: float, x_um: float = 0.0, y_um: float = 0.0):
    return Point(x_um / 1000.0, y_um / 1000.0).buffer(r_um / 1000.0, quad_segs=32)


# --------------------------------------------------------------------------- #
# slicer.support — the one counting change
# --------------------------------------------------------------------------- #
def test_support_region_adds_the_printed_disc_of_each_drop_below():
    d = 0.03
    sec = _disc(16.0)
    drop = SUP._Item("P000", Point(0, 0), 0.016, False, True)          # a column drop: ArcR 16 µm
    path = SUP._Item("W", Point(0, 0), 0.016, True)                    # a path's bead is no drop
    with_drop = SUP._support_region([sec], [drop], d)
    # v1.6 (work-package, M1 — process rule, an R15 pillar prints 55 µm): the printed drop is line / 2 + ArcR − droplet / 2
    # = 27.5 + 16 − 15 = 28.5 µm (1.5: ArcR + droplet / 2 = 31 µm)
    assert with_drop.area == pytest.approx(math.pi * 0.0285 ** 2, rel=0.01)
    assert SUP._support_region([sec], [path], d).equals(SUP._section([sec], [path])[0])
    assert SUP._support_region([], [], d) is None


def _pillar_then(top, n_pillar: int = 10, n_top: int = 4, r_um: float = 16.0):
    """A vertical Ø32 µm pillar (the slicer makes it one column of drops), then `top` (a section) on n_top layers."""
    return _stack([_disc(r_um)] * n_pillar + [top] * n_top, name="Post")


def _support_fail_layers(res) -> list:
    return sorted({f.k for f in res.plan.flags if f.code == "SUPPORT" and f.severity.value == "fail"})


def test_a_section_resting_on_a_drops_printed_footprint_passes(lfp):
    """A Ø60 µm cap on a Ø32 µm pillar: 14 µm past the pillar's own section (a flat overhang until 1.3), within its
    printed drop (ArcR 16 µm + droplet / 2 = 31 µm) — supported now."""
    from ajslice.pipeline import slice_sections
    res = slice_sections(_pillar_then(_disc(30.0)), lfp, name="Post")
    assert any(c.k_start == 0 for c in res.plan.columns)                # the pillar is a column of drops
    assert _support_fail_layers(res) == []


def test_the_same_section_past_the_footprint_and_the_step_still_fails(lfp):
    """The cap 31 µm + the allowed step (1.40 µm at 55°) + 4 µm wide: beyond the printed drop by more than the step."""
    from ajslice.pipeline import slice_sections
    step_um = lfp.layer_height_um / math.tan(math.radians(lfp.critical_angle_deg))
    res = slice_sections(_pillar_then(_disc(31.0 + step_um + 4.0)), lfp, name="Post")
    assert 10 in _support_fail_layers(res)


def test_a_section_over_empty_space_still_fails(lfp):
    """A disc 300 µm beside the pillar, with nothing under it."""
    from ajslice.pipeline import slice_sections
    top = shapely.union_all([_disc(16.0), _disc(30.0, 300.0)])
    res = slice_sections(_pillar_then(top), lfp, name="Post")
    assert 10 in _support_fail_layers(res)
    rec = res.support.layers[10]
    assert "floating" in rec.spot_kind


# --------------------------------------------------------------------------- #
# optimize.infill — the parts
# --------------------------------------------------------------------------- #
def test_closing_plan_leaves_cover_the_top_and_stay_apart(lfp, p300):
    """The leaf field: square grid of pitch q whose printed drops reach every point within the allowed step, the leaves
    apart, each split's children ending apart from their post (beyond one droplet, the slicer's tracker reach).

    v1.6 WP-A3 (2026-11-10, dated edit; Mike: "fix lattice infill now in wave 1", the brief's "keep apart_mm and the
    cover rule, computed with the printed radius"): a drop prints one line (M1 through D1: 27.5 µm at 300), not
    ArcR + droplet / 2, so leaves all alike cannot cover the top; the leaves are an A/B checkerboard (`leaf_field`): the
    A's widen to `gap` from the B's discs, the B's print one line. Was: q / √2 ≤ r + droplet / 2 + 0.75 L and
    2 r + gap ≤ q for one leaf radius r, each widening ≤ droplet / 2 + 0.75 L. Now: what the A's at their cap and the
    B's printed lines leave open is ≤ 0.75 L (the cover share kept), the A's apart from the B's by the gap, and the A's
    widen ≤ one step L of printed radius per layer."""
    for prof in (lfp, p300):
        r_d, r_p = I.strut_radii(prof)
        L = prof.layer_height_mm / math.tan(math.radians(prof.critical_angle_deg))
        for rho in (0.10, 0.15, 0.20, 0.30):
            a = I.solve_infill_width("node", rho, prof)["a_mm"]
            qf, phi = I.post_grid("node")
            plan = I.closing_plan(qf * a, phi, prof, r_d, L)
            assert plan is not None
            q, r = plan["q_leaf"], plan["r_leaf"]
            assert plan["residual"] <= I.COVER_STEP_SHARE * L + 1e-12
            assert I.leaf_field(q, prof, r_d)["residual"] == plan["residual"]
            s = I.DISC_POLY_SCALE
            assert (r * s + r_d * s + I.APART_GAP_MM <= q + 1e-12) or r <= r_p + 1e-12
            for kind, qq, _phi, m in plan["splits"]:
                assert qq / (2 * math.sqrt(2)) >= I.apart_mm(prof, r_d) - 1e-12
                assert qq / (2 * math.sqrt(2)) / m <= L + 1e-12            # the children lean at ≥ the angle
            prev = plan["r_b"]
            for rr in plan["radii"]:                                      # each widening carried by the drop below
                assert rr - prev <= L + 1e-12
                prev = rr


def test_balance_drops_a_strut_that_would_join_a_post_from_one_side():
    """Two struts joining a post from opposite sides stay; one alone is cut short of it (the post's section would
    shift and the slicer's column jump)."""
    r = 0.016
    rows = [[5, 0.0, 0.0, 0, r, 1], [5, 0.010, 0.0, 1, r, 0], [5, -0.010, 0.0, 2, r, 0],     # balanced pair
            [5, 0.300, 0.0, 3, r, 1], [5, 0.310, 0.0, 4, r, 0]]                              # one-sided
    D = np.array(rows, dtype=float)
    keep = I._balance(D, [None] * 10, I.APART_GAP_MM)
    assert list(keep) == [True, True, True, True, False]


def test_clamp_self_supporting_still_cuts_density_rising_up():
    assert list(I.clamp_self_supporting([0.1, 0.3], 0.002, 0.0014)) == [0.1, 0.1]


def test_dict_spec_from_the_app(lfp):
    assert I.infill_options({"cell": "node", "density": 0.2, "skin_lines": 3}) == \
        {"cell": "node", "density": 0.2, "skin_lines": 3}
    assert I.infill_options({"cell": "off"}) is None
    assert I.parse_infill_spec({"cell": "diamond", "density": 15}) == ("diamond", 0.15)
    assert I.infill_options("node:15")["skin_lines"] == I.DEFAULT_SKIN_LINES
    with pytest.raises(ValueError):
        I.infill_options({"cell": "node", "density": 0.15, "skin_lines": 0})


def test_report_line_is_one_short_line():
    info = {"cell": "node", "density_asked": 0.15, "realised_density": 0.142, "material_saved": 0.71}
    line = I.report_line(info)
    # v1.4 (gate check, 2026-11-08, dated edit): "as printed", so it is not read against the pane's Material × score
    # (design shapes).  Was: "node 15 % → 14.2 % realised · material saved 71 % (est.)".
    assert line == "node 15 % → 14.2 % realised · 71 % less material as printed (est.)"
    assert len(line) <= 100 and "(ours)" not in line


# --------------------------------------------------------------------------- #
# optimize.infill — the bodies (0 FAIL in the slice and as the STL reopens)
# --------------------------------------------------------------------------- #
W_MM, H_MM = 0.9, 0.45
_CACHE: dict = {}


def _body(shape: str):
    return box(-W_MM / 2, -W_MM / 2, W_MM / 2, W_MM / 2) if shape == "cube" else \
        Point(0, 0).buffer(W_MM / 2, quad_segs=32)


def _fill(prof, shape: str, density: float = 0.15, cell: str = "node"):
    key = (prof.preset_label or str(prof.nozzle_um), prof.critical_angle_deg, shape, density, cell)
    if key not in _CACHE:
        st = _stack([_body(shape)] * int(round(H_MM / prof.layer_height_mm)))
        _CACHE[key] = (st,) + I.fill_with_lattice(st, prof, cell=cell, density=density)
    return _CACHE[key]


@pytest.mark.parametrize("shape", ["cube", "cylinder"])
@pytest.mark.parametrize("preset", ["300", "300-LFP"])
def test_skin_and_outline(lfp, p300, preset, shape):
    prof = lfp if preset == "300-LFP" else p300
    st, new, rep = _fill(prof, shape)
    assert not new.meta["infill"].get("skipped"), new.meta["infill"].get("skipped")
    w = 2 * prof.line_width_mm
    for k in range(0, new.n_layers, 9):
        s0, s1 = st.sections[k], new.sections[k]
        void = s0.difference(s1)
        assert void.difference(s0.buffer(-w * (1 - 1e-6), quad_segs=16)).area < 1e-9, k      # skin ≥ 2 lines
        ext0 = shapely.union_all([shapely.Polygon(p.exterior) for p in shapely.get_parts(s0)])
        ext1 = shapely.union_all([shapely.Polygon(p.exterior) for p in shapely.get_parts(s1)])
        assert ext0.intersection(ext1).area / ext0.union(ext1).area >= 0.99                    # outline unchanged
    assert new.meta["infill"]["material_saved"] > 0.1


@pytest.mark.slow
@pytest.mark.parametrize("shape", ["cube", "cylinder"])
@pytest.mark.parametrize("preset", ["300", "300-LFP"])
def test_0_fail_in_its_own_slice_and_as_its_stl_reopens(lfp, p300, preset, shape):
    from ajslice.optimize import stack as S
    from ajslice.optimize.repair import fail_layers
    from ajslice.pipeline import slice_sections
    prof = lfp if preset == "300-LFP" else p300
    st, new, rep = _fill(prof, shape)
    assert fail_layers(slice_sections(new, prof, name="Body")) == []
    assert fail_layers(slice_sections(S.plain_stack(new, prof), prof, name="Body")) == []


@pytest.mark.parametrize("density", [0.10, 0.20])
def test_realised_density_within_3_points(lfp, density):
    """On a 1.2 mm cube × 0.6 mm (at 10 % the cell is 386 µm: the 0.9 mm body holds less than one, ours)."""
    st = _stack([box(-0.6, -0.6, 0.6, 0.6)] * 300)
    new, rep = I.fill_with_lattice(st, lfp, cell="node", density=density)
    info = new.meta["infill"]
    assert abs(info["realised_density"] - density) <= 0.03, info["realised_density"]
    assert abs(I.solve_infill_width("node", density, lfp)["realised"] - density) <= 0.005 * density + 1e-9


# --------------------------------------------------------------------------- #
# the extra candidate
# --------------------------------------------------------------------------- #
@pytest.mark.slow
def test_infill_candidate_for_a_thick_body_not_for_a_thin_one(p300):
    st = _stack([_body("cube")] * int(round(H_MM / p300.layer_height_mm)))
    cand, why = I.infill_candidate(st, p300, spec={"cell": "node", "density": 0.15, "skin_lines": 2})
    assert cand is not None, why
    assert cand.name == "Lattice infill (node, 15 %)" and cand.metrics.fail_layers == 0
    ring = Point(0, 0).buffer(0.45, quad_segs=32).difference(Point(0, 0).buffer(0.3, quad_segs=32))
    thin = _stack([ring] * 100)
    cand, why = I.infill_candidate(thin, p300, spec={"cell": "node", "density": 0.15, "skin_lines": 2})
    assert cand is None and why.startswith("Lattice infill: not offered") and len(why) <= 100 and "\n" not in why


def test_optimize_offers_the_infill_candidate_only_when_it_is_given(monkeypatch, p300):
    """`candidates.optimize(…, infill=…)`: the non-articulated hunk calls `infill_candidate` with the spec and adds what
    it returns (a stand-in here: the real one is tested above); no spec → not called; a refusal → one line in the notes."""
    from ajslice.optimize import candidates as CD
    calls = []

    def fake(base, profile, *, spec=True, intent="solid", name=None, cancel=None, base_reports=None):
        calls.append(spec)
        return None, "Lattice infill: not offered — walls thinner than 226 µm leave no room inside the skin"
    monkeypatch.setattr(I, "infill_candidate", fake)
    st = _stack([box(-0.2, -0.2, 0.2, 0.2)] * 30)
    out = CD.optimize(st, p300, intent="solid", target_height_mm=None, max_width_mm=None,
                      infill={"cell": "node", "density": 0.15, "skin_lines": 2}, max_candidates=1)
    assert calls == [{"cell": "node", "density": 0.15, "skin_lines": 2}]
    assert any(s.get("chain") == "Lattice infill" and "not offered" in s.get("text", "") for s in out.skipped)
    calls.clear()
    CD.optimize(st, p300, intent="solid", target_height_mm=None, max_width_mm=None, max_candidates=1)
    assert calls == []


# --------------------------------------------------------------------------- #
# the app widgets (offscreen Qt)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def qapp():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_infill_controls_emit_the_dict_optimize_takes(qapp):
    from ajslice.gui.infill_controls import InfillControls
    w = InfillControls()
    got = []
    w.changed.connect(got.append)
    assert w.value() is None and not w.density.isEnabled()              # Off by default
    w.cell.set_current("node", emit=True)
    assert got[-1] == {"cell": "node", "density": 0.15, "skin_lines": 2} and w.density.isEnabled()
    w.density.setValue(20)
    w.skin.setValue(3)
    assert got[-1] == {"cell": "node", "density": 0.2, "skin_lines": 3} == w.value()
    w.cell.set_current("diamond", emit=True)
    assert got[-1]["cell"] == "diamond"
    w.cell.set_current("off", emit=True)
    assert got[-1] is None
    assert w.density.minimum() == 10 and w.density.maximum() == 30
    w.set_value({"cell": "node", "density": 0.25, "skin_lines": 4})
    assert w.value() == {"cell": "node", "density": 0.25, "skin_lines": 4}
    for lab in (w.title.text(), w.density_label.text(), w.skin_label.text()):
        assert len(lab.split()) <= 6


def test_cutaway_shows_the_struts_at_mid_height(qapp, p300):
    from PySide6.QtGui import QColor, QImage
    from ajslice.gui import tokens as T
    from ajslice.gui.cutaway import CutawayView
    st, new, rep = _fill(p300, "cube")
    v = CutawayView(new, theme="dark")
    v.resize(400, 300)
    lo, hi = new.meta["infill"]["lattice_body_layers"]
    assert v.layer() == (lo + hi) // 2                                    # opens at the middle of the lattice
    assert len(v.strut_parts()) >= 10                                     # posts and struts in the cut
    assert "struts" in v.caption.text()
    v.canvas.resize(400, 280)                                             # (not shown: give the canvas its size)
    img = QImage(v.canvas.size(), QImage.Format.Format_ARGB32)
    v.canvas.render(img)
    acc = QColor(T.palette("dark")["accent_text"][:7])
    hits = sum(1 for x in range(0, img.width(), 2) for y in range(0, img.height(), 2)
               if QColor(img.pixel(x, y)).rgb() == acc.rgb())
    assert hits > 20                                                      # drawn in the accent colour
    v.set_layer(2)                                                        # a solid bottom layer: no strut
    assert v.strut_parts() == [] and v.layer() == 2
