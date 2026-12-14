"""
v1.6 — closeness is the deviation of what PRINTS from the model's skin (the original STL's skin,
scaled, and what printed outside that ghost mapped).

* `optimize.metrics.deviation`: per sampled layer, the deposit (`review.deposit`, the one deposit model, M1) against
  the model's section — the largest and 95th-percentile jut (µm), the share of the model's area printed outside it,
  the share left unprinted (ours);
* `metrics.compare` carries it (`deviation_of`) when it has the candidate's own slice; `deviation_rank` is the key
  that leads the ranking (wired in `candidates._rank_key`);
* *Find a size*: 1.5's rule decides a pass (`find_size.shape_passes`; 2026-11-11, the rule of 14:08:
  "nothing in 1.6 may lose a 1.5 capability"); the deviation warns past `OUTSIDE_MAX` / `UNPRINTED_MAX` [ASSUMED
  warning limits] and *Use this size* prefers the pass that prints least outside (`SizeSearch.pick`);
* the compare cards' line and the build-up view's map (`viewdata.OutsideMap`; the GL test needs xvfb).

Every model is SYNTHETIC: `fixtures/synthetic_v160/SYNTH_v160_mug.stl` (a cup), `SYNTH_v160_mushroom.stl`,
`fixtures/optimizer/synthetic/SYNTH_mushroom.stl` (test_v15_sizes' mushroom) and `SYNTH_holder3`, a thin-walled holder
with three slots made below.  New rules are tested at presets 300, 300-LFP and 300-NMC (M3).  Numbers are ours.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import shapely
import shapely.affinity
import trimesh

from ajslice.model import ProcessProfile
from ajslice.optimize import find_size as FS
from ajslice.optimize import metrics as MX
from ajslice.optimize.contracts import Candidate, SectionStack
from ajslice.optimize.stack import derive, stack_from_mesh
from ajslice.pipeline import slice_sections

REPO = Path(__file__).resolve().parents[2]
SYN = REPO / "fixtures" / "synthetic_v160"
MUG = SYN / "SYNTH_v160_mug.stl"
MUSHROOM_V160 = SYN / "SYNTH_v160_mushroom.stl"
MUSHROOM_V15 = REPO / "fixtures" / "optimizer" / "synthetic" / "SYNTH_mushroom.stl"
PRESETS = ("300", "300-LFP", "300-NMC")
#: the flat cup: 2 × 2 mm across, 60 µm tall, height scaled on its own (30 / 30 / 17 layers) — its 4 mm wall is
#: 100 µm, about two lines, so the cup prints close to its skin and the filled cup does not
MUG_BOX = (2.0, 2.0, 0.06)


def prof(name: str) -> ProcessProfile:
    return ProcessProfile.from_nozzle(300 if name == "300" else name)


def holder3(wall_mm: float = 0.6) -> trimesh.Trimesh:
    """SYNTH_holder3 — a thin-walled holder (SYNTHETIC): a 30 × 10 × 0.5 mm base and four walls `wall_mm` thick and
    11.5 mm tall making three slots.  At 300 µm tall the walls are 15 µm, under one line (55–56 µm)."""
    parts = [trimesh.creation.box(extents=(30.0, 10.0, 0.5),
                                  transform=trimesh.transformations.translation_matrix((0.0, 0.0, 0.25)))]
    slot = (30.0 - 4 * wall_mm) / 3.0
    for i in range(4):
        x = -15.0 + wall_mm / 2.0 + i * (wall_mm + slot)
        parts.append(trimesh.creation.box(extents=(wall_mm, 10.0, 11.5),
                                          transform=trimesh.transformations.translation_matrix((x, 0.0, 6.25))))
    return trimesh.boolean.union(parts, engine="manifold")              # one watertight body


def filled(st: SectionStack) -> SectionStack:
    """The same design with every hole of every layer filled — a cup filled solid."""
    secs = []
    for g in st.sections:
        if g is None or g.is_empty:
            secs.append(g)
            continue
        secs.append(shapely.union_all([shapely.Polygon(p.exterior) for p in shapely.get_parts(g)]))
    return derive(st, sections=secs)


@pytest.fixture(scope="module")
def mug():
    return trimesh.load(str(MUG))


@pytest.fixture(scope="module")
def mug_ref(mug):
    return FS.shape_reference(mug)


# --------------------------------------------------------------------------- #
# the numbers
# --------------------------------------------------------------------------- #
def test_a_solid_block_prints_inside_its_skin_and_the_review_reads_the_same_deposit():
    """D2: a solid block at preset 300 prints inside its outline — nothing outside, a sliver unprinted; and the review's
    "printed outside" is the same number from the same deposit on the same layers (one deposit model)."""
    from ajslice.review import review
    p = prof("300")
    st = stack_from_mesh(trimesh.creation.box(extents=(1.0, 0.8, 0.1)), p, target_height_mm=0.1)
    res = slice_sections(st, p)
    dv = MX.deviation(st, res.plan)
    assert set(dv) >= {"largest_jut_um", "p95_jut_um", "printed_outside", "left_unprinted", "match", "sampled_layers"}
    assert dv["printed_outside"] < 0.01 and dv["left_unprinted"] < 0.02 and dv["largest_jut_um"] < 2.0
    assert dv["match"] == pytest.approx((1 - dv["left_unprinted"]) / (1 + dv["printed_outside"]))
    assert 20 <= len(dv["sampled_layers"]) <= 50
    r = review(res)
    d12 = MX.deviation(st, res.plan, sample_layers=12)
    assert r["sampled_layers"] == d12["sampled_layers"]
    assert r["printed_outside"] == pytest.approx(d12["printed_outside"], rel=1e-9, abs=1e-9)


def test_the_jut_is_the_distance_from_the_model():
    """A deposit square 100 µm wider on one side than the model: the largest jut is 100 µm, the 95th percentile 95 µm
    (the excess is a 100 µm band, its points spread evenly from 0 to 100 µm), printed outside = 100 / 200."""
    M = shapely.box(0.0, 0.0, 0.2, 0.2)
    D = shapely.box(0.0, 0.0, 0.3, 0.2)
    dv = MX.deviation_from_pairs([(D, M, 1.0, None, 0.0)], line_width_mm=0.055)
    assert dv["largest_jut_um"] == pytest.approx(100.0, abs=0.5)
    assert dv["p95_jut_um"] == pytest.approx(95.0, abs=2.5)
    assert dv["printed_outside"] == pytest.approx(0.5) and dv["left_unprinted"] == pytest.approx(0.0)
    # a deposit on a layer the model lacks: all outside, its distance includes the height to the nearest model layer
    dv = MX.deviation_from_pairs([(D, M, 1.0, None, 0.0), (shapely.box(0, 0, 0.2, 0.2), shapely.Polygon(), 1.0, M,
                                                          0.03)], line_width_mm=0.055)
    assert dv["printed_outside"] == pytest.approx((0.02 + 0.04) / 0.04)
    assert dv["largest_jut_um"] == pytest.approx(100.0, abs=0.5)        # 30 µm above the model's top < 100 µm


# --------------------------------------------------------------------------- #
# done-when: the cup filled solid reads far from the model; its silhouette stays over 90 %
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", PRESETS)
def test_a_cup_filled_solid_scores_far_while_its_silhouette_stays_over_90(mug, preset):
    p = prof(preset)
    st = stack_from_mesh(mug, p, box_mm=MUG_BOX, separate_z=True)
    full = filled(st)
    m_cup = MX.compare(st, st, profile=p, result=slice_sections(st, p), with_elements=False)
    m_fill = MX.compare(st, full, profile=p, result=slice_sections(full, p), with_elements=False)
    d_cup, d_fill = MX.deviation_of(m_cup), MX.deviation_of(m_fill)
    assert MX.silhouette_mean(m_fill) > 0.90                            # the silhouette cannot see the filled cup
    assert d_fill["printed_outside"] > 2.5 and d_fill["match"] < 0.35    # … the deviation does (ours: ≈ 3×, 0.23–0.25)
    assert d_fill["largest_jut_um"] > 400.0                             # the cup's middle, ≈ 650 µm from its wall
    assert d_cup["match"] > 0.6 and d_cup["match"] > 2.0 * d_fill["match"]
    assert MX.deviation_rank(m_cup) < MX.deviation_rank(m_fill)          # the cup ranks first by the deviation


# --------------------------------------------------------------------------- #
# done-when: a thin-walled holder prints well over 100 % outside at 300 µm
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", PRESETS)
def test_a_thin_walled_holder_prints_well_over_100_percent_outside_at_300_um(preset):
    from ajslice.review import review
    p = prof(preset)
    st = stack_from_mesh(holder3(), p, target_height_mm=0.3)
    res = slice_sections(st, p)
    dv = MX.deviation(st, res.plan)
    assert dv["printed_outside"] > 1.5, dv                              # walls of 15 µm print one line wide or wider
    assert dv["left_unprinted"] < 0.05
    assert dv["largest_jut_um"] >= (float(p.line_width_um) - 15.0) / 2.0 - 1.0
    # the review's line says it too — lower, as it measures against the plan's design, whose 15 µm walls are already
    # widened to the 30 µm min trace (ours at preset 300: review 150 %, the deviation from the true skin 201 %)
    assert review(res)["printed_outside"] > 1.0
    assert not FS.deviation_ok(dv)                                      # Find a size: a warning at this size


# --------------------------------------------------------------------------- #
# compare: only the candidate's own slice; the ranking key
# --------------------------------------------------------------------------- #
def test_compare_measures_only_its_own_slice():
    """A design scored in another pose (a Jointed design scored as assembled: its slice is laid apart) has no
    deviation; its own slice has one."""
    p = prof("300")
    st = stack_from_mesh(trimesh.creation.box(extents=(0.6, 0.4, 0.04)), p, target_height_mm=0.04)
    res = slice_sections(st, p)
    moved = derive(st, sections=[shapely.affinity.translate(g, 0.5, 0.0) for g in st.sections])
    assert MX.plan_is_of(st, res.plan) and not MX.plan_is_of(moved, res.plan)
    assert MX.deviation_of(MX.compare(st, st, profile=p, result=res, with_elements=False)) is not None
    m = MX.compare(st, moved, profile=p, result=res, with_elements=False)
    assert MX.deviation_of(m) is None and MX.deviation_rank(m) == (1.0,)
    assert MX.metrics_dict(m)["deviation"] is None
    assert MX.metrics_dict(MX.compare(st, st, profile=p, result=res, with_elements=False))["deviation"][
        "printed_outside"] is not None


def test_the_deviation_rank_orders_closer_prints_first_and_ties_go_on():
    def m(match):
        x = MX.Metrics(volume_iou=0.5, silhouette_iou={}, mean_dist_um=0.0, max_dist_um=0.0, volume_ratio=1.0,
                       added_mm3=0.0, removed_mm3=0.0)
        x.deviation = None if match is None else {"match": match}
        return x
    keys = [MX.deviation_rank(m(v)) for v in (0.9, 0.5, None)]
    assert keys == sorted(keys)                                          # closer first, unmeasured last
    assert MX.deviation_rank(m(0.902)) == MX.deviation_rank(m(0.898))    # within DEVIATION_TIE: the next key decides
    assert MX.deviation_rank(m(0.92)) < MX.deviation_rank(m(0.90))


def test_the_new_bars_are_in_the_registry():
    from ajslice.assumptions import find
    for name, mod, val in (("OUTSIDE_MAX", FS.__name__, 100.0), ("UNPRINTED_MAX", FS.__name__, 30.0),
                           ("DEVIATION_TIE", MX.__name__, 1.0)):
        a = find(name, mod)
        assert a is not None and a.value() == pytest.approx(val) and "[ASSUMED]" in a.source and a.unit == "%"


# --------------------------------------------------------------------------- #
# Find a size: 1.5's rule passes, the deviation warns and ranks the passes (2026-11-11)
# --------------------------------------------------------------------------- #
def _cands(stack, res, name="Solid support"):
    from ajslice.optimize.candidates import Candidates
    return Candidates([Candidate(name=name, intent="solid", ops=[], stack=stack, result=res)])


@pytest.mark.parametrize("preset", PRESETS)
def test_find_a_size_passes_a_filled_cup_with_a_warning_and_prefers_the_cup(mug, mug_ref, preset):
    """1.5 passes the filled cup (its outline matches); 1.6 still offers it, with the warning in plain words, and
    *Use this size* prefers the height whose print lies closer to the model, even when it is not the nearest."""
    p = prof(preset)
    kw = {"box_mm": MUG_BOX, "separate_z": True}
    st = stack_from_mesh(mug, p, **kw)
    full = filled(st)
    out = _cands(full, slice_sections(full, p))
    out.shape = FS.probe_shape(out, mug_ref, mug, p, kw)
    filled_row = FS.probe_row(60.0, out)
    sh = out.shape
    assert sh["kept"] > 0.9 and sh["deviation"]["printed_outside"] > FS.OUTSIDE_MAX
    assert filled_row["ok"] is True and not filled_row["shape_lost"]                     # 1.5's verdict, kept
    w = filled_row["warn"]
    assert w.startswith("prints ") and "% outside your model (est.) — material is added outside it" in w
    assert filled_row["text"].startswith("Printable · Solid support · Shape kept:") and " · ▲ prints " in \
        filled_row["text"] and filled_row["text"].endswith("outside your model (est.)")
    assert len(filled_row["text"]) <= 100 and f"Warning: it {w}." in filled_row["tip"] and "(ours)" not in w
    cup = _cands(st, slice_sections(st, p))
    cup.shape = FS.probe_shape(cup, mug_ref, mug, p, kw)
    cup_row = FS.probe_row(50.0, cup)
    assert cup_row["ok"] is True and cup_row["warn"] == "", cup_row
    dl = FS.deviation_line(cup.shape["deviation"])
    assert cup_row["text"] == f"Printable · Solid support · {dl} · {FS.shape_line(cup.shape)}"
    s = FS.SizeSearch(60.0, heights=[50.0, 60.0], layer_um=2.0)
    s.add(filled_row)
    s.add(cup_row)
    assert s.pick()["height_um"] == 50.0 and not s.pick_is_nearest()     # less outside beats nearer
    assert s._nearest_pass()["height_um"] == 60.0                       # (the search itself runs as 1.5's)


def test_the_holder_at_300_um_still_prints_as_it_is_with_the_warning():
    """1.5 offered the thin-walled holder at 300 µm as "prints as it is" (a real probe: no redesign is needed); 1.6
    offers it the same, with the warning that it prints 201 % (ours) outside the model."""
    p = prof("300")
    mesh = holder3()
    out = FS.optimize(FS.ProbeSource(mesh), p, intent="solid", target_height_mm=0.3, probe=True, chain_budget_s=60.0)
    row = FS.probe_row(300.0, out)
    assert len(out) == 0 and FS.prints_as_is(out) and row["as_is"] and row["ok"] is True, row
    assert row["text"].startswith("Prints as it is · Shape kept:") and " · ▲ prints " in row["text"]
    assert row["warn"].startswith("prints ") and row["warn"].endswith("— thin walls print one line wide")
    assert out.shape["deviation"]["printed_outside"] > 1.5 and "Warning: it prints" in row["tip"]


@pytest.mark.parametrize("preset", PRESETS)
def test_the_v15_mushroom_rows_keep_their_verdicts_with_the_deviation_measured(preset):
    """test_v15_sizes' rows with each design's own slice, at the three presets: the model at 100 µm passes (at 300-LFP
    and 300-NMC its beads widen with the layers: 121–164 % outside (ours), a warning, still offered); the one-line
    disc at 12 µm (the Benchy's "solid circle") and the model at 2 µm are still not offered."""
    from ajslice.optimize.candidates import Candidates
    p = prof(preset)
    mush = trimesh.load(str(MUSHROOM_V15))
    ref = FS.shape_reference(mush)
    kw = {"target_height_mm": 0.1}
    st = stack_from_mesh(mush, p, **kw)
    real = _cands(st, slice_sections(st, p))
    real.shape = FS.probe_shape(real, ref, mush, p, kw)
    row = FS.probe_row(100.0, real)
    assert real.shape["deviation"] is not None and row["ok"] is True
    assert bool(row["warn"]) == (not FS.deviation_ok(real.shape["deviation"]))
    n = max(1, int(round(12.0 / float(p.layer_height_um))))
    disc = SectionStack(sections=[shapely.Point(0.0, 0.0).buffer(0.0275)] * n,
                        z_mm=[(k + 0.5) * p.layer_height_mm for k in range(n)], layer_height_mm=p.layer_height_mm)
    sq = _cands(disc, slice_sections(disc, p), name="Solid body")
    sq.shape = FS.probe_shape(sq, ref, mush, p, {"target_height_mm": n * p.layer_height_mm})
    row = FS.probe_row(12.0, sq)
    assert row["ok"] is False and row["shape_lost"]
    for h_um, ok in ((100.0, True), (2.0, False)):                      # "prints as it is": its own slice measured
        out = Candidates([], original={"fail_layers": 0, "warn_layers": 0})
        out.shape = FS.probe_shape(out, ref, mush, p, {"target_height_mm": h_um / 1000.0})
        row = FS.probe_row(h_um, out)
        assert row["as_is"] and row["ok"] is ok, row


def test_the_deviation_never_refuses_what_15_passes():
    """1.5's rule alone decides a pass; the deviation adds a warning past either limit, and none within them."""
    shape = {"kept": 0.9, "top": 0.9, "front": 0.9, "side": 0.9, "deviation": None}
    assert FS.shape_passes(shape) and not FS.shape_passes(dict(shape, kept=0.6))
    for dev, warned in (({"printed_outside": 1.2, "left_unprinted": 0.0, "p95_jut_um": 20.0, "line_um": 55.0,
                          "largest_jut_um": 25.0}, "thin walls print one line wide"),
                        ({"printed_outside": 0.1, "left_unprinted": 0.4}, "leaves 40 % of your model unprinted (est.)"),
                        ({"printed_outside": 1.0, "left_unprinted": 0.3}, "")):                  # (the limits)
        assert FS.shape_passes(dict(shape, deviation=dev))
        w = FS.deviation_warning(dev)
        assert (warned in w) if warned else w == ""
    s = FS.SizeSearch(500.0, heights=[250.0, 500.0, 750.0], layer_um=2.0)  # no measure anywhere: 1.5's pick
    for h in (250.0, 750.0):
        s.add({"height_um": h, "ok": True, "shape": {"kept": 0.9}})
    assert s.pick()["height_um"] == 250.0 and s.pick_is_nearest()


# --------------------------------------------------------------------------- #
# the app: the compare card's two numbers, the build-up view's map
# --------------------------------------------------------------------------- #
def test_the_compare_card_shows_the_two_numbers_in_plain_words():
    pytest.importorskip("PySide6")
    from ajslice.gui import optimizer as OPT
    m = MX.Metrics(volume_iou=0.8, silhouette_iou={"top": 0.9, "front": 0.9, "side": 0.9}, mean_dist_um=1.0,
                   max_dist_um=2.0, volume_ratio=1.2, added_mm3=0.0, removed_mm3=0.0)
    assert not any(t.startswith(OPT.DEVIATION_PREFIX) for _, t in OPT.score_lines(m))     # not measured: no line
    m.deviation = {"largest_jut_um": 41.0, "p95_jut_um": 18.0, "printed_outside": 0.123, "left_unprinted": 0.031,
                   "match": 0.86, "heights": 24}
    lines = [t for _, t in OPT.score_lines(m)]
    # 2026-12-13 (1.9): the first number is the share of what prints that lies outside (0.123 / (0.123 + 1 − 0.031)
    # = 11 %, at most 100 %); it was the area outside ÷ the model's area (12 %), which passed 100 % on thickened designs
    assert lines[1] == "Prints outside 11 % · unprinted 3 % (est.)"     # right after Printable: it leads
    from .test_v13_ui_text import words
    assert words(lines[1]) <= 6
    tip = OPT.deviation_tip(m)
    assert "41 µm" in tip and "18 µm" in tip and "(est." in tip and "(ours)" not in tip
    r = OPT.score_rationale(m)
    assert r.rows[0][0] == "Prints outside" and "41 µm" in r.rows[0][1] and r.rows[1][0] == "Left unprinted"
    assert any(b.startswith("Prints outside / unprinted") for b in r.bullets)


@pytest.mark.parametrize("preset", ("300", "300-NMC"))
def test_the_map_holds_what_prints_outside_the_ghost(preset):
    """`viewdata.OutsideMap` of the holder at 100 µm with its mesh (the ghost): mostly outside, every outline vertex
    with its distance, a prefix per layer, the ramp from the dim to the warm end; a solid block: nothing outside."""
    pytest.importorskip("PySide6")
    from ajslice.gui import viewdata as VD
    from ajslice.pipeline import slice_mesh_obj
    p = prof(preset)
    res = slice_mesh_obj(holder3(), p, target_height_mm=0.1)
    pd = VD.PlanData(res.plan, (), mesh=res.mesh)
    om = pd.outside_map()
    assert om.source == "mesh" and om.printed_outside > 2.0 and om.left_unprinted < 0.05
    assert len(om.pts) == len(om.dist_um) > 0 and len(om.pts) % 2 == 0 and om.count(res.plan.n_layers - 1) == len(om.pts)
    assert all(om.count(k) <= om.count(k + 1) for k in range(res.plan.n_layers - 1)) and om.count(-1) == 0
    assert 0.0 <= float(om.dist_um.min()) and float(om.dist_um.max()) <= om.largest_um + 1e-3
    lw = float(p.line_width_um)
    assert om.largest_um >= (lw - 0.6 / 12.0 * 100.0) / 2.0 - 1.0       # half the bead past a 5 µm wall
    c = VD.view_colors("dark")
    col = om.colors(c)
    from ajslice.gui import tokens as T
    lo, hi = np.array(T.rgbaf(c["outside_low"])), np.array(T.rgbaf(c["outside_high"]))
    assert om.scale_um >= lw                                            # a jut under one line never reads full warm
    t = np.clip(om.dist_um / om.scale_um, 0.0, 1.0)[:, None]
    assert np.allclose(col, lo + (hi - lo) * t, atol=1e-5)
    blk = slice_mesh_obj(trimesh.creation.box(extents=(1.0, 0.8, 0.1)), p, target_height_mm=0.1)
    om2 = VD.PlanData(blk.plan, (), mesh=blk.mesh).outside_map()
    assert om2.printed_outside < 0.25 and om2.left_unprinted < 0.05


def test_the_build_up_view_draws_the_map_with_the_ghost():
    """GL: with the ghost on the view measures between frames, then draws the outlines up to layer k with one ramp
    legend entry and one caption line; the ghost off hides them."""
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    from PySide6 import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from ajslice.gui import view3d as V3
    from ajslice.gui import viewdata as VD
    V3.set_gl_status(None)
    st = V3.gl_status()
    if not st.ok:
        pytest.skip(f"no OpenGL context here ({st.reason}) — run under xvfb-run for the 3D tests")
    from ajslice.pipeline import slice_mesh_obj
    res = slice_mesh_obj(holder3(), prof("300"), target_height_mm=0.1)
    bv = V3.make_buildup_view()
    bv.resize(900, 700)
    bv.show()
    bv.set_plan(VD.PlanData(res.plan, (), mesh=res.mesh))
    bv.set_ghost(True)
    import time
    t0 = time.time()
    while bv.omap is None and time.time() - t0 < 60:
        app.processEvents()
    assert bv.omap is not None and bv.outside.visible()
    k = res.plan.n_layers // 2
    bv.set_layer(k)
    assert bv.outside.drawn() == bv.omap.count(k) > 0
    assert any(e[0] == "ramp" and "printed outside the ghost" in e[2] for e in bv.legend.entries)
    # 2026-12-13 (1.9): the caption gives the share of the print outside the model (at most 100 %), in new words
    assert "of the print lies outside the model" in bv.caption.text() and "(est." in bv.caption.text()
    bv.set_ghost(False)
    assert not bv.outside.visible() and not any(e[0] == "ramp" for e in bv.legend.entries)
    bv.close()


def test_a_used_design_maps_against_the_original_skin(mug):
    """After *Use this design* the build-up's ghost — and the map's numbers — are the ORIGINAL model's scaled skin
    (`viewdata.model_skin`), not the design's own mesh: the filled cup reads ≈ 3× outside against the cup, ≈ 0 against
    itself.  A design printed laid apart keeps its own mesh; a plain slice keeps its mesh."""
    pytest.importorskip("PySide6")
    import types
    from ajslice.gui import viewdata as VD
    from ajslice.optimize.stack import stack_to_mesh
    from ajslice.slicer.slice import section_polygons
    from ajslice.optimize.stack import _from_parts
    p = prof("300")
    st = stack_from_mesh(mug, p, box_mm=MUG_BOX, separate_z=True)
    full = filled(st)
    res = slice_sections(full, p)
    design_mesh = stack_to_mesh(full, profile=p)
    cand = Candidate(name="Solid support", intent="solid", ops=[], stack=full, result=res, mesh=design_mesh)
    ps = types.SimpleNamespace(mesh=design_mesh, optimized={"candidate": cand,
                                                          "origin": types.SimpleNamespace(mesh=mug)})
    skin = VD.model_skin(ps)
    assert skin is not design_mesh and VD.model_skin(ps) is skin          # made once (cached on the candidate)
    k = res.plan.n_layers // 2                                          # the original's section at the design's plane
    (kept, _), = section_polygons(skin, [float(res.plan.layers[k].z_mm)], min_trace_mm=0.0)
    assert _from_parts(kept).symmetric_difference(st.sections[k]).area < 1e-6 * st.sections[k].area + 1e-9
    om_skin = VD.PlanData(res.plan, (), mesh=skin).outside_map()
    om_self = VD.PlanData(res.plan, (), mesh=design_mesh).outside_map()
    assert om_skin.printed_outside > 2.5 and om_self.printed_outside < 0.05
    jointed = Candidate(name="Jointed", intent="preserve", ops=[types.SimpleNamespace(op="articulate_chevron")],
                        stack=full, result=res, mesh=design_mesh)
    assert VD.model_skin(types.SimpleNamespace(mesh=design_mesh, optimized={
        "candidate": jointed, "origin": types.SimpleNamespace(mesh=mug)})) is design_mesh
    assert VD.model_skin(types.SimpleNamespace(mesh=design_mesh, optimized=None)) is design_mesh
