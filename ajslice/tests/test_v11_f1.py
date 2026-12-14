"""
v1.1 fix round, — the optimizer keeps every design element; an articulated output is never dropped for
time (docs/PLAN_v1.1.md §1, §4 items 3 and 10; the blind QA's defects 1–3, 2026-11-02).

A design element is never deleted: it is redesigned — thicker, coarser, re-angled, supported; more material is
fine; both options are offered.

* a cabin with a door and windows under a flat roof: every candidate keeps them see-through, in its design AND in the
  app's own slice of it (the .lsp's paths), and still prints (0 FAIL in an independent re-slice);
* a column with a bore that the slicer prints as one Arc per layer: every candidate's own slice keeps the bore open
  (no pillar drop over the bore's z-range) — or the candidate states it, with a size;
* `element_losses` with a stating operator in the chain still reports a lost opening (per element, not per chain);
* `metrics.elements` counts front / side see-through openings and bores on fixtures whose counts are known;
* the budget: a tiny forced `chain_budget_s` gives `skipped` entries with the agreed keys (they pickle), None removes
  the time limit, the two articulated chains get 600 s by default;
* suggestions are never circular;
* the joint / naming / wording items of the brief (§4).

SYNTHETIC geometry only (built here, or fixtures/optimizer/synthetic) — never a third-party model.  Both profiles: the
app profile (preset 300, droplet 30 µm, layer 2 µm, critical 40°) and 300-LFP (55° [ASSUMED]).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("trimesh")
pytest.importorskip("shapely")
pytest.importorskip("manifold3d")

import trimesh  # noqa: E402

from ajslice.model import ProcessProfile  # noqa: E402
from ajslice.optimize.contracts import Candidate, Metrics, OpReport, SectionStack  # noqa: E402

OPT = Path(__file__).resolve().parents[2] / "fixtures" / "optimizer" / "synthetic"


def app_profile() -> ProcessProfile:
    """The app profile (v1.0.0 test, 2026-11-01): preset 300, droplet 30 µm, layer 2 µm, critical 40°."""
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


def lfp() -> ProcessProfile:
    return ProcessProfile.from_nozzle("300-LFP")


PROFILES = {"300@40": app_profile, "300-LFP@55": lfp}
_RUNS: dict = {}


# --------------------------------------------------------------------------- #
# SYNTHETIC designs
# --------------------------------------------------------------------------- #
def _m3_to_trimesh(m):
    mm = m.to_mesh()
    return trimesh.Trimesh(np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts))


def synth_cabin():
    """A hollow cabin 600 × 400 × 340 µm (walls 60 µm, floor 40 µm) under a flat 40 µm roof: two windows straight
    through both long walls (seen from the front, XZ) and a door through both short walls (seen from the side, YZ).
    (The blind QA's fixture.)  Returns (mesh mm, height mm)."""
    import manifold3d as m3

    def bx(sx, sy, sz, cx, cy, cz):
        return m3.Manifold.cube([sx, sy, sz], center=True).translate([cx, cy, cz])
    shell = bx(0.6, 0.4, 0.34, 0, 0, 0.17) - bx(0.48, 0.28, 0.30, 0, 0, 0.15) + bx(0.6, 0.4, 0.04, 0, 0, 0.02)
    for hole in (bx(0.12, 0.6, 0.10, -0.15, 0, 0.18), bx(0.12, 0.6, 0.10, 0.15, 0, 0.18), bx(0.8, 0.10, 0.18, 0, 0, 0.13)):
        shell = shell - hole
    return _m3_to_trimesh(shell), 0.340


def synth_narrow_chimney():
    """Benchy's chimney at 500 µm, SYNTHETIC: a plate 400 × 400 × 40 µm, on it a tube Ø60 µm with a Ø22 µm bore up to
    z = 200 µm, under a cap Ø80 µm × 10 µm (a flat 10 µm jut: a FAIL at both profiles).  The tube is so compact that
    the slicer prints it as ONE drop per layer and the bore (under the 30 µm min trace) is printed over — the bore
    exists only in the design.  Returns (mesh mm, height mm, bore centre (x, y) mm, bore z-range mm)."""
    import manifold3d as m3
    plate = m3.Manifold.cube([0.4, 0.4, 0.04], center=True).translate([0, 0, 0.02])
    tube = m3.Manifold.cylinder(0.16, 0.030, 0.030, 96).translate([0.05, 0.0, 0.04])
    cap = m3.Manifold.cylinder(0.010, 0.040, 0.040, 96).translate([0.05, 0.0, 0.20])
    bore = m3.Manifold.cylinder(0.20, 0.011, 0.011, 64).translate([0.05, 0.0, 0.03])
    return _m3_to_trimesh(plate + tube + cap - bore), 0.210, (0.05, 0.0), (0.04, 0.21)


def run(key: str, mesh, prof_key: str, intent: str, height_mm: float, **kw):
    """optimize() as the app's sheet calls it (the header profile, max width 8 mm), once per module."""
    from ajslice.optimize.candidates import _source_stack
    from ajslice.tests.test_v17_t3 import app_run, shared_name
    k = (key, prof_key, intent, round(height_mm, 6), tuple(sorted(kw.items())))
    if k not in _RUNS:
        prof = PROFILES[prof_key]()
    # 2026-11-14, (a shared cached run; this file keeps its own mesh builder and
    # its own assertions): the run goes through the test cache (`test_v17_t3.app_run`); the cabin and the pin hinge
    # carry one shared label so that the files that optimize them with the same mesh, profile and options share
    # one stored result (was `optimize(…, name=key, …)` here, once per module)
        cands = app_run(mesh, prof, intent=intent, height_mm=height_mm, name=shared_name(key), **kw)
        orig = _source_stack(mesh, prof, height_mm, 8.0, key)[0]
        _RUNS[k] = (prof, orig, cands)
    return _RUNS[k]


def own_slice_fails(stack, prof) -> int:
    from ajslice.pipeline import slice_sections
    res = slice_sections(stack, prof)
    return int(res.layer_status_counts().get("fail", 0))


def see_through(orig, cand, pitch_mm: float = 0.005) -> dict:
    """The blind QA's probe: for each view, the share of each of the original's see-through openings still open in the
    candidate's silhouette (5 µm voxels)."""
    from scipy import ndimage as ndi
    from ajslice.optimize.stack import voxel_frame, voxelize
    fr = voxel_frame([orig, cand], pitch_mm=pitch_mm)
    oa, ca = voxelize(orig, fr).occ, voxelize(cand, fr).occ
    out = {}
    for nm, ax in (("xz", 1), ("yz", 2)):
        so, sc = oa.any(axis=ax), ca.any(axis=ax)
        lab, n = ndi.label(~so)
        border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
        kept = []
        for i in range(1, n + 1):
            if i in border:
                continue
            m = lab == i
            if m.sum() < 6:
                continue
            kept.append(round(float((m & ~sc).sum()) / float(m.sum()), 3))
        out[nm] = kept
    return out


# --------------------------------------------------------------------------- #
# §1 — the cabin: windows and a door kept see-through by every candidate
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("intent", ["preserve", "solid"])
@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_cabin_every_candidate_keeps_its_windows_and_door(prof_key, intent):
    """A design element is never deleted; more material is fine. The flat roof over the cabin cannot print; a
    support may fill the hollow, but the windows (front view) and the door (side view) stay see-through — narrower or
    as a pointed arch — in the candidate's design and in its own slice; 0 FAIL in an independent re-slice."""
    from ajslice.optimize import elements as EL
    mesh, h = synth_cabin()
    prof, orig, cands = run("F1_cabin", mesh, prof_key, intent, h)
    assert own_slice_fails(orig, prof) >= 1
    assert cands, cands.why
    from ajslice.pipeline import slice_sections
    found = EL.with_print_shares(EL.find_elements(orig, prof), slice_sections(orig, prof), prof)
    assert sorted(e.kind for e in found if e.kind in ("front", "side")) == ["front", "front", "side"]
    for c in cands:
        assert own_slice_fails(c.stack, prof) == 0, c.name
        kept = see_through(orig, c.stack)
        assert len(kept["xz"]) == 2 and len(kept["yz"]) == 1, (c.name, kept)
        assert min(kept["xz"] + kept["yz"]) >= 0.25, (c.name, kept)         # each still at least a quarter open
        judged = c.stack.meta["elements_judged"]
        ops_ = [j for j in judged if j["kind"] in ("front", "side")]
        assert len(ops_) == 3 and all(j["status"] in ("kept", "narrower") for j in ops_), (c.name, ops_)
        pv = EL.printed_views(c.result, prof)                               # the .lsp's own paths
        for e in found:
            if e.kind in ("front", "side"):
                assert EL.open_share(e, pv) >= 0.25 * e.share_print0, (c.name, e.label())
        el = c.metrics.elements
        assert el["openings_front"] == (2, 2) and el["openings_side"] == (1, 1), (c.name, el)
        assert "wider gaps" not in c.name.lower()


def test_cabin_support_says_where_it_kept_the_openings_and_fills_the_hollow_in_plain_words():
    """The roof over the hollow cannot print as it is, and the candidate says what became of the hollow (never
    silently); a support's "What changed" names the openings it stayed out of.

    v1.1 fix round 3 (E1), pinned result changed — 2026-11-03 (an overhang like a bridge or
    a strut is preserved with support): the cabin's inside, which the windows and the door look
    into, is now KEPT OPEN (its ceiling on a column with corbelled capitals) instead of filled, and the redesign alone
    (no G1 support) is a candidate too.  Before: every candidate had a G1 support and said "fills the hollow … flat
    ceiling"."""
    mesh, h = synth_cabin()
    _prof, _orig, cands = run("F1_cabin", mesh, "300@40", "preserve", h)
    assert cands
    for c in cands:
        g1 = next((r for r in c.ops if r.op == "widen_below"), None)
        if g1 is not None:
            assert any(d.startswith("Openings kept") for d in g1.details), g1.details
        words = " ".join(w for r in c.ops for w in r.warnings)
        assert re.search(r"keeps the room under a roof .* open: the ceiling stands on \d+ column", words), words


# --------------------------------------------------------------------------- #
# §2 — the bore: open in the app's own slice, not only in the design
# --------------------------------------------------------------------------- #
def _bore_element(stack, prof):
    from ajslice.optimize import elements as EL
    return [e for e in EL.find_elements(stack, prof) if e.kind == "bore"]


def test_metrics_elements_counts_openings_and_bores_on_known_fixtures():
    """The cabin: 2 front openings (its windows), 1 side opening (its door), no bore; the chimney: one bore, no
    see-through opening; the hollow under the roof is a roofed hole, not an opening."""
    from ajslice.optimize.metrics import elements
    from ajslice.optimize.stack import stack_from_mesh
    p = app_profile()
    mesh, h = synth_cabin()
    cab = stack_from_mesh(mesh, p, target_height_mm=h)
    e = elements(cab, profile=p)
    assert (e["openings_front"], e["openings_side"], e["bores"]) == (2, 1, 0), e
    mesh, h, _xy, _z = synth_narrow_chimney()
    ch = stack_from_mesh(mesh, p, target_height_mm=h)
    e = elements(ch, profile=p)
    assert (e["openings_front"], e["openings_side"], e["bores"]) == (0, 0, 1), e
    b = _bore_element(ch, p)[0]
    assert abs(b.width_mm - 0.022) < 0.004 and not b.roofed


@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_the_bore_is_open_in_the_apps_own_slice_of_every_candidate(prof_key):
    """The chimney: is it supported, and is the bore still open?  On the original the slicer prints the tube
    as one Arc per layer (the bore exists only in the design); every candidate's own slice keeps it open — no pillar
    drop over the bore, the bore open in the printed paths — or the candidate states it with a size."""
    from ajslice.optimize import elements as EL
    from ajslice.pipeline import slice_sections
    mesh, h, (bx, by), (z0, z1) = synth_narrow_chimney()
    prof, orig, cands = run("F1_chimney", mesh, prof_key, "solid", h)
    b = _bore_element(orig, prof)[0]
    r0 = slice_sections(orig, prof)
    assert EL.open_share(b, EL.printed_views(r0, prof)) < 0.25            # closed in the original's own slice
    assert cands, cands.why
    for c in cands:
        assert own_slice_fails(c.stack, prof) == 0, c.name
        res = c.result
        pv = EL.printed_views(res, prof)
        share = EL.open_share(b, pv)
        said = [w for r in c.ops for w in r.warnings if "bore" in w and re.search(r"\d+ µm tall", w)]
        if share >= 0.25:
            drops = [(k, x, y) for col in res.plan.columns for (k, x, y) in col.centers
                     if b.k0 <= k <= b.k1 and np.hypot(x - bx, y - by) < 0.03]
            assert not drops, (c.name, drops[:5])                           # no single-Arc layer over the bore
        else:
            assert said, (c.name, share)
        assert any(r.op == "widen_bores" for r in c.ops), [r.op for r in c.ops]
        assert c.stack.sections[-1].area >= 0.98 * orig.sections[-1].area   # the cap is kept (grown, not cut)


def test_widen_bores_keeps_the_cap_wider_than_the_tube_and_never_removes_the_column():
    from ajslice.optimize import elements as EL
    from ajslice.optimize.stack import stack_from_mesh
    p = app_profile()
    mesh, h, _xy, _z = synth_narrow_chimney()
    st = stack_from_mesh(mesh, p, target_height_mm=h)
    b = _bore_element(st, p)
    new, rep = EL.widen_bores(st, p, b)
    assert rep is not None and rep.added_mm3 > 0 and "bore" in rep.summary.lower()
    k_tube, k_cap = b[0].k0 + 10, st.n_layers - 2
    from shapely.geometry import Polygon
    ext = lambda g: max((Polygon(q.exterior) for q in getattr(g, "geoms", [g])), key=lambda q: q.area)  # noqa: E731
    assert ext(new.sections[k_cap]).area > ext(new.sections[k_tube]).area   # the cap still juts over the tube
    for k in range(st.n_layers):
        old = st.sections[k]
        if old is None or old.is_empty:
            continue
        hole = b[0].regions.get(k)
        lost = old.difference(new.sections[k])
        if hole is not None:
            lost = lost.difference(hole.buffer(0.02))                       # only the bore itself moves
        assert lost.area < 1e-10, k


# --------------------------------------------------------------------------- #
# element_losses: per element, a stating operator covers only what it states
# --------------------------------------------------------------------------- #
def _cand(ops, judged=None, elements=None):
    st = SectionStack([], [], 0.002, "x")
    if judged is not None:
        st.meta["elements_judged"] = judged
    m = Metrics(volume_iou=1.0, silhouette_iou={}, mean_dist_um=0.0, max_dist_um=0.0, volume_ratio=1.0,
                added_mm3=0.0, removed_mm3=0.0)
    m.elements = elements or {}
    return Candidate(name="x", intent="preserve", ops=ops, stack=st, metrics=m)


def test_element_losses_reports_a_lost_opening_with_a_stating_op_in_the_chain():
    from ajslice.optimize.candidates import element_losses
    f2 = OpReport(op="lattice_coarsen", params={"kind": "art", "holes_after": 8})
    lost = [{"kind": "side", "k0": 10, "k1": 40, "status": "lost", "text": "closes the side opening at layers 10–40"}]
    assert ("openings", "closes the side opening at layers 10–40") in element_losses(_cand([f2], judged=lost))
    bore = [{"kind": "bore", "k0": 5, "k1": 60, "status": "lost", "text": "closes the bore near (0, 0) µm"}]
    assert element_losses(_cand([f2, OpReport(op="contour_harmonics")], judged=bore))[0][0] == "bores"
    # the counts (a candidate scored outside optimize): front / side openings and bores are never "stated"
    el = {"openings_front": (2, 0), "openings_side": (1, 1), "bores": (1, 0), "holes": (8, 3), "holes_top": (0, 0)}
    kinds = [k for k, _ in element_losses(_cand([f2], elements=el))]
    assert kinds.count("openings") == 1 and kinds.count("bores") == 1 and "holes" not in kinds
    # without a stating op the hole count decides as before
    assert "holes" in [k for k, _ in element_losses(_cand([OpReport(op="widen_below")], elements=el))]
    # a hollow under a flat ceiling the support had to fill is said, not a loss (no size helps)
    roof = [{"kind": "hole", "k0": 0, "k1": 1, "status": "roofed", "text": "fills the hollow …"}]
    assert element_losses(_cand([OpReport(op="widen_below")], judged=roof)) == []


def test_judge_statuses_and_the_size_line(monkeypatch):
    """A wide opening the original prints but the candidate fills is "lost"; a bore the original's own slice already
    prints closed is "too_small" with a height that would keep it open."""
    from ajslice.optimize import elements as EL
    from ajslice.optimize.stack import stack_from_mesh
    p = app_profile()
    mesh, h, _xy, _z = synth_narrow_chimney()
    st = stack_from_mesh(mesh, p, target_height_mm=h)
    b = _bore_element(st, p)[0]
    b.share_print0 = 0.0
    import shapely
    from shapely.geometry import Polygon
    from ajslice.optimize.stack import section_parts
    filled = SectionStack([shapely.union_all([Polygon(q.exterior) for q in section_parts(sec)])
                           if sec is not None and not sec.is_empty else sec for sec in st.sections],
                          list(st.z_mm), st.layer_height_mm, "f")
    j = EL.judge([b], filled, None, p, height_um=210.0)[0]
    assert j["status"] == "too_small" and j["stays_open_at_um"] and j["stays_open_at_um"] > 210
    assert re.search(r"would stay open at about \d+ µm tall", j["text"]), j["text"]
    b.share_print0 = 1.0
    # 2026-12-13 (1.9): an element under the element floor (narrower than one trace, or on at most two layers) that a
    # candidate closes is "floor", reported and never the gate's case; this bore is 22 µm across at a 30 µm trace, so
    # it is "floor" with the reason said. Above the floor (both limits set to 0 here) it is "lost", as before.
    j = EL.judge([b], filled, None, p, height_um=210.0)[0]
    assert j["status"] == "floor" and j["floor_why"] == EL.below_floor(b, p) != ""
    assert "below the element floor" in j["text"], j["text"]
    monkeypatch.setattr(EL, "FLOOR_TRACES", 0.0)
    monkeypatch.setattr(EL, "FLOOR_LAYERS", 0)
    assert EL.below_floor(b, p) == ""
    assert EL.judge([b], filled, None, p, height_um=210.0)[0]["status"] == "lost"


# --------------------------------------------------------------------------- #
# §3 — the budget: chain_budget_s, skipped, the articulated 600 s
# --------------------------------------------------------------------------- #
SKIP_KEYS = {"output", "chain", "reason", "seconds", "budget_s", "text"}


def test_a_tiny_chain_budget_gives_skipped_entries_that_pickle():
    from ajslice.optimize.candidates import optimize
    cands = optimize(trimesh.load(str(OPT / "SYNTH_mushroom.stl")), app_profile(), intent="solid",
                     target_height_mm=0.12, chain_budget_s=1e-3, operators=("widen_below",))
    assert len(cands) == 0
    assert cands.skipped, cands.notes
    for s in cands.skipped:
        assert set(s) == SKIP_KEYS, s
        assert s["reason"] == "time" and s["budget_s"] == pytest.approx(1e-3) and s["output"] is None
        assert isinstance(s["seconds"], float) and s["text"]
    back = pickle.loads(pickle.dumps(cands))                          # through the worker (G3: plain __dict__)
    assert back.skipped == cands.skipped and back.why == cands.why
    assert "budget" in cands.why


def _spy_budgets(monkeypatch):
    from ajslice.optimize import candidates as C
    seen = []
    real = C._Budget

    class Spy(real):
        def __init__(self, user, seconds, mem_mb):
            seen.append(seconds)
            super().__init__(user, seconds, mem_mb)
    monkeypatch.setattr(C, "_Budget", Spy)
    return seen


def test_no_time_limit_and_the_articulated_budget(monkeypatch):
    """None removes the time limit of every chain (the memory budget still holds); by default the two articulated
    chains (Jointed, Solid body) get ARTICULATED_CHAIN_BUDGET_S = 600 s [ASSUMED], every other chain 240 s (2026-11-04)."""
    from ajslice.optimize import candidates as C
    assert C.ARTICULATED_CHAIN_BUDGET_S == 600.0 and C.CHAIN_BUDGET_S == 240.0
    seen = _spy_budgets(monkeypatch)
    monkeypatch.setattr(C, "_run_chain", lambda stack, *a, **k: (stack, [], ["stub: no operator here"]))
    # 2026-11-13 (separate, not articulated): the articulated chains are SYNTH_pin_hinge's (the original holds
    # 2 of 2); SYNTH_link_pair's original holds neither part, so it runs the separate-parts chains (was SYNTH_link_pair)
    pair = trimesh.load(str(OPT / "SYNTH_pin_hinge.stl"))
    C.optimize(pair, lfp(), intent="preserve", target_height_mm=0.5, operators=("widen_below",))
    # v1.1 fix round 3 (E1), pinned result changed: the element redesign runs first under the run's own budget (an
    # articulated chain's, 600 s) when it is not cached yet — before: only the chains made a budget
    # (2026-11-13: SYNTH_pin_hinge has no element to redesign, so its first budget is a chain's — the
    # redesign's budget is only there when a fifth articulated budget is; was `seen[:3] == [600.0] * 3`)
    chains = seen[1:] if seen[:5] == [600.0] * 5 else seen
    # v1.2 (B2, 2026-11-05), pinned chain list changed: G5, the bridged Solid body and — as it gave nothing here — its
    # low-poly fallback, each an articulated chain at 600 s; no support-only fallback any more (exactly two outputs).
    # Was: G5 and G4 at 600 s, then the support-only fallback at 240 s.
    # v1.3 (2026-11-07), pinned chain list changed: the Jointed half's Loose-parts fallback (G5 loose_only) is a
    # fourth articulated chain at 600 s.  Was: chains[:3] == [600] * 3 (G5, bridged, low-poly).
    assert chains[:4] == [600.0, 600.0, 600.0, 600.0], seen            # G5, Loose parts, bridged, low-poly, 600 s
    # parent (PLAN §4), pinned result changed: any other chain 180 → 240 s
    assert all(x == C.CHAIN_BUDGET_S == 240.0 for x in chains[4:]), seen
    seen.clear()
    C.optimize(pair, lfp(), intent="preserve", target_height_mm=0.5, operators=("widen_below",), chain_budget_s=None)
    assert seen and all(x is None for x in seen), seen
    seen.clear()
    C.optimize(pair, lfp(), intent="preserve", target_height_mm=0.5, operators=("widen_below",), chain_budget_s=42.0)
    assert seen and all(x == 42.0 for x in seen), seen
    with pytest.raises(ValueError):
        C.optimize(pair, lfp(), intent="preserve", target_height_mm=0.5, chain_budget_s=0.0)


def test_budget_without_time_limit_still_has_its_memory_budget():
    from ajslice.optimize.candidates import MEM_BUDGET_MB, _Budget, _Cancel
    b = _Budget(_Cancel(None), None, MEM_BUDGET_MB)
    try:
        assert b.seconds is None and not b.cancelled and b.mem_mb == MEM_BUDGET_MB
        b.rss0 -= 10 * MEM_BUDGET_MB                                    # as if the chain had grown past it
        assert b.cancelled and b.kind == "memory"
    finally:
        b.close(settle=False)


# --------------------------------------------------------------------------- #
# suggestions: never circular, with a number where there is one
# --------------------------------------------------------------------------- #
def test_suggestions_never_name_an_intent_that_fails_the_same_way():
    """FlyinProp (blind QA): the solid run suggested "the Preserve design intent", the preserve run "the Solid / max
    infill intent".  On an articulated design both intents run the same chains, so neither names the other; on a
    one-body design whose other intent has no operator this one lacks, neither does; when both fail the same way,
    the second run says so once."""
    from ajslice.optimize.candidates import optimize
    pair = trimesh.load(str(OPT / "SYNTH_link_pair.stl"))
    runs = {it: optimize(pair, lfp(), intent=it, target_height_mm=0.5, operators=("widen_below",))
            for it in ("solid", "preserve")}
    for it, c in runs.items():
        assert len(c) == 0
        assert not any("intent" in s_ for s_ in c.suggestions), (it, c.suggestions)
        # 2026-12-12 (1.9): the box is named "Also offer a trimmed design" (was "Allow removing material")
        assert "--allow-removal" not in c.why and "Also offer a trimmed design" not in c.why   # no trim on a linked design
    mush = trimesh.load(str(OPT / "SYNTH_mushroom.stl"))
    a = optimize(mush, app_profile(), intent="solid", target_height_mm=0.12, operators=("trim_unsupported",))
    b = optimize(mush, app_profile(), intent="preserve", target_height_mm=0.12, operators=("trim_unsupported",))
    for c in (a, b):
        assert len(c) == 0 and not any("intent" in s_ for s_ in c.suggestions), c.suggestions
        # 2026-12-12 (1.9): the box's new name ("Also offer a trimmed design") in place of "Allow removing"
        assert re.search(r"size|removal|trimmed design", c.why) and c.suggestions


def test_no_candidate_reason_says_both_once_and_names_the_numbers():
    from ajslice.optimize.candidates import cli_text, no_candidate_reason
    why, sug = no_candidate_reason(None, {"fail_layers": 9}, [("a", "it still fails on 9 layer(s) (SUPPORT at "
                                                                     "layer 26–34)")], [], "preserve", False,
                                   other_helps=False, both_failed="SUPPORT at layer 26–34", size_um=1240.0,
                                   removal_helps=False, profile=lfp(), wording="app")
    assert why.startswith("Neither intent prints at this size: both fail the same way (SUPPORT at layer 26–34).")
    assert "about 1240 µm tall" in why and "lower critical angle than 55°" in why
    assert not any("intent" in s_ for s_ in sug)
    why2, _ = no_candidate_reason(None, {"fail_layers": 4}, [("a", "x")], [], "solid", False, wording="app")
    # 2026-12-12 (1.9): the box is named for what it does (was '"Allow removing material" box')
    assert '"Also offer a trimmed design" box' in why2 and "--allow-removal" not in why2
    assert "--allow-removal" in cli_text(why2)


def test_body_gap_size_is_a_number_for_two_bodies_too_close():
    from ajslice.optimize.candidates import _body_gap_size_um
    from shapely.geometry import box
    secs = [box(-0.2, -0.1, -0.01, 0.1).union(box(0.01, -0.1, 0.2, 0.1)) for _ in range(50)]
    st = SectionStack(secs, [(k + 0.5) * 0.002 for k in range(50)], 0.002, "pair")
    n = _body_gap_size_um(st, lfp(), 100.0)
    assert n is not None and n > 100.0 and n % 10 == 0


# --------------------------------------------------------------------------- #
# §4 — wording and names
# --------------------------------------------------------------------------- #
def test_the_jointed_output_never_says_fused_and_lfp_only_on_lfp():
    """Blind QA: "rigid-fused (LFP, may fracture)" on a preset-300 candidate that says "5 of 5 links move"."""
    from ajslice.optimize.joints import material_text
    t300, tlfp = material_text("ceramic", app_profile()).lower(), material_text("ceramic", lfp())
    assert "fused" not in t300 and "fracture" not in t300 and "lfp" not in t300
    # 2026-12-13 (1.9): the ink is named as the preset names it ("LFP ink"), not "ceramic … (LFP)"
    assert "fused" not in tlfp.lower() and "LFP ink" in tlfp and "ceramic" not in t300 + tlfp.lower()
    assert material_text("metal", app_profile()) == "movable (metal)"


def test_duplicate_names_say_what_differs_never_a_number_in_brackets():
    from ajslice.optimize.candidates import _name_apart

    def c(variant, ratio):
        m = Metrics(volume_iou=0.5, silhouette_iou={}, mean_dist_um=0.0, max_dist_um=0.0, volume_ratio=ratio,
                    added_mm3=0.0, removed_mm3=0.0)
        ops = [OpReport(op="lattice_coarsen", params={"variant": variant, "kind": "hex"}),
               OpReport(op="widen_below", params={"mode": "solid", "angle_deg": 55.0})]
        return Candidate(name="Wider gaps + solid support", intent="solid", ops=ops,
                         stack=SectionStack([], [], 0.002, "x"), metrics=m)
    a, b = c("utilization", 2.2), c("fine", 2.1)
    _name_apart([a, b])
    assert a.name == "Wider gaps + solid support (coarser pattern)"
    assert b.name == "Wider gaps + solid support (finer pattern)"
    d, e = c("fine", 2.15), c("fine", 2.21)
    _name_apart([d, e])
    assert d.name.endswith("(material ×2.15)") and e.name.endswith("(material ×2.21)")
    assert not re.search(r"\(\d+\)$", d.name + e.name)


def test_candidate_names_never_claim_openings_they_do_not_keep():
    from ajslice.optimize.candidates import candidate_name
    reps = [OpReport(op="lattice_coarsen", params={"kind": "art", "holes_after": 8}),
            OpReport(op="widen_below", params={"mode": "solid", "angle_deg": 40.0, "added_ratio": 0.2})]
    assert candidate_name(reps, app_profile()) == "Wider gaps (8 openings) + solid support"
    assert candidate_name(reps, app_profile(), kept_openings=3) == "Wider gaps (3 openings) + solid support"
    assert candidate_name(reps, app_profile(), kept_openings=0) == "Solid support"
    assert candidate_name([OpReport(op="widen_bores")] + reps[1:], app_profile()) == "Solid support"


def test_an_intent_that_already_gave_nothing_is_never_named_back(monkeypatch):
    """Benchy / FlyinProp (blind QA): one intent named the other and the other named the first.  Once one intent has
    run and given nothing for the same design and profile — in this process, or passed in as `other_outcome` from the
    app's worker — the other run never names it back and says so once."""
    import ajslice.optimize.candidates as C
    from ajslice.tests.test_v11_core3d import CASES, _leave_failing, _ring
    st = CASES["mushroom_cap"]()
    keep = [_ring(0, 0, 0.06, 0.12) if k < 40 else None for k in range(st.n_layers)]

    def op(stack, profile, **kw):                       # a support that would have to fill a kept-open space
        new, rep = _leave_failing(stack, profile)
        new.meta["keep_open"] = keep
        return new, rep
    monkeypatch.setattr(C, "available_ops", lambda: ({"widen_below": op}, {"fake": "ok"}))
    C._OUTCOMES.clear()
    first = C.optimize(st, app_profile(), intent="solid")
    second = C.optimize(st, app_profile(), intent="preserve")
    assert len(first) == len(second) == 0
    assert not any("Solid" in s_ for s_ in second.suggestions), second.suggestions
    assert "gave no candidate either" in second.why or second.why.startswith("Neither intent prints")
    # the same across processes: the first run's outcome passed in
    C._OUTCOMES.clear()
    third = C.optimize(st, app_profile(), intent="preserve", other_outcome=dict(first.outcome))
    assert not any("Solid" in s_ for s_ in third.suggestions), third.suggestions
    assert first.outcome["intent"] == "solid" and first.outcome["candidates"] == 0
    assert pickle.loads(pickle.dumps(first)).outcome == first.outcome


def test_a_leaning_drop_column_names_the_height_at_which_it_prints_as_a_wall():
    """A dropped design whose FAIL is a drop column leaning past θc (one drop per layer — Benchy's cabin posts beside
    its windows) names a number: the height at which that section is wider than the pillar size."""
    from shapely.geometry import Point
    from ajslice.optimize.candidates import PILLAR_SIZE_MARGIN, _pillar_size_um
    from ajslice.pipeline import slice_sections
    p = app_profile()
    secs = [Point(0.005 * k, 0.0).buffer(0.020, quad_segs=16) for k in range(50)]     # Ø40 µm, 5 µm per 2 µm layer
    st = SectionStack(secs, [(k + 0.5) * 0.002 for k in range(50)], 0.002, "lean")
    res = slice_sections(st, p)
    assert res.layer_status_counts().get("fail", 0) > 0
    h = _pillar_size_um(res, p, 100.0)
    expect = 100.0 * PILLAR_SIZE_MARGIN * p.pillar_max_diam_mm / 0.040
    assert h is not None and expect <= h <= expect + 15.0, (h, expect)
