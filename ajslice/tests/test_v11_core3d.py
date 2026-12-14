"""
v1.1 Phase 1, (core-3D) — docs/PLAN_v1.1.md §2:

* A3 — the 0-FAIL guarantee: `optimize` never returns a candidate with a FAIL layer in its own slice; `repair` adds
  material (a cone / chamfer at ≥ the ACTIVE critical angle, a straight strut under a thin rim, a filled hollow under a
  ceiling, a re-angled drop column), never removes any, and stays out of the keep-out (joint open space, other bodies);
  a design no repair can make print is dropped and the empty result says why in one sentence;
* A2 — one active profile: the optimizer uses only the profile it is given (crit 40 → its slices and its supports at
  40°), builds no second one, and the CLI prints the profile it uses;
* A7 — every body its own shell: the exported STL of a two-body candidate reloads as two bodies kept apart by at least
  the joint gap on every layer; an articulated design gets the two named outputs.

SYNTHETIC geometry only (hand-built section stacks, fixtures/optimizer/synthetic) — never the models.  Both
profiles: the app profile (preset 300, droplet 30 µm, layer 2 µm, critical 40°) and 300-LFP (55°).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import json
import re
import math
from pathlib import Path

import numpy as np
import pytest
import shapely
import trimesh
from shapely.geometry import Point, box

from ajslice.model import ProcessProfile
from ajslice.optimize.contracts import OpReport, SectionStack
from ajslice.optimize.stack import derive, stack_from_mesh, stack_to_mesh, volume_mm3
from ajslice.pipeline import slice_sections

FIX = Path(__file__).resolve().parents[2] / "fixtures"
OPT = FIX / "optimizer" / "synthetic"
H = 0.002


def app_profile() -> ProcessProfile:
    """The app profile (v1.0.0 test, 2026-11-01): preset 300, droplet 30 µm, layer 2 µm, critical 40°."""
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


def lfp() -> ProcessProfile:
    return ProcessProfile.from_nozzle("300-LFP")


PROFILES = {"p300": app_profile, "lfp": lfp}


def _stack(secs, name: str) -> SectionStack:
    return SectionStack(list(secs), [(k + 0.5) * H for k in range(len(secs))], H, name)


def _disc(x, y, r):
    return Point(x, y).buffer(r, quad_segs=32)


def _ring(x, y, r0, r1):
    return _disc(x, y, r1).difference(_disc(x, y, r0))


#: SYNTHETIC cases (mm): each fails as built and must reach 0 FAIL by repair alone
CASES = {
    # a flat cap on a stem (the mushroom): a 40 µm jut in one layer
    "mushroom_cap": lambda: _stack([_disc(0, 0, 0.06)] * 40 + [_disc(0, 0, 0.10)] * 20, "mushroom_cap"),
    # Benchy's chimney (note 2): a 60 µm tube whose cap is a 72 µm ring — a 6 µm flat jut at 55°
    "chimney_cap": lambda: _stack([_disc(0, 0, 0.15)] * 20 + [_ring(0, 0, 0.012, 0.030)] * 30
                                  + [_ring(0, 0, 0.012, 0.036)] * 10, "chimney_cap"),
    # v1.3 (2026-11-07): the tube above is one drop column printed 45 µm wide (r 30 + droplet / 2), which holds
    # the 36 µm cap at both angles; a 50 µm cap juts 20 µm past the tube's section, 5 µm past its printed drops
    "chimney_wide_cap": lambda: _stack([_disc(0, 0, 0.15)] * 20 + [_ring(0, 0, 0.012, 0.030)] * 30
                                       + [_ring(0, 0, 0.012, 0.050)] * 10, "chimney_wide_cap"),
    # a closed hollow under a flat ceiling (holes narrower than the min trace are printed over: no vault prints)
    "cavity_ceiling": lambda: _stack([box(-.1, -.1, .1, .1)] * 5 + [box(-.1, -.1, .1, .1).difference(_disc(0, 0, .04))] * 25
                                     + [box(-.1, -.1, .1, .1)] * 10, "cavity_ceiling"),
    # a part with nothing below it, beside the base (a strut down to the substrate; over another body it would stay
    # failing — the repair never joins bodies, test_repair_keeps_other_bodies_a_joint_gap_away)
    "floating": lambda: _stack([box(-.1, -.1, .1, .1)] * 20
                               + [shapely.union_all([box(-.1, -.1, .1, .1), _disc(.30, 0, .03)])] * 10, "floating"),
    # a thin (8 µm, sub-trace) ledge sticking 150 µm out of a wall: a strut straight down, one trace wide
    "thin_ledge": lambda: _stack([box(-.1, -.02, .1, .02)] * 30
                                 + [box(-.1, -.02, .1, .02).union(box(.1, -.02, .25, -.012))] * 6, "thin_ledge"),
    # a tall thin pillar (one drop column, 36 µm) that leans 2.5 µm per layer — past the step limit at both angles
    "tall_thin_pillar": lambda: _stack([box(-.1, -.1, .1, .1)] * 5 + [_disc(-0.03 + 0.0025 * i, 0, 0.018)
                                                                       for i in range(25)], "tall_thin_pillar"),
}


def _fail_layers(res) -> list[int]:
    from ajslice.optimize.repair import fail_layers
    return fail_layers(res)


def _contains(new, old) -> bool:
    if old is None or old.is_empty:
        return True
    return new.buffer(1e-9).contains(old)


# --------------------------------------------------------------------------- #
# A3 — repair
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("prof", sorted(PROFILES))
@pytest.mark.parametrize("case", sorted(CASES))
def test_repair_reaches_zero_fail_and_never_removes(case, prof):
    from ajslice.optimize.repair import repair_until_printable
    p = PROFILES[prof]()
    st = CASES[case]()
    r0 = slice_sections(st, p, name="t")
    f0 = _fail_layers(r0)
    if case == "chimney_cap" and prof == "p300":
        # at 40° the 6 µm cap jut is within the 5-layer window (v1.6 D5: a WARN, under 3 × 2.38 µm)
        assert not f0, f0
        return
    # (chimney_cap at 55°, v1.3 2026-11-07: held, the tube one drop column printed 45 µm wide.  v1.6 D1 + M1,
    # 2026-11-11: the 60 µm tube's drop prints its 60 µm design width (ArcR 16.8 µm, printed
    # r 30 µm, ours), so the 72 µm cap juts 6 µm past it in one layer, ≥ 3 × the 1.40 µm step: it fails as built, like
    # chimney_wide_cap, and the repair must take it to 0 FAIL — the checks below)
    assert f0, f"{case} must fail before the repair ({prof})"
    st2, reps, r1 = repair_until_printable(st, p, r0, intent="preserve")
    assert _fail_layers(r1) == [], (case, prof, reps[0].params if reps else None)
    assert r1.layer_status_counts()["fail"] == 0
    for k in range(st.n_layers):                                    # never removes material
        assert _contains(st2.sections[k], st.sections[k]), (case, prof, k)
    assert volume_mm3(st2) > volume_mm3(st)
    (rep,) = reps
    assert rep.op == "repair" and rep.removed_mm3 == 0.0 and rep.added_mm3 > 0
    assert rep.params["fail_layers_before"] == len(f0) and rep.params["fail_layers_after"] == 0
    assert rep.params["critical_angle_deg"] == p.critical_angle_deg and rep.params["angle_deg"] >= p.critical_angle_deg
    assert rep.summary.startswith("Repaired") and rep.details                 # plain words
    # the slice the repair returns is the stack's own slice with the SAME profile
    assert r1.plan.profile.critical_angle_deg == p.critical_angle_deg
    assert _fail_layers(slice_sections(st2, p, name="again")) == []


def test_repair_supports_the_chimney_cap_with_a_chamfer_down_to_the_tube():
    """Note 2: a 2D circle larger than the chimney below it — at 55° the cap's jut gets a chamfer at ≥ the
    critical angle down to the tube (a few layers), never a column down to the substrate; the bore stays open.
    v1.3 (2026-11-07): the 36 µm cap is held by the tube's printed drops (nothing to repair); the 50 µm cap juts
    5 µm past them and gets the chamfer under its whole 20 µm jut, inside the cap's outline (no ring of struts outside
    the design: 1.3 before this fix reached 62 µm and roofed the bore over on layer 49)."""
    from ajslice.optimize.repair import repair_until_printable
    p = lfp()
    # v1.6 D1 + M1 (2026-11-11): the tube's drop prints its 60 µm width (was 45 µm per side
    # over it), so the 36 µm cap's 6 µm jut is a flat FAIL at 55° now — repaired like the wide cap
    # (test_repair_reaches_zero_fail_and_never_removes[chimney_cap-lfp]); was `== []`
    assert _fail_layers(slice_sections(CASES["chimney_cap"](), p, name="t")) == [50]
    st = CASES["chimney_wide_cap"]()
    r0 = slice_sections(st, p, name="t")
    assert _fail_layers(r0) == [50]
    st2, reps, r1 = repair_until_printable(st, p, r0, intent="preserve")
    assert _fail_layers(r1) == []
    added = [k for k in range(st.n_layers) if not st2.sections[k].equals(st.sections[k])
             and st2.sections[k].area - st.sections[k].area > 1e-12]
    # only under the cap (k = 50), on the tube: a 20 µm jut at δ = 1.4 µm per layer is about 15 layers
    assert added and min(added) >= 30 and max(added) == 49, added
    cap = _disc(0, 0, 0.050).buffer(1e-6)
    for k in added:                                                # inside the cap's outline
        assert cap.contains(st2.sections[k]), (k, st2.sections[k].bounds)
    step = p.layer_height_mm / math.tan(math.radians(p.critical_angle_deg))
    for k in added:                                                # the chamfer leans at ≥ 55°: each layer within δ
        assert st2.sections[k + 1].difference(st2.sections[k].buffer(step * 1.001)).area < 1e-12
    for k in range(st.n_layers):                                   # the bore (r 12 µm) stays open on every layer
        if k >= 20:
            assert not st2.sections[k].contains(Point(0, 0))


def test_repair_keeps_out_of_the_joint_open_space():
    """`stack.meta["keep_open"]` (G5's open space): the repair never adds material there — a jut whose support would
    have to fill it stays failing (and the optimizer then drops the design, below)."""
    from ajslice.optimize.repair import repair_until_printable
    p = app_profile()
    st = CASES["mushroom_cap"]()
    keep = [_ring(0, 0, 0.06, 0.12) if k < 40 else None for k in range(st.n_layers)]
    st.meta["keep_open"] = keep
    st2, reps, r1 = repair_until_printable(st, p, slice_sections(st, p, name="t"), intent="preserve")
    for k in range(40):
        add = st2.sections[k].difference(st.sections[k])
        assert add.intersection(keep[k]).area < 1e-12, k
    assert _fail_layers(r1), "the cap cannot be supported without entering the open space"


def test_repair_keeps_other_bodies_a_joint_gap_away():
    """Two bodies: the cone under one body's jut stays the joint gap (clearance + margin) away from the other body on
    every layer — the repair never joins bodies."""
    from ajslice.optimize.metrics import bodies
    from ajslice.optimize.repair import KeepOut, repair_until_printable
    p = app_profile()
    a = [_disc(0, 0, 0.06)] * 40 + [_disc(0, 0, 0.10)] * 20
    b = [box(0.25, -0.05, 0.35, 0.05)] * 60
    st = _stack([shapely.union_all([x, y]) for x, y in zip(a, b)], "two")
    assert bodies(st) == 2
    gap = KeepOut(st, p).gap
    st2, reps, r1 = repair_until_printable(st, p, slice_sections(st, p, name="t"), intent="preserve")
    assert _fail_layers(r1) == [] and bodies(st2) == 2
    for k in range(st.n_layers):
        parts = sorted(shapely.get_parts(st2.sections[k]), key=lambda q: q.centroid.x)
        assert len(parts) == 2 and parts[0].distance(parts[1]) >= gap * (1 - 1e-6) - 1e-9, k


# --------------------------------------------------------------------------- #
# A3 — the guarantee inside optimize
# --------------------------------------------------------------------------- #
def _fake_ops(monkeypatch, fn, name="widen_below"):
    """`optimize` with ONE fake operator: its output is the chain's design (it changes it, but leaves it failing)."""
    import ajslice.optimize.candidates as C
    monkeypatch.setattr(C, "available_ops", lambda: ({name: fn}, {"fake": "ok"}))


def _leave_failing(stack, profile, **kw):
    """A stand-in operator that changes the design (a pad on the substrate far away) but fixes nothing."""
    secs = list(stack.sections)
    secs[0] = shapely.union_all([secs[0], box(0.5, 0.5, 0.6, 0.6)])
    return derive(stack, sections=secs, op="widen_below", params={"mode": "solid"}), \
        OpReport(op="widen_below", params={"mode": "solid", "angle_deg": float(profile.critical_angle_deg)},
                 summary="a pad", added_mm3=0.0)


@pytest.mark.parametrize("prof", sorted(PROFILES))
@pytest.mark.parametrize("case", ["mushroom_cap", "tall_thin_pillar", "cavity_ceiling"])
def test_optimize_never_returns_a_candidate_with_fail_layers(monkeypatch, case, prof):
    from ajslice.optimize.candidates import optimize
    p = PROFILES[prof]()
    _fake_ops(monkeypatch, _leave_failing)
    st = CASES[case]()
    assert _fail_layers(slice_sections(st, p, name="t"))
    cands = optimize(st, p, intent="preserve")
    assert cands, (cands.why, cands.notes)
    for c in cands:
        assert c.metrics.fail_layers == 0 and c.result.layer_status_counts()["fail"] == 0
        # 2026-12-04 (1.8 E6; found by a full test run): a hollow whose ceiling is a bridge is
        # now kept with a pointed top by the redesign every chain starts from (`point_hollows`), before the fake
        # operator and with no repair needed — the cavity case comes back as "Hollow kept, pointed ceiling added
        # inside", 0 FAIL, at both presets (was: only the repair could make it print)
        assert any(r.op in ("repair", "point_hollows") for r in c.ops)   # repaired or re-pointed, not reordered
        assert c.result.plan.profile.critical_angle_deg == p.critical_angle_deg
        assert c.mesh is not None and len(c.mesh.faces)


def test_optimize_drops_what_repair_cannot_fix_and_says_why(monkeypatch):
    """A design whose only support would fill a kept-open space: dropped; the empty result names why in one sentence and
    what would work (a size, the other intent, allowing removal)."""
    from ajslice.optimize.candidates import optimize
    p = app_profile()
    st = CASES["mushroom_cap"]()
    keep = [_ring(0, 0, 0.06, 0.12) if k < 40 else None for k in range(st.n_layers)]

    def op(stack, profile, **kw):
        new, rep = _leave_failing(stack, profile)
        new.meta["keep_open"] = keep
        return new, rep
    _fake_ops(monkeypatch, op)
    cands = optimize(st, p, intent="preserve")
    assert list(cands) == []
    assert cands.why and cands.why == cands.notes[0] and cands.reasons == [cands.why]     # G's sheet reads .reasons
    assert "still failed after repair" in cands.why and "What could work" in cands.why
    # v1.1 F9: a size is named only with the height computed for it — none is computed here
    assert not any("larger size" in s for s in cands.suggestions) and any("Solid" in s for s in cands.suggestions)
    # 2026-12-13 (1.9): the removal option is named for what it does ("Also offer a trimmed design"): the suggestion
    # names that box word for word, in the app's wording (was: the word "removal", which the new name no longer has)
    from ajslice.optimize.candidates import REMOVAL_APP
    assert any(REMOVAL_APP in s for s in cands.suggestions)
    assert any("not offered" in n for n in cands.notes)


# --------------------------------------------------------------------------- #
# A2 — one active profile
# --------------------------------------------------------------------------- #
# 2026-11-14, (a test of optimizer logic uses a cut-down run — one operator, one
# candidate, about 50 layers — and keeps one full-size twin in nightly): `cut` is the mushroom at 100 µm (50 layers of
# 2 µm) with `max_candidates=1`; `full` (nightly) is the 1.6.0 run (the default 500 µm, up to 3 candidates).  The
# operator was already one (widen_below); the assertions are the same in both.
@pytest.mark.parametrize("size", [pytest.param("cut", id="cut"),
                                  pytest.param("full", id="full", marks=pytest.mark.nightly)])
def test_optimize_uses_only_the_profile_it_is_given(monkeypatch, size):
    """Preset 300 at 40°: the optimizer's slices, its support angle and its repair all use 40°, and no code
    path builds a second profile from defaults (ProcessProfile.from_nozzle is never called inside optimize)."""
    import ajslice.model as M
    from ajslice.optimize.candidates import optimize
    p = app_profile()
    calls = []
    real = M.ProcessProfile.from_nozzle

    def spy(*a, **kw):
        calls.append(a)
        return real(*a, **kw)
    monkeypatch.setattr(M.ProcessProfile, "from_nozzle", staticmethod(spy))
    cut = dict(target_height_mm=0.1, max_candidates=1) if size == "cut" else {}
    cands = optimize(trimesh.load(str(OPT / "SYNTH_mushroom.stl")), p, intent="preserve", operators=("widen_below",),
                     **cut)
    assert calls == []
    assert cands
    for c in cands:
        assert c.result.plan.profile is p
        assert c.metrics.fail_layers == 0
        g1 = next(r for r in c.ops if r.op == "widen_below")
        assert g1.params["angle_deg"] >= 40.0 and g1.params["angle_deg"] in (40.0, 45.0)
    assert any(r.op == "widen_below" and r.params["angle_deg"] == 40.0 for c in cands for r in c.ops)


def test_cli_optimize_prints_the_active_profile(tmp_path, monkeypatch, capsys):
    import ajslice.optimize.candidates as C
    from ajslice.cli import main
    seen = {}

    def fake_optimize(mesh, prof, **kw):
        seen["prof"] = prof
        return C.Candidates([], diagnosis=None, original={"fail_layers": 3}, notes=["x"], why="No redesign prints.",
                            suggestions=["a larger size"])
    monkeypatch.setattr(C, "optimize", fake_optimize)
    rc = main(["optimize", str(OPT / "SYNTH_mushroom.stl"), "--intent", "preserve", "--preset", "300", "--crit", "40",
               "--layer", "2", "--droplet", "30", "--out", str(tmp_path / "o")])
    assert rc == 1
    err = capsys.readouterr().err
    # 2026-12-11 (1.9): the droplet is called the arc diameter wherever the user meets it
    assert "profile: preset 300" in err and "critical 40°" in err and "arc diameter 30 µm" in err and "layer 2 µm" in err
    assert "no candidate: No redesign prints." in err
    assert seen["prof"].critical_angle_deg == 40.0 and seen["prof"].arc_diameter_um == 30.0
    summ = json.loads((tmp_path / "o" / "optimize_summary.json").read_text(encoding="utf-8"))
    assert summ["profile"]["critical_angle_deg"] == 40.0 and summ["why"] == "No redesign prints."
    assert summ["suggestions"] == ["a larger size"]


# --------------------------------------------------------------------------- #
# A7 — bodies kept apart in the exported STL; two named outputs for an articulated design
# --------------------------------------------------------------------------- #
def test_stack_to_mesh_per_body_keeps_every_body_its_own_shell():
    """Two bodies whose prisms touch along an edge across a layer boundary: one union would join them; per body they
    stay two closed shells."""
    st = _stack([box(0, 0, 0.1, 0.1)] * 5 + [box(0.1, 0, 0.2, 0.1)] * 5, "edge")
    m = stack_to_mesh(st, per_body=True)
    shells = m.split(only_watertight=False)
    assert len(shells) == 2 and all(s.is_watertight for s in shells)
    assert sum(s.volume for s in shells) == pytest.approx(volume_mm3(st), rel=1e-6)
    one = stack_to_mesh(_stack([box(0, 0, 0.1, 0.1)] * 5, "one"), per_body=True)
    assert one.is_watertight and one.volume == pytest.approx(0.1 * 0.1 * 5 * H, rel=1e-6)


def _min_gap_per_layer(st) -> float:
    from ajslice.optimize.envelope import label_bodies
    parts, ids, nb = label_bodies(st)
    worst = math.inf
    for ps, bs in zip(parts, ids):
        per: dict = {}
        for q, b in zip(ps, bs):
            per.setdefault(b, []).append(q)
        gs = [shapely.union_all(v) for v in per.values()]
        for i in range(len(gs)):
            for j in range(i + 1, len(gs)):
                worst = min(worst, gs[i].distance(gs[j]))
    return worst


@pytest.fixture(scope="module")
def link_pair_jointed():
    from ajslice.tests.cachekit import cached_optimize
    p = lfp()
    # 2026-11-14, (a shared cached run): through the test cache, the same mesh, profile
    # and options as before (was `optimize(…)` here)
    return p, cached_optimize(trimesh.load(str(OPT / "SYNTH_link_pair.stl")), p, intent="preserve",
                              operators=("articulate_chevron",))


@pytest.fixture(scope="module")
def pin_hinge_jointed():
    # 2026-11-13 (separate, not articulated): SYNTH_link_pair's original holds neither part, so it is one
    # design of separate parts; the Jointed machinery is tested on SYNTH_pin_hinge (the original holds 2 of 2)
    from ajslice.tests.cachekit import cached_optimize
    p = lfp()
    # 2026-11-14, (a shared cached run): through the test cache, the same mesh, profile
    # and options as before (was `optimize(…)` here)
    return p, cached_optimize(trimesh.load(str(OPT / "SYNTH_pin_hinge.stl")), p, intent="preserve",
                              operators=("articulate_chevron",))


def test_articulated_jointed_candidate_is_named_and_prints(pin_hinge_jointed):
    # 2026-11-13 (separate, not articulated): on SYNTH_pin_hinge (was SYNTH_link_pair, now separate parts)
    p, cands = pin_hinge_jointed
    assert 1 <= len(cands) <= 2
    names = [c.name for c in cands]
    # v1.1.1 FIX11: the name counts only links that hold — this pair's tongue drops out in the original: "Jointed (0 of
    # 1 link move: separate parts, as in the original)" (was "Jointed (N of M links move)")
    # v1.3 (items 1, 3, 2026-11-06): the title is ≤ 6 words, "Jointed · 1 separate part" (`joints.jointed_title`);
    # was the 1.2 name matched by r"Jointed \(\d+ of \d+ links? (?:move|locked|hooked)[^()]*\)$"
    assert any(re.match(r"Jointed · \d+ [a-z ]+(?:, \d+ [a-z ]+)*$", n) for n in names), names
    for c in cands:
        assert c.metrics.fail_layers == 0


def test_exported_stl_keeps_the_bodies_and_the_joint_gap(link_pair_jointed, tmp_path):
    """Note 7: export → reload the STL → cut it again at the same scale → the same bodies, the gap between them
    at least the joint target on every layer (it never closes in the STL)."""
    from ajslice.optimize.candidates import save_candidate
    from ajslice.optimize.joints import joint_gap_mm
    from ajslice.optimize.metrics import bodies
    p, cands = link_pair_jointed
    # 2026-11-13 (separate, not articulated): the link pair's design is "Separate parts" (one design, its two
    # bodies kept apart by G5), was the "Jointed" half — the same export check on it
    c = next(c for c in cands if c.name == "Separate parts")
    paths = save_candidate(c, tmp_path / "j")
    back = trimesh.load(str(paths["stl"]), force="mesh")
    shells = [s for s in back.split(only_watertight=False) if len(s.faces) > 20]
    assert len(shells) == bodies(c.stack) == 2
    st = stack_from_mesh(back, p, scale=1.0)
    assert st.n_layers == c.stack.n_layers
    assert bodies(st) == 2
    g, _ = joint_gap_mm(p, "ceramic", n_layers=c.stack.n_layers)
    target = min(g, _min_gap_per_layer(c.stack))               # the design's own gap, which G5 makes ≥ g
    assert _min_gap_per_layer(st) >= target * (1 - 1e-3) - 1e-6, (_min_gap_per_layer(st), target)


def test_articulated_names_and_the_empty_sentence():
    from ajslice.optimize.candidates import articulated_name, no_candidate_reason
    g5 = OpReport(op="articulate_chevron", elements_after={"bodies": 3, "joints": 2, "fused_links": 3})
    assert articulated_name([g5], "x") == "Jointed (2 of 5 links move)"
    g5j = OpReport(op="articulate_chevron", params={"jointed_label": "Jointed (5 of 5 links move)", "links": [{}] * 5},
                   elements_after={"joints": 5, "links": 5, "fused_links": 0})
    assert articulated_name([g5j], "x") == "Jointed (5 of 5 links move)"      # its own label
    # v1.2 (B2, 2026-11-05): the low-poly remake is the Solid body's fallback, "Solid body (low-poly)"; the bridged
    # Solid body is "Solid body (N links bridged)" (was "Solid body (links fused)")
    assert articulated_name([OpReport(op="lowpoly_rigid")], "x") == "Solid body (low-poly)"
    assert articulated_name([OpReport(op="widen_below")], "x") == "x"
    why, sug = no_candidate_reason(None, {"fail_layers": 4}, [("a", "it still fails on 2 layer(s)")], [], "solid",
                                   False)
    assert why.startswith("No redesign prints without failing layers") and "Preserve design" in why
    assert "--allow-removal" in why and len(sug) == 2 and "larger size" not in why     # v1.1 F9: no size without its
    #                                                                                       number (was: 3, "a larger size")


def test_pick_offers_both_articulated_outputs_in_preserve():
    """In "preserve" a candidate that loses an element is hidden while one that keeps everything prints — but an
    articulated design's two outputs are always both offered (the solid body fuses the links by design)."""
    from ajslice.optimize.candidates import _pick
    from ajslice.optimize.contracts import Candidate, Metrics
    st = _stack([box(0, 0, 0.1, 0.1)] * 3, "b")

    def cand(name, bodies):
        m = Metrics(volume_iou=0.9, silhouette_iou={"top": 1, "front": 1, "side": 1}, mean_dist_um=0, max_dist_um=0,
                    volume_ratio=1, added_mm3=0, removed_mm3=0, elements={"bodies": (2, bodies)})
        return Candidate(name=name, intent="preserve", ops=[], stack=st, metrics=m)
    jointed, solid = cand("Jointed (1 of 1 links move)", 2), cand("Solid body (links fused)", 1)
    assert [c.name for c in _pick([jointed, solid], 3)] == ["Jointed (1 of 1 links move)"]
    assert [c.name for c in _pick([jointed, solid], 3, articulated=True)] == [jointed.name, solid.name]


@pytest.mark.parametrize("prof", sorted(PROFILES))
@pytest.mark.parametrize("fixture,intent", [("SYNTH_hull", "preserve"), ("SYNTH_mushroom", "solid")])
def test_fixtures_every_candidate_prints(fixture, intent, prof):
    """The SYNTHETIC fixtures through the real optimizer (G1 only, to keep it short): every candidate — not just the best
    — has 0 FAIL layers in its own slice, at the app profile and at 300-LFP."""
    from ajslice.optimize.candidates import optimize
    p = PROFILES[prof]()
    cands = optimize(trimesh.load(str(OPT / f"{fixture}.stl")), p, intent=intent, operators=("widen_below",))
    assert cands, (cands.why, cands.notes)
    for c in cands:
        assert c.metrics.fail_layers == 0 and c.result.layer_status_counts()["fail"] == 0, (c.name, prof)
        assert c.result.plan.profile is p


def test_empty_result_on_a_printable_design_with_a_lost_detail_names_the_size():
    """300-LFP trashbin at 500 µm (note 6): it prints, but its scallops print smooth and F1 cannot keep them at this
    size — the sentence says so and names the height, never "no redesign was needed"."""
    from ajslice.optimize.candidates import no_candidate_reason
    from ajslice.optimize.contracts import Diagnosis, Reason
    det = Reason(code="DETAIL", k0=0, k1=9, severity="warn",
                 detail={"plain": "At this size the scalloped edge prints smooth. Keeping 8 scallops needs the part "
                                  "≈ 0.64 mm tall.", "height_for_min_mm": 0.64})
    why, sug = no_candidate_reason(Diagnosis(reasons=[det], printable=True), {"fail_layers": 0}, [], [], "preserve",
                                   False)
    assert why.startswith("The design prints at this size") and "0.64 mm" in why
    assert sug == ["a larger size (about 640 µm tall)"] and "What could work: a larger size (about 640 µm tall)" in why


def test_a_repair_that_cannot_run_drops_the_design_never_the_run(monkeypatch):
    """A geometry error inside the repair (GEOS on the truss tower at 40°, fixed in `repair._u`) never ends the run: that
    design is not offered, with the reason in the notes."""
    import ajslice.optimize.repair as R
    from ajslice.optimize.candidates import optimize

    def boom(*a, **k):
        raise shapely.errors.GEOSException("TopologyException: unable to assign free hole to a shell")
    _fake_ops(monkeypatch, _leave_failing)
    monkeypatch.setattr(R, "repair_until_printable", boom)
    cands = optimize(CASES["mushroom_cap"](), app_profile(), intent="solid")
    assert list(cands) == [] and any("repair could not run" in n for n in cands.notes), cands.notes


def test_link_pair_at_the_app_profile_offers_both_outputs_each_at_zero_fail():
    """(master, preset 300 / 40°): the SYNTHETIC link pair at 500 µm got only the Jointed candidate — G4's
    Solid body sliced with FAIL 4 and was dropped.  Both options are always offered.  Here the
    repair brings the Solid body to 0 FAIL, so both are returned; if one ever cannot be, its reason is in the notes."""
    from ajslice.optimize.candidates import is_solid_name, optimize
    p = app_profile()
    # 2026-11-13 (separate, not articulated): the two outputs are tested on SYNTH_pin_hinge (the original
    # holds 2 of 2); SYNTH_link_pair's original holds neither part, so it gives one design of separate parts (below)
    cands = optimize(trimesh.load(str(OPT / "SYNTH_pin_hinge.stl")), p, intent="preserve",
                     operators=("lowpoly_rigid", "articulate_chevron"))
    names = [c.name for c in cands]
    # v1.2 (B2, 2026-11-05): the Solid body is the link bridged, "Solid body (1 link bridged)" (was SOLID_BODY_NAME,
    # "Solid body (links fused)", the low-poly remake — now only the fallback)
    solid = [c for c in cands if is_solid_name(c.name)]
    # v1.3 (items 1, 3, 2026-11-06): the title "Jointed · …" (≤ 6 words); was r"Jointed \(\d+ of \d+ links? …\)$"
    jointed = [c for c in cands if re.match(r"Jointed · \d+ [a-z ]+(?:, \d+ [a-z ]+)*$",
                                            c.name)]          # (v1.1.1 FIX11: was "… links? move\)$")
    assert len(cands) == 2 and solid and jointed, (names, cands.notes)
    for c in cands:
        assert c.metrics.fail_layers == 0 and c.result.layer_status_counts()["fail"] == 0, c.name
        assert c.result.plan.profile is p
    assert (solid[0].metrics.elements or {}).get("bodies") == (2, 1) or list((solid[0].metrics.elements or {})
                                                                              .get("bodies")) == [2, 1]
    assert list((jointed[0].metrics.elements or {}).get("bodies")) == [2, 2]
    # the link pair itself: one design of separate parts, both bodies kept, nothing fused, 0 FAIL
    sep = optimize(trimesh.load(str(OPT / "SYNTH_link_pair.stl")), p, intent="preserve",
                   operators=("lowpoly_rigid", "articulate_chevron"))
    assert [c.name for c in sep] == ["Separate parts"] and sep.separate and not sep.not_offered, [c.name for c in sep]
    assert sep[0].metrics.fail_layers == 0 and list(sep[0].metrics.elements["bodies"]) == [2, 2]
