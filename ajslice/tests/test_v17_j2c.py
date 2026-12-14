"""v1.7 (the 2026-11-15 rules on linked parts, and the blind test's findings) on SYNTHETIC parts:
(1) a part of the ORIGINAL is held only when its pair is locked — a pair that only hooks (one way off) is separate
parts ("separate parts"); (2) separate parts never print as one piece: where they would fuse in place they are laid
apart ("correct."); (3) a part that can lie flat prints flat, ahead of least support ("it should be flat"); (4) a pin
narrowed towards its fit as printed that then fails the design's own assembled check is tried as designed
(2026-11-14: the estimate warns, it does not decide); (5) a link's console line is followed by what its record says
was done to its parts.  Every number asserted is a count, a share or a geometric bound."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import shapely

from ajslice.model import ProcessProfile

FIX = Path(__file__).resolve().parents[2] / "fixtures"
CHAIN3 = FIX / "synthetic_v160" / "SYNTH_v160_chain3.stl"         # three interlocked rings, two tilted (SYNTHETIC)
KR_BASE = FIX / "synthetic_v170" / "SYNTH_v170_kr_base.stl"       # a keyring pair, each loop on a block (SYNTHETIC)
H = 0.002


@pytest.fixture(scope="module")
def p300():
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30, layer_height_um=2, critical_angle_deg=40)


def _stl_stack(path: Path, prof, height_um: float):
    import trimesh
    from ajslice.optimize.stack import stack_from_mesh
    return stack_from_mesh(trimesh.load(str(path)), prof, target_height_mm=height_um / 1000.0, name=path.stem)


def _raw(st):
    from ajslice.optimize.joints import _body_sections
    from ajslice.optimize.skeleton import section_bodies
    return _body_sections(st, section_bodies(st.sections))


def _stack(solids, n: int, name: str):
    """SYNTHETIC: a stack from (shape, z0 µm, z1 µm) solids, one layer every 2 µm."""
    from ajslice.optimize.contracts import SectionStack
    from ajslice.optimize.stack import as_section
    secs = []
    for k in range(n):
        z = (k + 0.5) * 2.0
        secs.append(as_section(shapely.union_all([p for p, a, b in solids if a <= z < b] or [shapely.Polygon()])))
    xs = shapely.union_all([s for s in secs if not s.is_empty]).bounds
    return SectionStack(sections=secs, z_mm=[(k + 0.5) * H for k in range(n)], layer_height_mm=H, name=name,
                        meta={"extents_mm": [xs[2] - xs[0], xs[3] - xs[1], n * H]})


def _peg_in_ring(clear_um: float = 35.0):
    """SYNTHETIC (after the blind QA's SYNTH_qa2_apart at half size): a peg r 25 µm, 126 µm tall, standing in the hole
    of a flat ring (hole r 25 + clear, 40 µm wide, 30 µm tall) on the plate.  Nothing holds them (the peg lifts out and
    the ring drops off): separate parts, closer than the joint gap where they stand."""
    r_in = (25.0 + clear_um) / 1000.0
    ring = shapely.Point(0, 0).buffer(r_in + 0.04, quad_segs=32).difference(shapely.Point(0, 0).buffer(r_in, quad_segs=32))
    peg = shapely.Point(0, 0).buffer(0.025, quad_segs=32)
    return _stack([(ring, 0, 30), (peg, 0, 126)], 63, "SYNTH_j2c_peg_ring")


# --------------------------------------------------------------------------------------------------------------------- #
# 1. held means it cannot leave
# --------------------------------------------------------------------------------------------------------------------- #
def test_only_a_locked_pair_of_the_original_holds_its_parts():
    from ajslice.optimize.hold import classify, original_holds
    assert original_holds("locked") and original_holds({"level": "locked"})
    for lvl in ("hooked", "loose", None):
        assert not original_holds(lvl) and not original_holds({"level": lvl})
    assert not original_holds(classify(["up"]))                         # lifts straight off: hooked, not held
    assert original_holds(classify([]))


def _fake_hold(levels: dict):
    """A hold check whose pair levels are `levels` ({(a, b): level}) — the reading of a model with mixed pairs."""
    from ajslice.optimize.hold import HoldResult
    res = HoldResult(bodies=[{"held": False, "free": []} for _ in range(3)])
    res.pairs = {k: {"level": v, "free": [] if v == "locked" else ["up"], "lifts": None if v == "locked" else "up"}
                 for k, v in levels.items()}
    return res


def test_a_model_with_one_locked_and_one_hooked_pair_is_articulated_by_the_locked_pair(p300, monkeypatch):
    """Mixed models: the locked pair makes the model articulated (its two designs); the hooked part does not count as
    held — 2 of 3 parts are held, not 3."""
    import ajslice.optimize.hold as HM
    from ajslice.optimize.candidates import BodyInfo, original_held
    from ajslice.tests.test_v14_loop_pins import _chain
    monkeypatch.setattr(HM, "hold_check", lambda *a, **k: _fake_hold({(0, 1): "locked", (1, 2): "hooked"}))
    from ajslice.tests.test_v14_loop_pins import _stack as stack14
    st = stack14(_chain(), "SYNTH_j2c_mixed")
    assert original_held(st, p300) == 2
    info = BodyInfo(3, 3, False, 2)
    info.held = 2
    assert info.articulated and not info.separate
    monkeypatch.setattr(HM, "hold_check", lambda *a, **k: _fake_hold({(0, 1): "hooked", (1, 2): "hooked"}))
    assert original_held(st, p300) == 0                                  # hooked only: separate parts


def test_the_optimizers_g5_chains_read_a_hooked_link_as_separate_parts(p300):
    from ajslice.optimize.candidates import BodyInfo, _chains, available_ops
    from ajslice.optimize.contracts import Diagnosis
    ops, _ = available_ops()
    diag = Diagnosis(reasons=[], printable=False, suggested_ops=())
    for held in (0, 2):
        info = BodyInfo(2, 2, False, 1)
        info.held = held
        for intent in ("preserve", "solid"):
            g5 = [o for _, ch in _chains(intent, diag, ops, 40.0, False, info) for o in ch
                  if o[0] == "articulate_chevron"]
            assert g5 and all(o[1].get("join_hooked") is False for o in g5)


@pytest.fixture(scope="module")
def mixed_pins(p300):
    """test_v14's chain (A's knob in B's ring, B's knob in C's ring) with the original read as A–B locked, B–C hooked
    (the hold check's first answer patched): the pin design with the optimizer's reading."""
    import ajslice.optimize.hold as HM
    from ajslice.optimize.joints import articulate_chevron
    from ajslice.tests.test_v14_loop_pins import _chain, _stack as stack14
    real = HM.hold_check
    calls = []

    def first_mixed(bodies, h, **k):
        r = real(bodies, h, **k)
        calls.append(1)
        if len(calls) == 1:
            for key, rec in r.pairs.items():
                if set(key) == {0, 1}:
                    rec.update(level="locked", free=[], lifts=None)
                elif set(key) == {1, 2}:
                    rec.update(level="hooked")
        return r
    mp = pytest.MonkeyPatch()
    mp.setattr(HM, "hold_check", first_mixed)
    try:
        st = stack14(_chain(), "SYNTH_j2c_chain")
        return articulate_chevron(st, p300, joints="pins", join_hooked=False)
    finally:
        mp.undo()


def test_in_a_mixed_model_the_locked_link_keeps_its_pin_and_the_hooked_part_is_separate(mixed_pins, p300):
    from ajslice.optimize.skeleton import count_fail_layers, section_bodies
    out, rep = mixed_pins
    by = {frozenset(int(x) for x in e["body_index"]): e for e in rep.params["links"]}
    assert by[frozenset((0, 1))]["state"] == "assemble"                  # the locked pair: its pin
    sep = by[frozenset((1, 2))]
    assert sep["state"] == "separate" and sep["original_hold"] == "hooked"
    assert len(section_bodies(out.sections)) == 3                        # parts made = parts found, none fused
    assert not count_fail_layers(out.sections, p300, reach_check=True, slicer_noise=True)


def test_the_operator_alone_still_joins_a_hooked_link_as_1_6_did(p300):
    """B-14: G5 called on its own (join_hooked's default) still sets a pin on test_v14's hooked knob-in-ring pair."""
    from ajslice.tests.test_v14_loop_pins import _pair, _run
    st, out, rep = _run(p300, _pair(), "SYNTH_j2c_pair")
    assert any(e["state"] == "assemble" for e in rep.params["links"])


# --------------------------------------------------------------------------------------------------------------------- #
# 2. separate parts never print as one piece
# --------------------------------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def peg_run(p300):
    from ajslice.optimize.candidates import optimize
    return optimize(_peg_in_ring(), p300, intent="preserve", operators=("articulate_chevron", "lowpoly_rigid"))


def test_separate_parts_that_would_fuse_in_place_are_laid_apart(peg_run, p300):
    """Blind QA L-1 (SYNTH_qa2_apart at 300-LFP / 250 µm and at 125 µm: no design at all). ,
    on laying the parts apart: "correct."."""
    from ajslice.optimize.candidates import SEPARATE_CHAIN, jointed_fused_links
    res = peg_run
    assert [c.name for c in res] == [SEPARATE_CHAIN], ([c.name for c in res], res.notes)
    c = res[0]
    assert res.separate and c.metrics.fail_layers == 0 and not jointed_fused_links(c)
    assert tuple(c.metrics.elements["bodies"]) == (2, 2)
    rep = next(r for r in c.ops if r.op == "articulate_chevron")
    links = rep.params["links"]
    assert links and all(e["state"] == "separate" for e in links)
    moved = [e for e in links if e.get("apart")]
    assert moved, [e["text"] for e in links]
    for e in moved:                                                      # each laid-apart part says so in its line
        assert f"part {e['moved_part']} prints" in e["text"] and "of its place" in e["text"]
    assert not any("already prints" in str(n) for n in res.notes)


def test_no_design_is_never_called_already_printing_when_parts_would_fuse():
    from ajslice.optimize.candidates import no_candidate_reason
    note = "Separate parts: not offered — 1 link(s) print as one piece (only the Solid body fuses)"
    # 2026-12-03 (1.8 E5c): the reason is chosen from a fact, not from the note's words — the run passes the
    # notes of the Jointed designs it did not offer for a fused link as `fused`; the assertions are unchanged
    why, _ = no_candidate_reason(None, {"fail_layers": 0}, [], [note], "preserve", False, fused=[note])
    assert "no redesign was needed" not in why and "print as one piece" in why
    why0, _ = no_candidate_reason(None, {"fail_layers": 0}, [], [], "preserve", False)
    assert why0 == "The design already prints at this size: no redesign was needed."


# --------------------------------------------------------------------------------------------------------------------- #
# 3. a part that can lie flat prints flat
# --------------------------------------------------------------------------------------------------------------------- #
def test_least_thickness_and_lying_flat_are_measured_from_the_part():
    from ajslice.optimize.joints import FLAT_TOL_SHARE, least_thickness_mm, lies_flat
    ring = shapely.Point(0, 0).buffer(0.14).difference(shapely.Point(0, 0).buffer(0.09))
    flat = [ring] * 25 + [shapely.Polygon()] * 5                      # a flat ring 50 µm tall
    t = least_thickness_mm(flat, H)
    assert t == pytest.approx(0.05, abs=1e-6)
    assert lies_flat(0.05, t, H) and lies_flat(t * (1 + FLAT_TOL_SHARE) + H, t, H)
    assert not lies_flat(t * (1 + FLAT_TOL_SHARE) + 2 * H, t, H)
    # the same ring standing on edge (its sections: the ring's cut by planes), 280 µm tall, 50 µm thick
    import numpy as np
    stand = []
    for k in range(140):
        z = (k + 0.5) * H - 0.14
        half = [abs(z) < 0.14, abs(z) < 0.09]
        xo = np.sqrt(max(0.0, 0.14 ** 2 - z * z))
        xi = np.sqrt(max(0.0, 0.09 ** 2 - z * z)) if half[1] else 0.0
        g = shapely.box(-xo, 0, xo, 0.05).difference(shapely.box(-xi, -1, xi, 1)) if half[0] else shapely.Polygon()
        stand.append(g)
    ts = least_thickness_mm(stand, H)
    assert ts == pytest.approx(0.05, abs=2e-3)
    assert not lies_flat(140 * H, ts, H)
    assert least_thickness_mm([shapely.Polygon()] * 3, H) is None


@pytest.fixture(scope="module")
def chain_poses(p300):
    from ajslice.optimize.joints import joint_gap_mm, part_pose
    from ajslice.slicer.support import NOISE_AREA_DROPLETS2
    st = _stl_stack(CHAIN3, p300, 160.0)
    raw = _raw(st)
    g, _ = joint_gap_mm(p300, "ceramic", n_layers=st.n_layers)
    noise = NOISE_AREA_DROPLETS2 * float(p300.droplet_mm) ** 2
    return st, raw, [part_pose(b, raw, [o for o in range(len(raw)) if o != b], st, p300, g, noise)
                     for b in range(len(raw))]


def test_a_ring_of_chain3_lies_flat_where_a_flat_way_up_is_usable(chain_poses):
    """A part that can lie flat prints flat: the middle ring stands on edge as modelled and the end rings lean
    20°; a flat way up is taken ahead of least support (the middle ring: flat although that adds more support than
    on edge, at 300 µm, ours).  At this test's 160 µm the end rings' flat ways up put support where the middle ring
    passes as modelled (7 µm apart there), so they are refused and least support decides — said in `tried`."""
    st, raw, recs = chain_poses
    assert len(recs) == 3
    h = float(st.layer_height_mm)
    flat = [r for r in recs if r["flat"]]
    assert flat, [r["tried"] for r in recs]
    for r in flat:
        assert r["pose"] is not None                                    # none lies flat as modelled
        assert r["layers"] * h <= r["thin_um"] / 1000.0 * 1.1 + h + 1e-9
        assert any("(lies flat)" in t for t in r["tried"])
    for r in recs:                                                      # one that cannot says why: every flat way up
        if not r["flat"]:                                               # was refused (its support would take a linked
            ft = [t for t in r["tried"] if "(lies flat)" in t]          # part's place), and only then least support
            assert ft and all("would take the place of part" in t for t in ft), r["tried"]


def test_a_part_that_lies_flat_as_modelled_keeps_its_pose(p300):
    """The keyring pair: each loop on its block lies flat as modelled (its block is its least extent) — kept."""
    from ajslice.optimize.joints import part_pose
    from ajslice.slicer.support import NOISE_AREA_DROPLETS2
    st = _stl_stack(KR_BASE, p300, 300.0)
    raw = _raw(st)
    noise = NOISE_AREA_DROPLETS2 * float(p300.droplet_mm) ** 2
    recs = [part_pose(b, raw, [1 - b], st, p300, 0.0875, noise) for b in range(2)]
    assert all(r["flat"] and r["pose"] is None for r in recs)
    assert all(all("(lies flat)" in t for t in r["tried"]) for r in recs)   # only flat ways up were weighed


def test_a_flat_turn_says_it_lies_flat():
    from ajslice.optimize.joints import pose_words, turned_reason
    pose = SimpleNamespace(text=lambda: "turned 20° about −X")
    assert "lying flat" in pose_words(1, {"pose": pose, "height_um": 56.0, "flat": True})
    assert "less support" in pose_words(1, {"pose": pose, "height_um": 56.0, "flat": False})
    assert turned_reason({0: {"flat": True}}) == "to lie flat"
    assert turned_reason({0: {"flat": False}}) == "to need less support"
    assert turned_reason({0: {"flat": True}, 1: {"flat": False}}) == "to lie flat or need less support"


def test_the_flat_tolerance_is_in_the_assumptions_registry():
    # 2026-11-16: confirmed by the maintainer — the three values are the maintainer's now, no
    # longer [ASSUMED]; the values do not change
    from ajslice.assumptions import find
    a = find("FLAT_TOL_SHARE")
    # 2026-12-13 (1.9): the source names the maintainer, not a person (was the dated quote)
    assert a is not None and "confirmed by the maintainer, 2026-11-16" in a.source and "[ASSUMED]" not in a.source
    assert a.value() == 10.0
    for name, v in (("POSE_GAIN_MIN", 10.0), ("POSE_CONFIRM_MAX", 3)):
        assert "confirmed by the maintainer, 2026-11-16" in find(name).source and find(name).value() == v


# --------------------------------------------------------------------------------------------------------------------- #
# 4. L-2: the pin as designed before the link is given up
# --------------------------------------------------------------------------------------------------------------------- #
def test_a_narrowed_pin_that_fails_the_assembled_check_is_kept_as_designed(p300, monkeypatch):
    """The fit as printed always short (patched), and — the first time a narrowed pin's parts are measured assembled —
    a closest approach under the hold gate's share of the fit (patched: 1 µm): the pin is then tried as designed (no
    narrowing), kept, says so, and still warns."""
    import ajslice.optimize.hold as HM
    import ajslice.optimize.pins as P
    from ajslice.tests.test_v14_loop_pins import _pair, _run
    from ajslice.tests.test_v17_j1b import _short_measure
    calls: list = []
    monkeypatch.setattr(P, "fit_as_printed", _short_measure(P, calls, 0.004))
    real = HM._closest
    seen: list = []

    def close_once(a, b):
        seen.append(1)
        return 0.001 if len(seen) == 1 else real(a, b)
    monkeypatch.setattr(HM, "_closest", close_once)
    st, out, rep = _run(p300, _pair(), "SYNTH_j2c_asdesigned")
    e = next(x for x in rep.params["links"] if x.get("state") == "assemble")
    assert e["as_designed_um"] == pytest.approx(1.0)
    assert e["design_clear_um"] == pytest.approx(e["clearance_um"])     # no narrowing: the fit as designed
    assert e["fit_tight"] is True and "kept as designed" in e["text"] and "warning:" in e["text"]
    assert seen                                                          # the check ran


def test_a_narrowed_pin_whose_parts_keep_their_fit_stays_narrowed(p300, monkeypatch):
    """Without the close approach the narrowing of stands (B-14)."""
    import ajslice.optimize.pins as P
    from ajslice.tests.test_v14_loop_pins import _pair, _run
    from ajslice.tests.test_v17_j1b import _short_measure
    monkeypatch.setattr(P, "fit_as_printed", _short_measure(P, [], 0.004))
    st, out, rep = _run(p300, _pair(), "SYNTH_j2c_narrowed")
    e = next(x for x in rep.params["links"] if x.get("state") == "assemble")
    assert e["as_designed_um"] is None and e["design_clear_um"] > e["clearance_um"]
    assert "kept as designed" not in e["text"]


# --------------------------------------------------------------------------------------------------------------------- #
# 5. L-5: the console line says what the record says
# --------------------------------------------------------------------------------------------------------------------- #
def test_the_console_names_a_cut_a_strut_a_pad_and_a_wall_from_the_record():
    from ajslice.cli import _design_link_lines
    from ajslice.optimize.joints import link_parts_words
    pin = {"link": 1, "state": "assemble", "shape": "pin_hole", "moved_part": "1", "onto_part": "2",
           "text": "link 1: pin in its loop — part 2 gets a 60 µm wide strut (212 µm long) and a pad under part 1's "
                   "loop, 20 µm thick on the substrate, and a 60 µm pin; part 1 keeps its shape, under its loop one "
                   "even wall from its base up to the loop's fullest slice (86 layers), rests on the pad"}
    cut = {"link": 2, "state": "loose", "pins": True,
           "text": "link 2: loose — no pin fits here; part 2 gives way: a vertical cut, 161 µm open"}
    plain = {"link": 3, "state": "separate", "text": "link 3: separate parts, as in the original; 88 µm apart"}
    assert link_parts_words(pin) == ("part 2 gets a 60 µm wide strut (212 µm long) and a pad under part 1's loop, "
                                     "20 µm thick; part 1: one even wall under its loop (86 layers)")
    assert link_parts_words(cut) == "part 2 gives way: a vertical cut, 161 µm open"
    assert link_parts_words(plain) == ""
    c = SimpleNamespace(ops=[SimpleNamespace(op="articulate_chevron", params={"links": [pin, cut, plain]})])
    out = _design_link_lines(c)
    # Tartnik 1.7a row G (2026-11-23, point 7): under each link the console now also prints the
    # record's own words in full ("  record (link N): …"), so the lines are 8, not 5. Every line of the 1.7.0 test
    # is still asserted, in the same order; the record lines are asserted word for word against the records.
    assert out[0].startswith("Link 1: pin")
    assert out[1] == "  parts (link 1): " + link_parts_words(pin)
    assert out[2] == "  record (link 1): " + pin["text"]
    assert out[3].startswith("Link 2: loose") and out[4] == "  parts (link 2): " + link_parts_words(cut)
    assert out[5] == "  record (link 2): " + cut["text"]
    assert out[6].startswith("Link 3: separate") and out[7] == "  record (link 3): " + plain["text"]
    assert len(out) == 8
    for ln in out:                                                       # every number is the record's own
        for tok in ln.replace("(", " ").replace(")", " ").replace(",", " ").split():
            if tok.replace(".", "").isdigit() and not ln.startswith("Link"):
                assert tok in pin["text"] + cut["text"] + plain["text"], tok


def test_the_separate_parts_card_says_which_part_is_laid_apart():
    from ajslice.gui.design import separate_part_rows
    links = [{"link": 1, "state": "separate", "body_index": [0, 1], "gap_um": 161.0, "apart": True,
              "moved_part": "2", "offset_mm": [0.5, 0.0],
              "text": "link 1: separate parts, as in the original; part 2 prints 0.5 mm toward +x of its place"}]
    rep = SimpleNamespace(op="articulate_chevron", params={"links": links, "separate_parts": True,
                                                            "jointed_label": "Separate parts"},
                          summary="", elements_before={"bodies": 2}, elements_after={}, details=[])
    rows = separate_part_rows(SimpleNamespace(ops=[rep], stack=SimpleNamespace(meta={}), name="Separate parts"))
    assert rows[0]["line"] == "Part 1: prints 161 µm from part 2"
    assert rows[1]["line"].startswith("Part 2: laid apart, 0.5 mm toward +x of its place")
