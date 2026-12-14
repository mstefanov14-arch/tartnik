"""v1.7 WP-J3 — the slotted loop (Mike's keyring joint, 2026-11-12 19:30; docs/v1.7/TARTNIK_v1.7_INSTRUCTIONS.md §2.3)
and Mike's correction of 2026-11-15 21:51 (chain3: "3 separate rings, or 3 slotted rings, would be the options
offered").  Every model here is a SYNTHETIC test fixture (fixtures/synthetic_v170, fixtures/synthetic_v160)."""
from __future__ import annotations

from pathlib import Path

import pytest
import shapely

from ajslice.model import ProcessProfile

FIX = Path(__file__).resolve().parents[2] / "fixtures"
NO_BODIES = FIX / "synthetic_v170" / "SYNTH_v170_no_bodies.stl"     # a keyring pair, loops only (SYNTHETIC)
KR_BASE = FIX / "synthetic_v170" / "SYNTH_v170_kr_base.stl"         # a keyring pair, each loop on a block
KR_HOLE80 = FIX / "synthetic_v170" / "SYNTH_v170_kr_hole80.stl"
CHAIN3 = FIX / "synthetic_v160" / "SYNTH_v160_chain3.stl"


@pytest.fixture(scope="module")
def p300():
    return ProcessProfile.from_nozzle(300, droplet_um=30, layer_height_um=2, critical_angle_deg=40)


def _stl_stack(path: Path, prof, height_um: float):
    import trimesh
    from ajslice.optimize.stack import stack_from_mesh
    return stack_from_mesh(trimesh.load(str(path)), prof, target_height_mm=height_um / 1000.0, name=path.stem)


def _run(path, prof, height_um, **kw):
    from ajslice.optimize.pins import articulate_pins
    st = _stl_stack(path, prof, height_um)
    return st, *articulate_pins(st, prof, join_hooked=False, **kw)


@pytest.fixture(scope="module")
def slotted(p300):
    # Changed 2026-11-16 (work-package): the standing slotted loop asked for alone — with both slotted forms the flat slotted
    # ring adds less support here and is taken (process rule, "whichever is easiest to print"; 2026-11-16
    # 10:03, "seperate links with geometry slots should be an option"); test_v17_j8 checks that choice
    return _run(NO_BODIES, p300, 300.0, slot_forms=("standing",))


# --------------------------------------------------------------------------------------------------------------------- #
# the joint itself
# --------------------------------------------------------------------------------------------------------------------- #
def test_a_locked_pair_that_takes_no_pin_gets_a_slotted_loop(slotted, p300):
    """The loops-only keyring pair: the pin's knob would be 63 % of the vertical loop (cap 40 %), the horizontal loop
    lies flat on the plate when it prints apart — one slotted loop, named so."""
    from ajslice.optimize.joints import link_kind, link_line
    from ajslice.optimize.skeleton import count_fail_layers, section_bodies
    st, out, rep = slotted
    pa = rep.params
    assert pa["jointed_label"] == "Jointed · 1 slotted loop"
    (e,) = pa["links"]
    assert link_kind(e) == "slotted loop" and e["state"] == "assemble" and e["shape"] == "slot"
    assert e["text"].startswith("link 1: slotted loop — the top of part 1's loop is opened")
    assert "slides in from above" in e["text"] and "prints standing" in e["text"]
    assert link_line(e)["line"].startswith("Link 1: part 2 prints turned — slotted loop — part 1's loop opened")
    assert pa["links_slotted"] == 1 and pa["styles"]["slotted loop"] == 1
    assert rep.elements_after["slot_links"] == 1 and rep.elements_after["moving_links"] == 1
    assert not count_fail_layers(out.sections, p300, reach_check=True, slicer_noise=True)
    assert len(section_bodies(out.sections)) == 2                       # parts made = parts found (B-7)


def test_the_slotted_loop_checks_its_hold_cut_and_fit(slotted, p300):
    """The brief's checks, recorded: hooked and lifting straight up on a local grid of the fit ÷ 6; the cut under the
    cap and the vertical loop one piece; the parts at least half the fit apart, assembled; the fit as printed measured
    from the slice (a warning when tight, never a no-go); the support the standing loop adds."""
    from ajslice.optimize.hold import ASSEMBLED_FIT_SHARE
    from ajslice.optimize.pins import CUT_MAX_SHARE, SLOT_PITCH_DIV, pin_clearance_mm
    st, out, rep = slotted
    clear, _ = pin_clearance_mm(p300)
    (s,) = rep.params["slotted"]
    assert s["hold"]["level"] == "hooked" and s["hold"]["lifts"] == "up" and s["hold"]["free"] == ["up"]
    assert s["hold"]["pitch_um"] == pytest.approx(clear * 1000 / SLOT_PITCH_DIV, abs=0.01)
    assert 0 < s["cut_share"] <= CUT_MAX_SHARE and s["dropped_um3"] == 0
    assert s["closest_um"] >= ASSEMBLED_FIT_SHARE * clear * 1000
    assert s["channel_um"] >= s["contour_um"] + 2 * clear * 1000 - 1.0
    fp = s["fit_printed_um"]
    assert fp["channel"] is not None and fp["contour"] is not None and fp["clear"] is not None
    (e,) = rep.params["links"]
    assert e["fit_tight"] == (fp["clear"] < clear * 1000 - 2.0)          # (FIT_TOL_UM)
    assert s["support_added_um3"] > 0 and s["stands"] and "support" in e["text"]


def test_the_hold_gate_puts_the_turned_part_back_and_agrees(slotted, p300):
    """The part that slides in prints turned (lying flat): the gate finds it, turns it back and judges the link as
    assembled (it moved it by its offset only before — the link would read 'locked' and 0 µm apart)."""
    from ajslice.optimize.hold import hold_gate
    st, out, rep = slotted
    b2 = rep.params["assembly"]["bodies"][1]
    assert b2.get("turn") and b2.get("pose")
    why, info = hold_gate(out, [rep], p300)
    assert why is None, why
    assert info["links"] == {"1": "hooked"}
    # reopened as an STL too (the offer gate's second check; the channel's 0.1 µm grid once made the reopened loop
    # lose 22 layers, found by the scorecard 2026-11-15)
    why2, info2 = hold_gate(out, [rep], p300, plain=True)
    assert why2 is None, why2
    assert info2["bodies"] == 2 and info2["links"] == {"1": "hooked"}


def test_turned_back_recovers_a_part_as_modelled(p300):
    """`joints.turned_back` undoes `part_pose`'s turn: the loop turned to lie flat and back is the loop as modelled."""
    from ajslice.optimize.joints import _body_sections, joint_gap_mm, part_pose, turned_back
    from ajslice.optimize.skeleton import section_bodies
    from ajslice.slicer.support import NOISE_AREA_DROPLETS2
    st = _stl_stack(NO_BODIES, p300, 300.0)
    raw = _body_sections(st, section_bodies(st.sections))
    g, _ = joint_gap_mm(p300, "ceramic", n_layers=st.n_layers)
    pr = part_pose(1, raw, [0], st, p300, g, NOISE_AREA_DROPLETS2 * float(p300.droplet_mm) ** 2)
    assert pr["pose"] is not None and pr.get("lo_mm") is not None
    back = turned_back(pr["secs_raw"], pr, st, p300)
    inter = sum(a.intersection(b).area for a, b in zip(back, raw[1]) if not a.is_empty and not b.is_empty)
    union = sum(shapely.union(a, b).area for a, b in zip(back, raw[1]))
    assert inter / union > 0.97


def test_way_on_cut_is_the_cut_assemble_made(p300):
    """The cut lifted out of `_assemble`: a bar lowered onto a block takes everything of the block within the fit of
    the bar's way down, and nothing below the bar's own underside (SYNTHETIC shapes)."""
    from ajslice.optimize.joints import ASM_SWEEP_STEP, _outer, way_on_cut
    from ajslice.optimize.stack import EMPTY
    block = shapely.box(0, 0, 0.3, 0.1)
    bar = shapely.box(0.1, -0.05, 0.16, 0.15)
    A = [block] * 20
    B = [EMPTY] * 10 + [bar] * 10
    A1, trim = way_on_cut(A, B, 0.015, 0.002)
    assert A1[0].area == pytest.approx(block.area)                       # below the bar: untouched
    cut = block.area - A1[19].area
    side = _outer(0.015) + 0.5 * ASM_SWEEP_STEP * 0.015 + 0.05 * 0.015   # the fit, as `_assemble` grew it
    assert cut == pytest.approx(0.1 * (0.06 + 2 * side), rel=0.01)      # bar + the fit on each side
    assert trim[19].contains(bar)


# --------------------------------------------------------------------------------------------------------------------- #
# where it is not built, and the link says why
# --------------------------------------------------------------------------------------------------------------------- #
def _no_pin_at_88_um(monkeypatch):
    """2026-11-24, D-160 (Mike 01:09, "sounds fine", read as yes to lowering [ASSUMED]): the keyring pair's 88 µm hole
    now takes a pin of one drop (85 µm needed at 300, 86.3 µm at 300-NMC; was 90 µm), so its slotted loop is never
    tried.  These tests judge the slotted loop where no pin is taken: the one-drop column is set one droplet / 4 wider
    (a need of 100 / 101 µm, ours), so the link reaches the slotted loop as it did under the 90 µm floor.  The pin the
    hole now takes is tested in test_v17a_w3_pins.py and by the scorecard's keyring runs."""
    import ajslice.optimize.pins as P
    monkeypatch.setattr(P, "PIN_ONE_DROP_ARC_D", 0.75)


def test_a_loop_hanging_on_its_block_is_loose_parts(p300, monkeypatch):
    """Reading 4 of §2.3: the keyring pair's horizontal loop hangs on its block 120 µm above the plate in every way up
    — it stays loose and says why.  Changed 2026-11-16 (WP-J5): Mike 2026-11-16, answer 4, "loose parts" — the line
    says why in plain words, no longer "[open with Mike]" (renamed from ``…_waits_for_mike``)."""
    _no_pin_at_88_um(monkeypatch)                      # (2026-11-24, design rule: see `_no_pin_at_88_um`)
    st, out, rep = _run(KR_BASE, p300, 300.0)
    (e,) = rep.params["links"]
    assert e["state"] == "loose"
    assert e.get("slot_wait") and e["slot_wait"]["hang_um"] > 0
    assert "nothing to rest on in the channel" in e["text"] and "open with Mike" not in e["text"]
    assert not rep.params["slotted"]


def test_a_hole_too_small_for_a_slotted_loop_says_when_it_fits(p300):
    """An 80 µm hole cannot pass one line and the fit on each side (85 µm at preset 300): loose, with the size."""
    st, out, rep = _run(KR_HOLE80, p300, 300.0)
    (e,) = rep.params["links"]
    assert e["state"] == "loose"
    assert "a slotted loop needs 85 µm" in e["text"] and "slotted loops fit when the model is about" in e["text"]


def test_titles_and_lines_count_slotted_loops():
    from ajslice.optimize.joints import jointed_title, link_line
    pins = [{"state": "assemble", "shape": "pin_hole"}] * 3
    slots = [{"state": "assemble", "shape": "slot"}] * 2
    assert jointed_title(pins + slots) == "Jointed · 3 pins, 2 slotted loops"
    assert jointed_title(slots[:1]) == "Jointed · 1 slotted loop"
    ln = link_line({"link": 2, "state": "assemble", "shape": "slot", "channel_um": 85.0, "moved_part": "3",
                    "onto_part": "2"})
    assert ln["line"] == "Link 2: slotted loop — part 2's loop opened 85 µm; part 3 slides in from above"


def test_the_scorecard_reads_a_loose_line_that_names_the_slotted_loop_as_loose():
    import importlib.util
    spec = importlib.util.spec_from_file_location("jsc", Path(__file__).resolve().parents[2] / "kit" /
                                                  "joint_scorecard.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.classify("loose — no pin fits; a slotted loop is not made: printed apart …") == "loose"
    assert m.classify("slotted loop — the top of part 1's loop is opened 99 µm") == "slotted loop"


def test_the_loose_parts_are_offered_beside_a_slotted_design():
    """Mike 2026-11-15 21:51: beside a slotted design the loose parts are their own design (the fallback chain is
    not skipped for it); `slotted_links` reads the count."""
    from types import SimpleNamespace
    from ajslice.optimize.candidates import slotted_links
    rep = SimpleNamespace(op="articulate_chevron", params={"links_slotted": 2})
    assert slotted_links(SimpleNamespace(ops=[rep])) == 2
    assert slotted_links(SimpleNamespace(ops=[SimpleNamespace(op="articulate_chevron", params={})])) == 0


def test_the_joint_coupon_has_an_opt_in_slotted_loop_row(p300):
    """A row of standing U's whose channels step the fit, each with a ring to slide down it; off by default (the
    coupon of 1.6 is unchanged); the sheet's 'slides' answers give the slide fit."""
    from ajslice import joint_coupon as jc
    a, fa = jc.joint_coupon(p300)
    b, fb = jc.joint_coupon(p300, slot_fits_um=jc.DEFAULT_SLOT_FITS_UM)
    assert not [f for f in fa if f.group == "slot"]
    ids = [f.id for f in fb if f.group == "slot"]
    assert ids == [jc.slot_id(g) for g in jc.DEFAULT_SLOT_FITS_UM]
    assert len(b.paths) > len(a.paths) and "slotted loop" in b.scale_note
    s15 = jc.slot_cell_sizes(p300, 15)
    assert s15["channel"] * 1000 == pytest.approx(float(p300.line_width_mm) * 1000 + 30)
    rows = jc.joint_sheet_rows(fb)
    for r in rows:
        if r["feature_id"].startswith("S"):
            r["measured"] = "yes" if float(r["gap_um"]) >= 15 else "no"
    res, notes = jc.fit_joint_report(rows)
    # Changed 2026-11-23 (Tartnik 1.7a A5, FOLLOWUPS_v1.7a row T: a fit value nothing reads is removed from the
    # report with the reason): the fit (was res["joint_slot_fit_um"] == 15) is in the notes, said to be for the record
    assert "joint_slot_fit_um" not in res
    assert any(n.startswith("slotted loops: the smallest fit that slid") and ": 15 µm — " in n and "joint_fit_um" in n for n in notes), notes
    assert "joint_slot_fit_um" not in jc.fit_joint_report(jc.joint_sheet_rows(fa))[0]
    assert not [n for n in jc.fit_joint_report(jc.joint_sheet_rows(fa))[1] if n.startswith("slotted loops: the smallest fit that slid")]


@pytest.mark.nightly
def test_chain3_gets_no_slotted_loop_and_says_the_measured_reason(p300):
    """SYNTH_v160_chain3 at 300 µm (77 s, ours): one channel through the upright ring for both flat-lying rings as
    they print (their support included) would cut 58 % of it; one ring's channel alone cuts through the ring's wire
    inside that ring's hole, so it would slide off sideways — no slotted loop is offered, and each link says why.
    Changed 2026-11-16 (WP-J8): the standing form asked for alone — with both forms chain3 now gets the flat slotted
    ring (Mike 2026-11-16 10:03, "seperate links with geometry slots should be an option"; test_v17_j8)."""
    st, out, rep = _run(CHAIN3, p300, 300.0, slot_forms=("standing",))
    assert not rep.params["slotted"]
    txt = " ".join(e["text"] for e in rep.params["links"])
    assert "one channel per loop" in txt and "slides out sideways" in txt


def test_the_new_values_are_in_the_assumptions_registry():
    from ajslice.assumptions import find
    assert find("SLOT_PITCH_DIV", "ajslice.optimize.pins") is not None
    for n in ("DEFAULT_SLOT_FITS_UM", "SLOT_BASE_LAYERS", "SLOT_LAYERS", "SLOT_ARM_Y_L", "SLOT_RING_LAYERS"):
        e = find(n, "ajslice.joint_coupon")
        assert e is not None and "[ASSUMED]" in e.source


def test_a_loop_flipped_onto_its_support_still_hangs(monkeypatch):
    """Reading 4 judges the loop's own material, not the support it prints on: at 300-NMC the keyring pair's
    horizontal part prints upside down, its loop 8 layers up on support that reaches the plate — still loose (the first
    scorecard after the build offered a slotted loop here; found and fixed 2026-11-15)."""
    _no_pin_at_88_um(monkeypatch)                      # (2026-11-24, design rule: see `_no_pin_at_88_um`)
    nmc = ProcessProfile.from_nozzle("300-NMC")
    st, out, rep = _run(KR_BASE, nmc, 300.0)
    (e,) = rep.params["links"]
    assert e["state"] == "loose" and e.get("slot_wait") and not rep.params["slotted"]
