"""v1.7 WP-J8 — the flat slotted ring (Mike 2026-11-15 21:51, "3 separate rings, or 3 slotted rings, would be the
options offered"; 21:57, "whichever is easiest to print"; 2026-11-16 10:03, "seperate links with geometry slots should
be an option") and three things WP-J5 found: a part the original does not hold is laid apart, never cut (Mike
2026-11-16 10:14); no "[open with Mike]" for one channel per loop; a static pattern whose units would print joined says
so.  Every model here is a SYNTHETIC test fixture (fixtures/synthetic_v170, fixtures/synthetic_v160) or is built here
from boxes (also synthetic)."""
from __future__ import annotations

from pathlib import Path

import pytest

from ajslice.model import ProcessProfile

FIX = Path(__file__).resolve().parents[2] / "fixtures"
NO_BODIES = FIX / "synthetic_v170" / "SYNTH_v170_no_bodies.stl"     # a keyring pair, loops only (SYNTHETIC)
KR_BASE = FIX / "synthetic_v170" / "SYNTH_v170_kr_base.stl"         # a keyring pair, each loop on a block (SYNTHETIC)
KR_HOLE140 = FIX / "synthetic_v170" / "SYNTH_v170_kr_hole140.stl"   # a keyring pair whose loop takes a pin (SYNTHETIC)
CHAIN3 = FIX / "synthetic_v160" / "SYNTH_v160_chain3.stl"           # three linked rings (SYNTHETIC)


@pytest.fixture(scope="module")
def p300():
    return ProcessProfile.from_nozzle(300, droplet_um=30, layer_height_um=2, critical_angle_deg=40)


def _stack(mesh, prof, height_um: float, name: str = "synthetic"):
    from ajslice.optimize.stack import stack_from_mesh
    return stack_from_mesh(mesh, prof, target_height_mm=height_um / 1000.0, name=name)


def _stl_stack(path: Path, prof, height_um: float):
    import trimesh
    return _stack(trimesh.load(str(path)), prof, height_um, path.stem)


def _run(st, prof):
    from ajslice.optimize.pins import articulate_pins
    return articulate_pins(st, prof, join_hooked=False)


def _box(x0, y0, z0, x1, y1, z1):
    import trimesh
    b = trimesh.creation.box(extents=(x1 - x0, y1 - y0, z1 - z0))
    b.apply_translation(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    return b


def _part_volumes(out, h):
    from ajslice.optimize.skeleton import section_bodies
    from ajslice.optimize.joints import _body_sections
    return sorted(sum(float(s.area) for s in b if s is not None and not s.is_empty) * h * 1e9
                  for b in _body_sections(out, section_bodies(out.sections)))


# --------------------------------------------------------------------------------------------------------------------- #
# 1. a part the original does not hold, inside a jointed design, is laid apart whole — never cut (work-package's finding;
#    process rule: separate bodies are "split and spread", never cut)
# --------------------------------------------------------------------------------------------------------------------- #
def test_two_unheld_blocks_within_the_print_gap_are_laid_apart_whole(p300):
    """The pin operator's path without loops: two blocks 30 µm apart (the print gap at preset 300 is 87.5 µm), held by
    nothing — the smaller prints laid apart, whole; nothing is cut (1.6 cut it 88 µm open in place)."""
    import trimesh
    m = trimesh.util.concatenate([_box(0, 0, 0, 0.3, 0.3, 0.2), _box(0.33, 0.05, 0, 0.43, 0.25, 0.15)])
    st = _stack(m, p300, 200.0)
    out, rep = _run(st, p300)
    (e,) = rep.params["links"]
    assert e["state"] == "separate" and e["apart"] is True and e["cut_mm3"] == 0.0
    assert "laid apart, whole" in e["text"] and "gives way" not in e["text"]
    h = float(st.layer_height_mm)
    assert _part_volumes(out, h) == pytest.approx(_part_volumes(st, h), rel=1e-3)
    assert not any(b.get("dz_layers") for b in rep.params["assembly"]["bodies"])   # (laid apart is not set on a pin)


def test_an_unheld_block_beside_a_pinned_keyring_is_laid_apart_whole(p300):
    """The pins-in-loops path: the keyring pair whose loop takes a pin, and a block 30 µm beside the part with the pin
    (which stays where it is) — the block prints laid apart, whole; the pin link keeps its pin.  (1.6 / v17 before
    WP-J8: "part 1 gives way: a vertical cut, 88 µm open" — 19 % of the block, ours.)"""
    import trimesh
    m = trimesh.util.concatenate([trimesh.load(str(KR_HOLE140)), _box(-0.78, -0.15, 0, -0.48, 0.15, 0.1)])
    st = _stack(m, p300, 300.0)
    out, rep = _run(st, p300)
    assert rep.params["links_pins"] == 1
    sep = [e for e in rep.params["links"] if e["state"] == "separate"]
    assert sep and all(e["apart"] and e["cut_mm3"] == 0.0 and "gives way" not in e["text"] for e in sep)
    h = float(st.layer_height_mm)
    vb = min(_part_volumes(st, h))                     # (the block, whole where it prints)
    assert min(_part_volumes(out, h)) == pytest.approx(vb, rel=1e-3)


# --------------------------------------------------------------------------------------------------------------------- #
# 3. a static pattern whose units would print joined: said plainly (never "no redesign was needed")
# --------------------------------------------------------------------------------------------------------------------- #
def test_a_pattern_whose_units_would_print_joined_says_so():
    from ajslice.optimize.candidates import no_candidate_reason
    note = ("the model is a pattern of 9 like separate bodies (3 × 3), 60 µm apart where they come closest: they are "
            "not spread over the plate as loose parts; a redesign of such a pattern (fewer, larger units, or the same "
            "count resized so the gaps open) is not built yet, and its gaps are narrower than the 88 µm print gap, so "
            "the units print joined")
    # 2026-12-03 (1.8 wave 3, E5c): the reason is chosen from a fact, not from the note's words — the run passes the
    # pattern's note as `pattern_joined` (set where it finds the units print joined); the assertions are unchanged
    why, sug = no_candidate_reason(None, {"fail_layers": 0}, [], [note], "preserve", False, pattern_joined=note)
    assert "would print joined" in why and "not built yet" in why
    assert "no redesign was needed" not in why and not sug
    why2, _ = no_candidate_reason(None, {"fail_layers": 0}, [], [], "preserve", False)
    assert why2 == "The design already prints at this size: no redesign was needed."


# --------------------------------------------------------------------------------------------------------------------- #
# 5. the joint coupon's opt-in flat slotted-ring row
# --------------------------------------------------------------------------------------------------------------------- #
def test_the_joint_coupon_has_an_opt_in_flat_slotted_ring_row(p300):
    import shapely
    from ajslice import joint_coupon as jc
    a, fa = jc.joint_coupon(p300)
    b, fb = jc.joint_coupon(p300, ring_fits_um=(10, 15, 20))
    assert not [f for f in fa if f.group == "ring"]
    assert [f.id for f in fb if f.group == "ring"] == ["R10", "R15", "R20"]
    assert "flat slotted ring" in b.scale_note and len(b.paths) > len(a.paths)
    rs = jc.ring_cell_sizes(p300, 15)
    assert rs["gap"] * 1000 == pytest.approx(float(p300.line_width_mm) * 1000 + 30)
    # the gap as drawn, edge to edge, on the C-ring's top side
    f15 = next(f for f in fb if f.id == "R15")
    cx, cy = f15.xy_mm
    top = shapely.box(cx - rs["half_w"], cy + rs["half_h"] - rs["L"], cx, cy + rs["half_h"] + 0.01)
    ps = list(shapely.get_parts(b.design[0].intersection(top)))
    assert len(ps) == 2 and ps[0].distance(ps[1]) * 1000 == pytest.approx(rs["gap"] * 1000, abs=0.5)
    rows = jc.joint_sheet_rows(fb)
    for r in rows:
        if r["feature_id"].startswith("R"):
            r["measured"] = "yes" if float(r["gap_um"]) >= 15 else "no"
    res, _notes = jc.fit_joint_report(rows)
    # Changed 2026-11-23 (Tartnik 1.7a A5, FOLLOWUPS_v1.7a row T: a fit value nothing reads is removed from the
    # report with the reason): the fit (was res["joint_ring_fit_um"] == 15) is in the notes, said to be for the record
    assert "joint_ring_fit_um" not in res
    assert any(n.startswith("flat slotted rings: the smallest fit that threaded") and ": 15 µm — " in n and "joint_fit_um" in n for n in _notes), _notes
    assert "joint_ring_fit_um" not in jc.fit_joint_report(jc.joint_sheet_rows(fa))[0]
    assert not [n for n in jc.fit_joint_report(jc.joint_sheet_rows(fa))[1] if n.startswith("flat slotted rings: the smallest fit that threaded")]


# --------------------------------------------------------------------------------------------------------------------- #
# the flat slotted ring itself (the loops-only keyring pair: both forms are possible there)
# --------------------------------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def flat(p300):
    st = _stl_stack(NO_BODIES, p300, 300.0)
    return (st, *_run(st, p300))


def test_the_easier_slotted_form_is_taken_and_both_are_reported(flat, p300):
    """Mike 2026-11-15 21:57, "whichever is easiest to print": support added first, then the share cut.  On the
    loops-only pair the standing loop needs support under its arch, the flat ring none (ours: 222,529 µm³ against 0
    at 300 µm) — the flat ring is taken, and the link reports both forms' numbers side by side."""
    from ajslice.optimize.joints import link_kind, link_line
    st, out, rep = flat
    pa = rep.params
    assert pa["jointed_label"] == "Jointed · 1 slotted ring"
    (e,) = pa["links"]
    assert link_kind(e) == "flat slotted ring" and e["form"] == "flat" and e["state"] == "assemble"
    fs, fst = e["forms"]["flat"], e["forms"]["standing"]
    assert fs["ok"] and fst["ok"]
    assert (fs["support_um3"], fs["share"]) < (fst["support_um3"], fst["share"])
    assert "flat slotted ring:" in e["text"] and "standing slotted loop:" in e["text"]
    assert pa["links_slotted"] == 1 and pa["links_slotted_flat"] == 1 and pa["styles"]["flat slotted ring"] == 1
    ln = link_line(e)["line"] + " " + link_line(e).get("more", "")
    assert "flat slotted ring" in ln and "comes apart only back through its gap" in ln


def test_the_gap_rule_least_material_cut_and_the_gap_wide_enough(flat, p300):
    """The rule: of the two ways (the vertical loop opened where the other comes down onto it; the horizontal loop
    opened where the other comes up into it), the one that cuts the least material, one piece, under the cap, lying
    flat; the gap passes the other part's wire as it prints with the fit on each side; cut straight."""
    from ajslice.optimize.pins import CUT_MAX_SHARE, pin_clearance_mm
    st, out, rep = flat
    clear, _ = pin_clearance_mm(p300)
    (s,) = rep.params["slotted"]
    ways = s["forms"]["flat"]["ways"]
    assert len(ways) == 2                                  # (either part of the link opened)
    ok = [w for w in ways if w["ok"]]
    assert len(ok) == 1 and ok[0]["opened_part"] == s["vertical_part"]
    assert ok[0]["cut"] == "straight down where it prints"  # (no new underside: nothing in the gap needs support)
    others = [w for w in ways if not w["ok"] and "why" not in w]
    assert all(ok[0]["cut_um3"] <= w["cut_um3"] for w in others)
    assert 0 < s["cut_share"] <= CUT_MAX_SHARE and s["dropped_um3"] == 0
    assert s["gap_um"] >= s["contour_um"] + 2 * clear * 1000 - 1.0
    assert s["form"] == "flat" and not s["stands"]


def test_the_flat_ring_checks_hold_one_piece_no_fail_and_the_gate(flat, p300):
    """Checks after the cut: each part one piece; no failing layer; the hold, assembled, comes apart only one way —
    back out through the gap (hooked, on a local grid of the fit ÷ 6); the parts at least half the fit apart; the offer
    gate's hold check agrees on the design and on its STL reopened."""
    from ajslice.optimize.hold import ASSEMBLED_FIT_SHARE, hold_gate
    from ajslice.optimize.pins import pin_clearance_mm
    from ajslice.optimize.skeleton import count_fail_layers, section_bodies
    st, out, rep = flat
    clear, _ = pin_clearance_mm(p300)
    (s,) = rep.params["slotted"]
    assert s["hold"]["free"] and s["hold"]["through_gap"]             # (it comes apart, as cut …)
    assert s["hold"]["gap_filled"] == "locked"                          # (… and only through its gap)
    assert s["closest_um"] >= ASSEMBLED_FIT_SHARE * clear * 1000
    assert not count_fail_layers(out.sections, p300, reach_check=True, slicer_noise=True)
    assert len(section_bodies(out.sections)) == 2
    assert all(b.get("turn") for b in rep.params["assembly"]["bodies"])        # (both print turned, lying flat)
    why, info = hold_gate(out, [rep], p300)
    assert why is None, why
    assert info["links"] == {"1": "through its gap"}
    why2, info2 = hold_gate(out, [rep], p300, plain=True)
    assert why2 is None, why2
    (e,) = rep.params["links"]
    assert e["hold_readings"]["gap_filled"] == "locked" and e["hold_readings"]["as_cut"] != "locked"
    assert "comes apart only back through its gap" in e["text"] and e["gap_fill"]


def test_the_gate_refuses_a_flat_ring_with_a_second_way_out(flat, p300):
    """Orchestrator 2026-11-16 (the rule of WP-J8's proposal): a flat ring passes the offer gate only when the gap is
    its only way apart.  The same design whose record puts back a piece that does not fill the gap (or none at all)
    is refused, and says why."""
    import copy
    import shapely
    from types import SimpleNamespace
    from ajslice.optimize.hold import hold_gate
    st, out, rep = flat
    pa = copy.deepcopy(rep.params)
    (e,) = pa["links"]
    far = shapely.box(5.0, 5.0, 5.01, 5.01).wkt
    e["gap_fill"] = [[k, far] for k, _w in e["gap_fill"]]
    why, info = hold_gate(out, [SimpleNamespace(op="articulate_chevron", params=pa)], p300)
    assert why is not None and "with the gap filled part" in why and "only through its gap" in why
    e["gap_fill"] = []
    why, _ = hold_gate(out, [SimpleNamespace(op="articulate_chevron", params=pa)], p300)
    assert why is not None and "does not say what the gap took" in why


def test_the_gate_reads_a_standing_loop_and_a_pin_as_before(p300):
    """Only flat slotted links take the new rule: a standing slotted loop reads hooked and a pin link hooked, and
    their entries (no "form": "flat") never reach it."""
    from ajslice.optimize.hold import hold_gate
    from ajslice.optimize.pins import articulate_pins
    st = _stl_stack(NO_BODIES, p300, 300.0)
    out, rep = articulate_pins(st, p300, join_hooked=False, slot_forms=("standing",))
    assert all(e.get("form") != "flat" for e in rep.params["links"])
    why, info = hold_gate(out, [rep], p300)
    assert why is None and info["links"] == {"1": "hooked"}
    st2 = _stl_stack(KR_HOLE140, p300, 300.0)
    out2, rep2 = articulate_pins(st2, p300, join_hooked=False)
    assert rep2.params["links_pins"] == 1
    why2, info2 = hold_gate(out2, [rep2], p300)
    assert why2 is None and info2["links"] == {"1": "hooked"}


def test_the_forms_can_be_asked_for_one_at_a_time(p300):
    st = _stl_stack(NO_BODIES, p300, 300.0)
    from ajslice.optimize.pins import articulate_pins
    _o, rep = articulate_pins(st, p300, join_hooked=False, slot_forms=("flat",))
    assert rep.params["jointed_label"] == "Jointed · 1 slotted ring"
    _o, rep = articulate_pins(st, p300, join_hooked=False, slot_forms=())
    (e,) = rep.params["links"]
    assert e["state"] == "loose" and "no slotted loop: standing, not asked for; flat, not asked for" in e["text"]


def test_a_keyring_whose_loop_hangs_on_a_body_gets_neither_slotted_form(p300, monkeypatch):
    """Mike 2026-11-16 (10:03, answer 4): a keyring whose flat loop hangs on a body above the plate stays loose parts —
    neither the standing loop nor the flat ring is made there, and the line says why."""
    # 2026-11-24, design rule (maintainer 01:09, "sounds fine", read as yes to lowering [ASSUMED]): the pair's 88 µm hole now takes
    # a pin of one drop (85 µm needed at preset 300; was 90 µm), so no slotted form is tried.  This test judges the
    # slotted forms where no pin is taken: the one-drop column is set one droplet / 4 wider (a need of 100 µm, ours), as
    # under the 90 µm floor.  The pin the hole now takes: test_v17a_w3_pins.py and the scorecard's keyring runs
    import ajslice.optimize.pins as P
    monkeypatch.setattr(P, "PIN_ONE_DROP_ARC_D", 0.75)
    st = _stl_stack(KR_BASE, p300, 300.0)
    out, rep = _run(st, p300)
    (e,) = rep.params["links"]
    assert e["state"] == "loose" and not rep.params["slotted"]
    assert "neither slotted form, standing or flat, is made" in e["text"] and "loose parts" in e["text"]


def test_the_loose_parts_design_is_still_offered_beside_a_flat_ring():
    """Mike 2026-11-15 21:51 ("3 separate rings, or 3 slotted rings"): a design with flat slotted rings counts as
    slotted, so the Loose parts design is still made beside it."""
    from types import SimpleNamespace
    from ajslice.optimize.candidates import slotted_links
    rep = SimpleNamespace(op="articulate_chevron", params={"links_slotted": 2, "links_slotted_flat": 2})
    assert slotted_links(SimpleNamespace(ops=[rep])) == 2


def test_titles_name_the_two_forms_apart():
    from ajslice.optimize.joints import jointed_title
    st_ = {"state": "assemble", "shape": "slot"}
    fl_ = {"state": "assemble", "shape": "slot", "form": "flat"}
    assert jointed_title([fl_, fl_]) == "Jointed · 2 slotted rings"
    assert jointed_title([st_, st_]) == "Jointed · 2 slotted loops"
    sep = {"state": "separate", "body_index": [1, 2]}
    assert jointed_title([fl_, fl_, sep]) == "Jointed · 2 slotted rings, 1 separate"     # (chain3: six words)
    assert jointed_title([st_]) == "Jointed · 1 slotted loop"


def test_the_scorecard_counts_either_slotted_form_as_slotted():
    import importlib.util
    spec = importlib.util.spec_from_file_location("jsc", Path(__file__).resolve().parents[2] / "kit" /
                                                  "joint_scorecard.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.classify("flat slotted ring — the original holds parts 1 and 2 linked") == "flat slotted ring"
    assert m.SLOTTED_ANY["flat slotted ring"] == m.SLOTTED_ANY["slotted loop"]


def test_the_new_values_are_in_the_assumptions_registry():
    from ajslice.assumptions import find
    e = find("LOST_OPEN_MM", "ajslice.optimize.pins")
    assert e is not None and "[ASSUMED]" in e.source
    e = find("RING_LAYERS", "ajslice.joint_coupon")
    assert e is not None and "[ASSUMED]" in e.source


def test_what_a_cut_took_is_read_without_the_grids_slivers():
    """`_lost`: a part on the 0.1 µm grid against itself as modelled leaves only slivers — nothing is read as cut; a
    real cut is read whole (SYNTHETIC squares)."""
    import shapely
    from ajslice.optimize.pins import SNAP_MM, _lost
    a = shapely.Point(0, 0).buffer(0.1, quad_segs=16)
    b = shapely.set_precision(a, SNAP_MM)
    assert all(x.is_empty or x.area < 1e-12 for x in _lost([a], [b]))
    c = a.difference(shapely.box(-0.02, 0.0, 0.02, 0.2))
    (lost,) = _lost([a], [shapely.set_precision(c, SNAP_MM)])
    assert lost.area == pytest.approx(a.intersection(shapely.box(-0.02, 0.0, 0.02, 0.2)).area, rel=0.05)


@pytest.mark.nightly
def test_chain3_gets_flat_slotted_rings_every_ring_one_piece(p300):
    """SYNTH_v160_chain3 at 300 µm (about 130 s, ours): the standing loop is refused for link 2 (one channel per loop
    over the cap) and adds more support for link 1; each link gets a flat slotted ring — one ring opened where the
    other passes, cut straight down where it prints; every ring one piece, lying flat, no failing layer; the offer
    gate reads each link "through its gap" (the gap filled: locked); both forms reported."""
    from ajslice.optimize.hold import hold_gate
    from ajslice.optimize.pins import CUT_MAX_SHARE
    from ajslice.optimize.skeleton import count_fail_layers, section_bodies
    st = _stl_stack(CHAIN3, p300, 300.0)
    out, rep = _run(st, p300)
    pa = rep.params
    assert pa["jointed_label"] == "Jointed · 2 slotted rings, 1 separate"
    assert pa["links_slotted_flat"] == 2 and len(pa["slotted"]) == 2
    assert len({s["vertical_part"] for s in pa["slotted"]}) == 2        # (no ring takes two gaps)
    for s in pa["slotted"]:
        assert 0 < s["cut_share"] <= CUT_MAX_SHARE and s["hold"]["through_gap"]
        assert s["forms"]["standing"] is not None and s["forms"]["flat"]["ok"]
    assert not count_fail_layers(out.sections, p300, reach_check=True, slicer_noise=True)
    assert len(section_bodies(out.sections)) == 3
    why, info = hold_gate(out, [rep], p300)
    assert why is None and info["links"] == {"1": "through its gap", "2": "through its gap"}
