"""WP-J5 (wave 4): separate parts are laid apart, never cut open; Mike's answers of 2026-11-16.

* Mike 2026-11-15 14:55, answer 2 (a loose pair that would print fused: lay the parts apart — "correct.") and
  2026-11-16 10:14 ("for loose parts and designs, (such as the manta) yes, you can just split and spread a bit more.
  But it depends on whether the stl has a collection of distinct gaps to separate bodies, or not."): a part the
  original does not hold stays where it is, whole, when it already prints apart there; else it is laid apart on the
  plate, whole; the 1.6 cut in place only behind `SEPARATE_CUT_LAST` (off).  Blind QA of wave 3, L-2.
* No ring of a part is opened by the Separate parts design (QA's hooked model, copied: fixtures/synthetic_v170_j5/).
* One static body is never split into parts (Mike 2026-11-16 10:14: "If printing a non-articulating structure, or
  something static ... cut should be the preferred as opposed to finding an artificial split").
* L-5 (a link's line is never cut off; the material per link is said) and L-6 (the pin-fit height as designed).
* Mike 2026-11-16, answer 4 ("loose parts") and answer 6 ("these assumptions seem fine").
SYNTHETIC fixtures only; every number is ours.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from ajslice.model import ProcessProfile

FIX = Path(__file__).resolve().parents[2] / "fixtures"
J5 = FIX / "synthetic_v170_j5"


def _prof(preset: str, crit: float | None = None) -> ProcessProfile:
    if preset == "300":
        return ProcessProfile.from_nozzle(300, droplet_um=30.0, layer_height_um=2.0,
                                          critical_angle_deg=40.0 if crit is None else crit)
    p = ProcessProfile.from_nozzle(preset)
    return p if crit is None else ProcessProfile.from_nozzle(preset, critical_angle_deg=crit)


def _stack(name: str, prof, height_um: float):
    import trimesh
    from ajslice.optimize.stack import stack_from_mesh
    return stack_from_mesh(trimesh.load(str(J5 / name)), prof, target_height_mm=height_um / 1000.0, name=name)


# --------------------------------------------------------------------------------------------------------------------- #
# 1. the order: whole where it is, else laid apart whole; the cut only behind one constant
# --------------------------------------------------------------------------------------------------------------------- #
def test_the_separate_parts_chain_lays_apart_first_and_the_cut_is_one_constant():
    from ajslice.assumptions import find
    from ajslice.optimize import candidates as C
    from ajslice.optimize.contracts import Diagnosis
    info = C.BodyInfo(2, 2, False, 1)
    info.held = 0
    ops, _ = C.available_ops()
    diag = Diagnosis(reasons=[], printable=False, suggested_ops=())
    assert C.SEPARATE_CUT_LAST is False
    ch = C._chains("preserve", diag, ops, 40.0, False, info)
    assert ch == [(C.SEPARATE_CHAIN, [("articulate_chevron", {"loose_only": True, "join_hooked": False,
                                                              "separate_apart": True})])]
    a = find("SEPARATE_CUT_LAST")
    assert a is not None and a.value() is False and "process rule" in a.source


def _two_blocks(gap_um: float, n: int = 40):
    """SYNTHETIC: two blocks 200 × 200 µm side by side, ``gap_um`` apart, ``n`` layers of 2 µm."""
    import shapely
    from ajslice.optimize.contracts import SectionStack
    from ajslice.optimize.stack import as_section
    g = gap_um / 1000.0
    a = shapely.box(0.0, 0.0, 0.2, 0.2)
    b = shapely.box(0.2 + g, 0.0, 0.4 + g, 0.2)
    secs = [as_section(shapely.union(a, b)) for _ in range(n)]
    z = [0.001 + 0.002 * k for k in range(n)]
    return SectionStack(sections=secs, z_mm=z, layer_height_mm=0.002, name=f"SYNTH_two_blocks_{gap_um:g}")


@pytest.mark.parametrize("preset,crit", [("300", None), ("300-LFP", None), ("300", 47.0)])
def test_a_pair_closer_than_the_print_gap_is_laid_apart_whole(preset, crit):
    """Two blocks 40 µm apart (closer than the print gap at every preset here): one is laid apart on the plate, both
    keep every layer's area — nothing is cut — and the line says where it prints."""
    from ajslice.optimize.joints import _vol, articulate_chevron, link_lines
    p = _prof(preset, crit)
    st = _two_blocks(40.0)
    out, rep = articulate_chevron(st, p, joints="tiers", loose_only=True, join_hooked=False, separate_apart=True)
    (e,) = rep.params["links"]
    assert e["state"] == "separate" and e["apart"] and e["moved_part"] and float(e["cut_mm3"]) == 0.0
    assert abs(_vol(out.sections) - _vol(st.sections)) <= 1e-3 * _vol(st.sections)
    assert rep.elements_after["fused_links"] == 0
    (ln,) = link_lines(rep)
    assert "printed apart, whole" in ln["line"] and "mm toward" in ln["line"], ln
    assert "whole" in e["text"]


@pytest.mark.parametrize("preset,crit", [("300", None), ("300-LFP", None), ("300", 47.0)])
def test_a_pair_already_apart_stays_where_it_is(preset, crit):
    """Two blocks 300 µm apart are not linked at all; at 200 µm (past every print gap here) nothing moves either."""
    from ajslice.optimize.joints import articulate_chevron
    p = _prof(preset, crit)
    st = _two_blocks(200.0)
    out, rep = articulate_chevron(st, p, joints="tiers", loose_only=True, join_hooked=False, separate_apart=True)
    for e in rep.params.get("links") or []:
        assert not e["apart"] and float(e["cut_mm3"]) == 0.0
    assert all(s.symmetric_difference(t).area < 1e-9 for s, t in zip(out.sections, st.sections))


def test_the_loose_parts_fallback_of_an_articulated_model_lays_a_separate_link_apart():
    """The Jointed half's Loose parts chain (``loose_only``, ``join_hooked`` False) of a model with a held link: its
    link the original does not hold is laid apart whole too (``separate_apart`` defaults on with ``join_hooked``
    False)."""
    from ajslice.optimize.joints import articulate_chevron
    out, rep = articulate_chevron(_two_blocks(40.0), _prof("300"), joints="tiers", loose_only=True, join_hooked=False)
    (e,) = rep.params["links"]
    assert e["apart"] and float(e["cut_mm3"]) == 0.0


def test_the_cut_fallback_says_how_much_it_removes():
    """Where a cut is still made (the fallback chains, `SEPARATE_CUT_LAST` on), the link says µm³ and % of the part."""
    from ajslice.optimize.joints import articulate_chevron, link_lines, link_parts_words
    p = _prof("300")
    out, rep = articulate_chevron(_two_blocks(40.0), p, joints="tiers", loose_only=True, join_hooked=False,
                                  separate_apart=False)
    (e,) = rep.params["links"]
    if not float(e["cut_mm3"]):
        pytest.skip("laid apart here: no cut to describe")
    assert "removes" in e["text"] and "µm³" in e["text"] and "% of part" in e["text"]
    (ln,) = link_lines(rep)
    assert "cut in place" in ln["line"] and "µm³" in ln["line"]
    assert "removes" in link_parts_words(e)


# --------------------------------------------------------------------------------------------------------------------- #
# 2. no ring of a part is opened (QA's hooked model, copied)
# --------------------------------------------------------------------------------------------------------------------- #
def _holes(geom) -> int:
    from ajslice.optimize.stack import section_parts
    return sum(len(list(pp.interiors)) for pp in section_parts(geom) if pp.area > 1e-6)


def test_the_hooked_ring_keeps_its_hole():
    """SYNTH_j5_hooked (QA's pentagon ring hooked in an open U) at 300 / 220 µm: QA found the ring cut open (1 hole in
    the original's section at z 87 µm, 0 in the design).  The Separate parts design keeps every hole of every layer."""
    from ajslice.optimize.joints import articulate_chevron
    p = _prof("300")
    st = _stack("SYNTH_j5_hooked.stl", p, 220.0)
    out, rep = articulate_chevron(st, p, joints="tiers", loose_only=True, join_hooked=False, separate_apart=True)
    assert all(float(e["cut_mm3"]) == 0.0 for e in rep.params["links"])
    k87 = min(range(st.n_layers), key=lambda k: abs(float(st.z_mm[k]) - 0.087))
    assert _holes(st.sections[k87]) >= 1
    assert _holes(out.sections[k87]) == _holes(st.sections[k87])
    assert sum(map(_holes, out.sections)) >= sum(map(_holes, st.sections))


# --------------------------------------------------------------------------------------------------------------------- #
# 3. one static body is never split (process rule)
# --------------------------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset,crit", [("300", None), ("300-LFP", None), ("300", 47.0)])
def test_one_body_with_a_slot_narrower_than_the_gap_is_never_split(preset, crit):
    """SYNTH_j5_slot_block: one body with two 50 µm slots (narrower than the print gap here).  It is one body: it is
    never read as linked parts, never gets a Separate parts design, and no design splits it.  (Today, ours: at all
    three it "already prints at this size" — a slot inside one body that prints closed fails no layer, so no gap
    operator runs and no design is made.)"""
    import trimesh
    from ajslice.optimize.candidates import SEPARATE_CHAIN, body_info, optimize
    p = _prof(preset, crit)
    st = _stack("SYNTH_j5_slot_block.stl", p, 200.0)
    info = body_info(st, p)
    assert info.bodies == 1 and not info.articulated
    res = optimize(trimesh.load(str(J5 / "SYNTH_j5_slot_block.stl")), p, intent="preserve",
                   target_height_mm=0.2)
    assert not res.separate and not res.articulated
    assert len(res) == 0 or all(c.metrics.fail_layers == 0 for c in res)
    for c in res:
        assert c.name != SEPARATE_CHAIN
        assert not any(r.op == "articulate_chevron" for r in c.ops)
        assert tuple(c.metrics.elements["bodies"])[1] <= 1, (c.name, c.metrics.elements["bodies"])


# --------------------------------------------------------------------------------------------------------------------- #
# 4. L-5 and L-6
# --------------------------------------------------------------------------------------------------------------------- #
def test_a_link_line_is_never_cut_off_and_the_rest_follows():
    from ajslice.cli import _design_link_lines
    from ajslice.optimize.joints import LINE_MAX, link_lines
    from types import SimpleNamespace
    e = {"link": 1, "state": "assemble", "shape": "slot", "onto_part": "1", "moved_part": "2", "channel_um": 94.0,
         "fit_warning": {"text": "x"}, "turned": [{"part": "2"}],
         "text": "link 1: slotted loop — the top of part 1's loop is opened 94 µm (one channel, 15 µm clear of part "
                 "2's contour, which prints as one 55 µm line; 158,649 µm³ cut, 8 % of part 1); part 2 slides in from "
                 "above and lifts straight off upward; part 1 prints standing, as modelled, on 1,419,632 µm³ of added "
                 "support; as printed -8 µm clear"}
    (ln,) = link_lines([e])
    assert len(ln["line"]) <= LINE_MAX and not ln["line"].endswith("…")
    assert ln["more"] and "slides in from above" in ln["line"] + " " + ln["more"]
    assert "1,419,632 µm³ of added support" in ln["parts"] and "158,649 µm³ cut, 8 % of part 1" in ln["parts"]
    out = _design_link_lines(SimpleNamespace(ops=[SimpleNamespace(op="articulate_chevron", params={"links": [e]})]))
    assert out[0] == ln["line"] and out[1] == f"  … (link 1): {ln['more']}"
    assert not any(x.endswith("…") for x in out)


def test_the_pin_fit_height_is_worked_out_from_the_hole_as_designed():
    """L-6: the same loop gives the same height at a preset whose lines widen as they stack (as designed)."""
    from ajslice.optimize.pins import pins_too_small
    from types import SimpleNamespace
    small = {"hole_mm": 0.0719, "need_mm": 0.090, "clear_mm": 0.015, "layers": 80}
    info = [{"i": 0, "kind_": "loose", "small": small}]
    st = SimpleNamespace(meta={"extents_mm": [1.0, 0.5, 0.16]}, sections=[None] * 80, layer_height_mm=0.002)
    hs = set()
    for pre in ("300", "300-LFP", "300-NMC"):
        rec = pins_too_small(info, st, _prof(pre))
        assert rec is not None
        hs.add(rec["fit_height_um"])
    assert hs == {210.0}                                               # ceil(160 × 90 / 71.9, 10 µm)


# --------------------------------------------------------------------------------------------------------------------- #
# 5. process rule, answers 4 and 6
# --------------------------------------------------------------------------------------------------------------------- #
def test_no_line_says_a_case_is_open_with_mike_for_the_hanging_loop():
    import inspect
    from ajslice.optimize import pins
    src = inspect.getsource(pins._slots_of_round)
    assert "a wall under it or a loose link is still to be chosen" not in src
    assert "nothing to rest on in the channel" in src


def test_mikes_confirmed_values_are_his_in_the_registry():
    from ajslice.assumptions import find
    for name in ("FLAT_TOL_SHARE", "POSE_GAIN_MIN", "POSE_CONFIRM_MAX", "SIDE_MAX_FRAMES"):
        a = find(name)
        assert a is not None and "process rule: these assumptions seem fine" in a.source, name
        assert "[ASSUMED]" not in a.source, name


# --------------------------------------------------------------------------------------------------------------------- #
# 6. (D) a static pattern of like separate bodies is not spread (process rule) [VERIFY: maintainer]
# --------------------------------------------------------------------------------------------------------------------- #
def test_the_pattern_rule_reads_the_model_alone():
    """Only the 3 × 3 pad grid is a pattern; the unlike row (its contrast case), QA's hooked pair, the slot block and
    the wave-1 Separate parts models are not (ours: no existing fixture's reading changes)."""
    import trimesh
    from ajslice.optimize.candidates import static_pattern
    from ajslice.optimize.stack import stack_from_mesh
    p = _prof("300")
    got = {}
    for f in [J5 / "SYNTH_j5_pad_grid.stl", J5 / "SYNTH_j5_unlike_row.stl", J5 / "SYNTH_j5_hooked.stl",
              FIX / "optimizer/synthetic/SYNTH_parts_apart.stl", FIX / "optimizer/synthetic/SYNTH_link_pair.stl",
              FIX / "optimizer/synthetic/SYNTH_arch_tongue.stl", FIX / "synthetic_v170/SYNTH_v170_neighbours40.stl"]:
        st = stack_from_mesh(trimesh.load(str(f)), p, target_height_mm=0.1, name=f.stem)
        got[f.stem] = static_pattern(st)
    assert got.pop("SYNTH_j5_pad_grid") == {"n": 9, "nx": 3, "ny": 3, "gap_um": 40.0}
    assert all(v is None for v in got.values()), got


@pytest.mark.parametrize("preset,crit", [("300", None), ("300-LFP", None), ("300", 47.0)])
def test_a_grid_of_like_pads_is_not_spread_as_loose_parts(preset, crit):
    import trimesh
    from ajslice.optimize.candidates import SEPARATE_CHAIN, optimize
    p = _prof(preset, crit)
    res = optimize(trimesh.load(str(J5 / "SYNTH_j5_pad_grid.stl")), p, intent="preserve", target_height_mm=0.1)
    assert not res.separate and all(c.name != SEPARATE_CHAIN for c in res)
    assert any("pattern of 9 like separate bodies" in n and "not spread" in n for n in res.notes), res.notes


def test_unlike_bodies_at_the_same_spacing_stay_separate_parts_laid_apart():
    import trimesh
    from ajslice.optimize.candidates import SEPARATE_CHAIN, optimize
    res = optimize(trimesh.load(str(J5 / "SYNTH_j5_unlike_row.stl")), _prof("300"), intent="preserve",
                   target_height_mm=0.1)
    assert [c.name for c in res] == [SEPARATE_CHAIN]
    links = next(r for r in res[0].ops if r.op == "articulate_chevron").params["links"]
    assert links and all(e["state"] == "separate" and float(e["cut_mm3"]) == 0.0 for e in links)
