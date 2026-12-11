"""1.7a wave 2, package A4 (FOLLOWUPS_v1.7a rows I, J, K, S, V, W and the manta's standing slotted loop; Mike's go
2026-11-23): joints of articulated models, traced first.  Every model here is SYNTHETIC: built here from boxes, or a
fixture of `fixtures/synthetic_v170`.  Numbers in docstrings are (ours)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import shapely

from ajslice.model import ProcessProfile

PRESETS = ("300", "300-LFP", "300-NMC")


def _profile(preset: str):
    if preset == "300":
        return ProcessProfile.from_nozzle(300, droplet_um=30, layer_height_um=2, critical_angle_deg=40,
                                          user_supplied=("critical_angle_deg", "layer_height_um", "droplet_um"))
    return ProcessProfile.from_nozzle(preset)


# --------------------------------------------------------------------------------------------------------------------- #
# the standing slotted loop's channel — measured as row B's gap: per piece of the cut, never two pieces paired
# --------------------------------------------------------------------------------------------------------------------- #
def _notched_v(n: int = 12):
    """A standing part V (a bar 0–1.0 mm, and a lobe 1.02–1.3 mm 20 µm beside it, one piece through the layers under
    them) and a part H that comes down onto it at layer 7: a 70 µm wire at x 0.45–0.52 and a second piece over the
    lobe's far end (it notches the lobe).  The channel is cut 110 µm wide; the lobe is 20 µm from the bar."""
    from ajslice.optimize.pins import EMPTY
    V = [shapely.box(0, 0, 1.3, 0.06) if k < 4 else
         shapely.union(shapely.box(0, 0, 1.0, 0.06), shapely.box(1.02, 0, 1.3, 0.06)) for k in range(n)]
    H = [EMPTY] * n
    H[7] = shapely.union(shapely.box(0.45, -0.1, 0.52, 0.16), shapely.box(1.28, -0.1, 1.4, 0.16))
    return V, H


def test_the_standing_channel_is_not_read_between_two_pieces_of_the_cut():
    """Before: every pair of V's pieces beside any piece of the cut was measured — the bar beside the channel and the
    notched lobe 20 µm away read as a 20 µm channel (the manta at 390 µm, 300-LFP: 22 µm read through a channel cut at
    least 67.6 + 2 · 8 µm wide).  Now the channel is the two faces one piece of the cut leaves (row B's measure)."""
    from ajslice.optimize.pins import slot_channel
    h, clear, L = 0.01, 0.015, 0.055
    V, H = _notched_v()
    ch = slot_channel(V, [H], clear, L, h)
    floor = ch["per"][0]["wire_mm"] + 2 * ch["per"][0]["grow_mm"] + 2 * clear
    assert ch["opening_mm"] is not None and ch["opening_mm"] >= floor - 1e-6
    assert ch["opening_mm"] == pytest.approx(0.1094, abs=0.002)     # (the channel cut: 0.43–0.54 mm, less the grid)


def test_the_channel_as_printed_pairs_faces_of_one_piece_of_the_room():
    """The as-printed channel uses the same measure, the deposit's faces within half a line of each piece of the
    channel's room: a wall printed as two deposit pieces 0.7 µm apart is one side, not a 0.7 µm channel."""
    from ajslice.optimize.pins import _gap_width_mm
    L = 0.055
    room = shapely.box(0.43, -0.05, 0.54, 0.11)
    dep = shapely.union_all([shapely.box(0.0, 0, 0.42, 0.06), shapely.box(0.4207, 0, 0.44, 0.06),
                             shapely.box(0.535, 0, 1.0, 0.06)])
    w = _gap_width_mm([dep], [room], L, eps=0.5 * L)
    assert w == pytest.approx(0.095, abs=1e-6)
    assert _gap_width_mm([dep], [room], L) == pytest.approx(0.095, abs=1e-6)     # (the default reach, the design's)


# --------------------------------------------------------------------------------------------------------------------- #
# row W — a design with no joint sits in the same place under both ranking modes
# --------------------------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("intent", ("preserve", "solid"))
def test_no_joint_ranks_below_a_joint_with_more_fail_layers_in_both_modes(intent):
    """Mike 2026-11-20 23:53: a design whose links are all loose ranks below any design that keeps a joint.  Under
    "solid" `no_joint` came after the FAIL count (`_rank_key`), so a Loose parts design with 0 FAIL layers ranked above
    a Jointed one with 1; now it sits where it sits under "preserve", before the FAIL terms.  The Solid body keeps its
    place in each mode (first under "solid" at equal FAIL, last under "preserve")."""
    from ajslice.optimize import candidates as C
    from ajslice.optimize.contracts import Metrics, OpReport
    from ajslice.tests.test_v17a_pins_rank import _cand, _loose

    def met(iou, fail, bodies=(6, 6)):
        return Metrics(volume_iou=iou, silhouette_iou={"top": iou, "front": iou, "side": iou}, mean_dist_um=1.0,
                       max_dist_um=1.0, volume_ratio=1.0, added_mm3=0.0, removed_mm3=0.0, fail_layers=fail,
                       warn_layers=0, print_time_s=60.0, elements={"bodies": list(bodies)})
    loose = _cand("Loose parts · 6, no joint", [_loose(i, (i - 1, i)) for i in range(1, 6)], loose_only=True)
    joint = _cand("Jointed · 1 slotted loop, 4 loose",
                  [dict(_loose(1), state="assemble", shape="slot")] + [_loose(i, (i - 1, i)) for i in range(2, 6)])
    solid = C.Candidate(name="Solid body", intent=intent, ops=[OpReport(op="lowpoly_rigid")], stack=None)
    loose.metrics, joint.metrics, solid.metrics = met(0.99, 0), met(0.55, 1), met(0.9, 0, (6, 1))
    loose.intent = joint.intent = intent
    for c in (loose, joint, solid):
        c.stack = SimpleNamespace(meta={})
    assert C.no_joint(loose) and not C.no_joint(joint) and not C.no_joint(solid)
    order = [c.name for c in sorted([loose, solid, joint], key=C._rank_key)]
    assert order.index("Jointed · 1 slotted loop, 4 loose") < order.index("Loose parts · 6, no joint")
    if intent == "preserve":
        assert order == ["Jointed · 1 slotted loop, 4 loose", "Loose parts · 6, no joint", "Solid body"]
    else:
        assert order == ["Solid body", "Jointed · 1 slotted loop, 4 loose", "Loose parts · 6, no joint"]


# --------------------------------------------------------------------------------------------------------------------- #
# row J — a pin lost to another part says which piece comes within the print gap, and how close (measured)
# --------------------------------------------------------------------------------------------------------------------- #
def _fixture(name: str):
    from pathlib import Path
    return Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_v170" / name


def test_a_pin_within_the_gap_of_another_wire_says_so_with_the_distance():
    """`two_wires_one_loop` × 0.75 at preset 300 (225 µm): both wires pass through part 3's one hole; the pin of either
    link stands in that hole beside the other wire — 40 µm and 25 µm from it (ours), within the 88 µm print gap.  The
    links read "its strut would run into another part"; the strut is not what comes close (its one route, straight
    from its part's base to the pin, is not the cause), the pin is."""
    import re
    import trimesh
    from ajslice.optimize.joints import joint_gap_mm
    from ajslice.optimize.pins import articulate_pins
    from ajslice.optimize.stack import stack_from_mesh
    prof = _profile("300")
    st = stack_from_mesh(trimesh.load(str(_fixture("SYNTH_v170_two_wires_one_loop.stl"))), prof,
                         target_height_mm=0.225, name="two_wires_one_loop")
    _out, rep = articulate_pins(st, prof, join_hooked=False)
    texts = [str(e.get("text") or "") for e in rep.params["links"]]
    assert not any("its strut would run into another part" in t for t in texts)
    # 2026-11-24, design rule (maintainer 01:09, "yes": a pin is checked where the parts print, FOLLOWUPS_v1.7a row J): the other
    # wire's link is loose (the hole holds the first pin), so that wire prints laid apart and is no obstacle where it
    # only sits once assembled; assembled the pin keeps the 15 µm fit from it (40 / 25 µm, ours).  Was: both links
    # loose, "its pin would stand 40 / 25 µm from part k (closer than the 88 µm print gap)".  The message of a clash
    # that remains (and its measure) is tested in test_v17a_w3_pins.py
    said = [re.search(r"its pin would stand (\d+) µm from part (\d) \(closer than the (\d+) µm print gap\)", t)
            for t in texts]
    assert not any(said), texts
    assert rep.params["links_pins"] == 1 and rep.params["links_loose"] == 1, texts
    assert sum("already holds the pin of link" in t for t in texts) == 1


# --------------------------------------------------------------------------------------------------------------------- #
# row V — the flat ring's gap floor: one passing part per cut, its widest wire
# --------------------------------------------------------------------------------------------------------------------- #
def test_the_flat_rings_cut_has_one_passing_part_and_its_widest_wire():
    """`_flat_rings` cuts each gap with ONE passing part (`slot_channel(X, [Y], …)`), so ``per`` has one entry and
    ``per[0]`` is not "the first of several wires": the floor reads that part's widest section, every piece of it
    (`_wire_mm`).  A part whose contour in the cut is two wires, 60 and 90 µm, gives 90 µm."""
    from ajslice.optimize.pins import EMPTY, slot_channel
    h, clear, L = 0.01, 0.015, 0.055
    n = 12
    V = [shapely.box(0, 0, 1.0, 0.06)] * n
    H = [EMPTY] * n
    H[6] = shapely.union(shapely.box(0.2, -0.1, 0.26, 0.16), shapely.box(0.6, -0.1, 0.69, 0.16))
    ch = slot_channel(V, [H], clear, L, h)
    assert len(ch["per"]) == 1 and ch["per"][0]["wire_mm"] == pytest.approx(0.09, abs=1e-6)


def test_every_flat_ring_cut_is_made_with_one_passing_part(monkeypatch):
    """The SYNTHETIC loops-only keyring pair at 300 µm, flat slotted ring only: every cut `_flat_rings` makes has
    exactly one passing part."""
    import trimesh
    from ajslice.optimize import pins as PN
    from ajslice.optimize.stack import stack_from_mesh
    seen = []
    real = PN.slot_channel

    def spy(V, Hs, *a, **k):
        seen.append(len(Hs))
        return real(V, Hs, *a, **k)
    monkeypatch.setattr(PN, "slot_channel", spy)
    prof = _profile("300")
    st = stack_from_mesh(trimesh.load(str(_fixture("SYNTH_v170_no_bodies.stl"))), prof, target_height_mm=0.3,
                         name="no_bodies")
    _out, rep = PN.articulate_pins(st, prof, join_hooked=False, slot_forms=("flat",))
    assert seen and set(seen) == {1}
    (s,) = rep.params["slotted"]
    assert s["form"] == "flat" and s["gap_um"] >= s["contour_um"] + 2 * s["grown_um"] + 2 * 15.0 - 2.0
