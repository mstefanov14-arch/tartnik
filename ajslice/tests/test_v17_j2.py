"""v1.7 WP-J2 (Mike 2026-11-12 19:30: each part printed apart in its own pose) on SYNTHETIC parts: a part with no pin
that prints apart prints in the way up that adds the least support (`joints.part_pose`), as long as that support never
takes a linked part's place as modelled; pinned parts keep their pose (and their pin's top follows the part it goes
through, Mike 2026-11-14 14:18); a turned part says so in its links, its line and the op summary (B-13); the model as
a whole is never turned.  Also the three items inherited from WP-J1 / J1b: the tight pin's sentence, the console's
link lines, the Separate parts card's part rows.  Every number asserted is a count, a share or a geometric bound."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from ajslice.model import ProcessProfile

FIX = Path(__file__).resolve().parents[2] / "fixtures"
CHAIN3 = FIX / "synthetic_v160" / "SYNTH_v160_chain3.stl"         # three interlocked rings, two tilted (SYNTHETIC)
KR_BASE = FIX / "synthetic_v170" / "SYNTH_v170_kr_base.stl"       # a keyring pair (SYNTHETIC)
CHAIN_UM = 160.0                                                   # small enough to run in a test, large enough to turn


@pytest.fixture(scope="module")
def p300():
    return ProcessProfile.from_nozzle(300, droplet_um=30, layer_height_um=2, critical_angle_deg=40)


def _stack(path: Path, prof, height_um: float):
    import trimesh
    from ajslice.optimize.stack import stack_from_mesh
    return stack_from_mesh(trimesh.load(str(path)), prof, target_height_mm=height_um / 1000.0, name=path.stem)


def _raw(st):
    from ajslice.optimize.joints import _body_sections
    from ajslice.optimize.skeleton import section_bodies
    return _body_sections(st, section_bodies(st.sections))


@pytest.fixture(scope="module")
def chain(p300):
    return _stack(CHAIN3, p300, CHAIN_UM)


@pytest.fixture(scope="module")
def chain_poses(chain, p300):
    from ajslice.optimize.joints import part_pose
    from ajslice.slicer.support import NOISE_AREA_DROPLETS2
    raw = _raw(chain)
    noise = NOISE_AREA_DROPLETS2 * float(p300.droplet_mm) ** 2
    g = 0.0875
    return raw, [part_pose(b, raw, [o for o in range(len(raw)) if o != b], chain, p300, g, noise)
                 for b in range(len(raw))]


@pytest.fixture(scope="module")
def chain_pins(chain, p300):
    from ajslice.optimize.joints import articulate_chevron
    return articulate_chevron(chain, p300, joints="pins")


@pytest.fixture(scope="module")
def chain_loose(chain, p300):
    from ajslice.optimize.joints import articulate_chevron
    return articulate_chevron(chain, p300, loose_only=True)


# --------------------------------------------------------------------------------------------------------------------- #
# the pose of one part
# --------------------------------------------------------------------------------------------------------------------- #
def test_a_tilted_ring_prints_in_a_way_up_that_needs_less_support(chain_poses, chain):
    from ajslice.optimize.joints import POSE_GAIN_MIN, _vol
    raw, recs = chain_poses
    assert len(raw) == 3
    turned = [b for b, r in enumerate(recs) if r["pose"] is not None]
    assert turned, [r["tried"] for r in recs]
    h = float(chain.layer_height_mm)
    for b in turned:
        r = recs[b]
        assert r["added_mm3"] < r["kept_mm3"] * (1.0 - POSE_GAIN_MIN)
        assert len(r["secs"]) == len(raw[b]) == chain.n_layers          # never taller than the model
        assert 0 < r["layers"] <= chain.n_layers
        v0, v1 = _vol(raw[b]) * h, _vol(r["secs_raw"]) * h
        assert v1 == pytest.approx(v0, rel=0.03)                        # the same part, turned (meshing noise only)
        assert not r["secs_raw"][0].is_empty                             # set down on the plate
        assert any("µm³ of support" in t for t in r["tried"])


def test_a_part_kept_as_modelled_says_why_nothing_better_was_found(chain_poses):
    raw, recs = chain_poses
    for r in recs:
        if r["pose"] is None:
            assert r["added_mm3"] == r["kept_mm3"] and r["secs"] is None


def test_a_pose_whose_support_takes_the_linked_parts_place_is_refused(p300, monkeypatch):
    """The keyring's vertical loop laid flat: its support would stand where the other loop passes as modelled.
    2026-11-15 (WP-J2c, Mike 14:55 on a ring that can lie flat: "it should be flat"): the ways up in which a part lies
    flat are now tried first, and both keyring parts lie flat as modelled, so the poses this test refused are no longer
    tried; with no way up counted as flat (`lies_flat` patched) the part_pose of WP-J2 runs, and the refusal is
    asserted as before."""
    import ajslice.optimize.joints as J
    from ajslice.optimize.joints import part_pose
    from ajslice.slicer.support import NOISE_AREA_DROPLETS2
    monkeypatch.setattr(J, "lies_flat", lambda *a, **k: False)
    st = _stack(KR_BASE, p300, 300.0)
    raw = _raw(st)
    assert len(raw) == 2
    noise = NOISE_AREA_DROPLETS2 * float(p300.droplet_mm) ** 2
    recs = [part_pose(b, raw, [1 - b], st, p300, 0.0875, noise) for b in range(2)]
    assert any("would take the place of part" in t for r in recs for t in r["tried"])
    assert all(r["pose"] is None for r in recs)                         # (no other way up saves enough)


# --------------------------------------------------------------------------------------------------------------------- #
# the designs: stated, never silent; the model as a whole never turned
# --------------------------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("which", ["chain_pins", "chain_loose"])
def test_a_turned_part_is_stated_in_its_links_its_line_and_the_summary(which, request, chain):
    from ajslice.optimize.joints import link_lines
    out, rep = request.getfixturevalue(which)
    poses = rep.params.get("poses") or []
    assert poses, rep.summary
    turned = {p["part"] for p in poses}
    for p in poses:
        assert p["text"].startswith("turned ") and p["added_mm3"] < p["added_as_modelled_mm3"]
        assert 0 < p["height_um"] <= chain.n_layers * chain.layer_height_mm * 1000.0 + 1e-6
    for e in rep.params["links"]:
        mine = turned & {int(x) + 1 for x in e["body_index"]}
        for b in mine:
            assert f"part {b} prints turned" in e["text"] and "turn it back as modelled" in e["text"]
        assert {t["part"] for t in e.get("turned") or []} == mine
    lines = link_lines(rep)
    assert any("turned" in ln["line"] for ln in lines)
    assert "print turned" in rep.summary or "prints turned" in rep.summary
    assert "the model as a whole is not turned" in rep.summary
    bodies = rep.params["assembly"]["bodies"]
    assert {i + 1 for i, b in enumerate(bodies) if b.get("pose")} == turned
    assert any("printed turned (ours)" in d for d in rep.details)


@pytest.mark.parametrize("which", ["chain_pins", "chain_loose"])
def test_turned_parts_print_apart_and_the_design_fails_no_layer(which, request, p300):
    from ajslice.optimize.skeleton import count_fail_layers, section_bodies
    out, rep = request.getfixturevalue(which)
    assert rep.params["steps_over_limit"] == 0
    assert not count_fail_layers(out.sections, p300, reach_check=True, slicer_noise=True)
    assert len(section_bodies(out.sections)) == 3                       # parts made = parts found (B-7)
    assert rep.params["min_gap_um"] is None or rep.params["min_gap_um"] >= rep.params["gap_um"] * (1 - 1e-6)
    moved = {m["ids"][0] + 1 for m in rep.params["assembly"]["moved"]}
    assert {p["part"] for p in rep.params["poses"]} <= moved             # a turned part is laid apart


def test_the_pin_chain_with_turned_parts_needs_less_material_than_without(chain, p300, chain_pins, monkeypatch):
    """The same design with every part kept as modelled (the 1.6 pose) — the turned design adds less."""
    import ajslice.optimize.joints as J
    from ajslice.optimize.joints import articulate_chevron
    from ajslice.optimize.stack import volume_mm3

    def keep(b, raw, *a, **k):
        r = real(b, raw, *a, **k)
        r["pose"] = None
        return r
    real = J.part_pose
    monkeypatch.setattr(J, "part_pose", keep)
    out0, rep0 = articulate_chevron(chain, p300, joints="pins")
    out1, rep1 = chain_pins
    assert not rep0.params.get("poses")
    assert volume_mm3(out1) < volume_mm3(out0)


def test_pinned_parts_keep_their_pose_and_the_pin_ends_over_the_part_it_goes_through(p300):
    """Mike 2026-11-14 14:18: "the pins height should be just about as tall as the tallest layer of the body its going
    through" (+ one line, Mike 14:30).  A pinned part is never turned, so the part a pin goes through lies as modelled:
    the pin's top is that part's top round its hole, as assembled on the pad, plus at most one line (and a layer)."""
    from ajslice.optimize.pins import PIN_OVER_L
    from ajslice.tests.test_v14_loop_pins import _pair, _run
    st, new, rep = _run(p300, _pair(), "SYNTH_j2_pair")
    assert rep.params.get("poses") == []
    e = next(x for x in rep.params["links"] if x.get("state") == "assemble")
    C = int(e["body_index"][0])
    h_um = float(st.layer_height_mm) * 1000.0
    raw = _raw(st)
    L_um = float(p300.line_width_mm) * 1000.0
    import shapely
    near = shapely.Point(*e["xy_mm"]).buffer((0.5 * e["hole_um"] + L_um) / 1000.0)
    top_c = max(k for k, s in enumerate(raw[C]) if s is not None and not s.is_empty and s.intersects(near))
    lift = int(rep.params["assembly"]["bodies"][C]["dz_layers"])
    part_top_um = (lift + top_c) * h_um                                 # the part's top round its hole, as assembled
    assert part_top_um <= e["top_um"] <= part_top_um + PIN_OVER_L * L_um + h_um + 1e-6
    assert e["through_top_um"] == pytest.approx(part_top_um, abs=h_um + 1e-6)     # the record says it beside the pin
    assert not e.get("turned")


# --------------------------------------------------------------------------------------------------------------------- #
# inherited from work-package / J1b
# --------------------------------------------------------------------------------------------------------------------- #
def test_a_tight_pin_says_what_was_added_and_what_the_estimate_still_is(p300):
    """J1b left "(N µm more so that it prints 15)" beside an estimate under 15: now the sentence says what was added
    and that the estimate is still short; a pin that fits after the narrowing keeps the old words."""
    import ajslice.optimize.pins as P
    from ajslice.tests.test_v14_loop_pins import _pair, _run
    from ajslice.tests.test_v17_j1b import SHORT_UM, _short_measure
    mp = pytest.MonkeyPatch()
    calls: list = []
    mp.setattr(P, "fit_as_printed", _short_measure(P, calls, SHORT_UM / 1000.0))
    try:
        st, new, rep = _run(p300, _pair(), "SYNTH_j2_short")
    finally:
        mp.undo()
    e = next(x for x in rep.params["links"] if x.get("state") == "assemble")
    assert e["fit_tight"] is True
    assert "so that it prints" not in e["text"]
    assert f"the estimate as printed is still {SHORT_UM:.0f} µm" in e["text"]
    assert "µm added for a 15 µm fit as printed" in e["text"]


def _cand_with_links(links: list, separate: bool = False, summary: str = "", nb: int = 2, title: str = ""):
    rep = SimpleNamespace(op="articulate_chevron", params={"links": links, "separate_parts": separate,
                                                            "jointed_label": title},
                          summary=summary, elements_before={"bodies": nb}, elements_after={"title": title},
                          details=[])
    return SimpleNamespace(ops=[rep], stack=SimpleNamespace(meta={}), name=title)


def test_the_console_prints_a_jointed_designs_links_and_their_warnings():
    from ajslice.cli import _design_link_lines
    fw = {"tight": True, "preset": "300-LFP", "clear_um": -11.0, "fit_um": 15.0, "text": "as printed with preset "
          "300-LFP its pin would overlap the hole by 11 µm (est.) a side, under the 15 µm fit: it may print tight"}
    links = [{"link": 1, "state": "assemble", "shape": "pin_hole", "moved_part": "2", "onto_part": "1",
              "fit_warning": fw, "text": "link 1: pin in its loop"},
             {"link": 2, "state": "loose", "apart": True, "pins": True, "text": "link 2: loose"}]
    out = _design_link_lines(_cand_with_links(links))
    assert out[0].startswith("Link 1: pin — may print tight with 300-LFP")
    assert out[1] == f"  warning (link 1): {fw['text']}"
    # Tartnik 1.7a row G (2026-11-23, blind QA of wave 4, point 7): the record's own words follow each link whose
    # short line does not already say them, so link 2's line is the fourth, not the third.
    assert out[2] == "  record (link 1): link 1: pin in its loop"
    assert out[3].startswith("Link 2: loose")
    assert _design_link_lines(SimpleNamespace(ops=[], stack=None)) == []


def test_the_separate_parts_card_lists_parts_and_its_text_names_the_design():
    from ajslice.gui.design import separate_part_rows
    from ajslice.optimize.candidates import separate_summary
    links = [{"link": 1, "state": "separate", "body_index": [0, 1], "gap_um": 87.5,
              "text": "link 1: separate parts, as in the original; 88 µm apart"}]
    c = _cand_with_links(links, separate=True, summary="Jointed · 2 separate parts: the parts stay apart.",
                         title="Jointed · 2 separate parts")
    rows = separate_part_rows(c)
    assert [r["line"] for r in rows] == ["Part 1: prints 88 µm from part 2", "Part 2: prints 88 µm from part 1"]
    assert all("separate parts, as in the original" in r["why"] for r in rows)
    assert separate_summary(c.ops[0]) == "Separate parts · 2 parts: the parts stay apart."
    assert separate_part_rows(_cand_with_links(links, separate=False)) == []


def test_the_new_values_are_in_the_assumptions_registry():
    from ajslice.assumptions import find
    # changed 2026-11-16 (work-package): process rule, answer 6, "these assumptions seem fine" — his values now, no longer
    # [ASSUMED] (the values are unchanged: 10 % and 3)
    for name, v in (("POSE_GAIN_MIN", 10.0), ("POSE_CONFIRM_MAX", 3)):
        a = find(name)
        assert a is not None and "process rule: these assumptions seem fine" in a.source and a.value() == v
    over = find("PIN_OVER_L")
    assert over is not None and "process rule" in over.source and "[ASSUMED]" not in over.source


def test_a_turned_part_in_a_design_with_a_pin_is_detected_for_the_report():
    """Round 2 (orchestrator, 2026-11-14): `assembled_stack` moves a part back by its offset only, so a turned part in a
    design that also has a pin would be scored where it prints — the case is detected and said (a run note)."""
    from ajslice.optimize.candidates import turned_in_assembly
    pin = {"link": 1, "state": "assemble", "body_index": [1, 0]}
    loose = {"link": 2, "state": "loose", "body_index": [1, 2]}
    pose = {"part": 3, "text": "turned upside down (180° about X)"}

    def reps(links, poses):
        return [SimpleNamespace(op="articulate_chevron", params={"links": links, "poses": poses})]
    assert turned_in_assembly(reps([pin, loose], [pose])) == [3]
    assert turned_in_assembly(reps([loose], [pose])) == []              # loose parts only: scored as printed anyway
    assert turned_in_assembly(reps([pin, loose], [])) == []
    assert turned_in_assembly([]) == []
