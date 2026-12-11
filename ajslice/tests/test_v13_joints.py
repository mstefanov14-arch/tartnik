"""
v1.3 (item 1, H2) — joints that move, short link text: the Jointed design never fuses a link.

Mike 2026-11-06 01:43 (the articulated manta at 250 µm, preset 300, Preserve: "Jointed (0 of 5 links move: 5 fused)"):
"the jointed design option still prints as solid when the links don't work … What happened to spacing the bodies into
distinct parts to make an eligible articulation?" and "way too much text again explaining joints and layers"; 02:15:
"Try print in place, but … due to the implicit overhang it would require elsewhere on the bodies, you can print apart".

Function tests on SYNTHETIC geometry only (fixtures/optimizer/synthetic, or built here): the pin hinge in place, the
pin printed apart, loose parts, the never-fused invariant, the short lines and the title, the link map, the joint
coupon's pin-hinge row and its fit (`joint_fit_um`).
"""
from __future__ import annotations

import re

import csv
import io
import itertools
import json
import math
from pathlib import Path

import pytest
import shapely
import trimesh

from ajslice.model import ProcessProfile

ROOT = Path(__file__).resolve().parents[2]
SYN = ROOT / "fixtures" / "optimizer" / "synthetic"


@pytest.fixture(scope="module")
def p300():
    return ProcessProfile.from_nozzle(300)                            # critical 40°


@pytest.fixture(scope="module")
def lfp():
    return ProcessProfile.from_nozzle("300-LFP")                      # 55° [ASSUMED]


def _fails(result) -> int:
    return int(result.layer_status_counts().get("fail", 0))


def _blocks(gap_mm: float, half_w: float, n: int):
    """SYNTHETIC: two blocks side by side, `gap_mm` apart, `n` layers (every wall vertical)."""
    from ajslice.optimize.stack import as_section
    a = as_section(shapely.box(-half_w, -0.6 * half_w, -gap_mm / 2.0, 0.6 * half_w))
    b = as_section(shapely.box(gap_mm / 2.0, -0.6 * half_w, half_w, 0.6 * half_w))
    return [a] * n, [b] * n


def _stack_of(*bodies, h: float = 0.002, name: str = "syn"):
    from ajslice.optimize.contracts import SectionStack
    from ajslice.optimize.stack import EMPTY, as_section
    n = len(bodies[0])
    secs = []
    for k in range(n):
        gs = [b[k] for b in bodies if b[k] is not None and not b[k].is_empty]
        secs.append(as_section(shapely.union_all(gs)) if gs else EMPTY)
    return SectionStack(sections=secs, z_mm=[(k + 0.5) * h for k in range(n)], layer_height_mm=h, name=name)


def _hinge_stack(prof, height_mm):
    from ajslice.optimize.stack import stack_from_mesh
    return stack_from_mesh(trimesh.load(str(SYN / "SYNTH_pin_hinge.stl")), prof, target_height_mm=height_mm,
                           name="hinge")


@pytest.fixture(scope="module")
def g5_runs(p300, lfp):
    """G5 on synthetic links (cached for the module): the pin hinge fixture at 200 µm (both presets) and 100 µm (LFP),
    the lip over a bar (LFP, 200 µm), the parts apart and the arch over a tongue (preset 300)."""
    from ajslice.optimize.joints import articulate_chevron
    from ajslice.optimize.stack import stack_from_mesh
    from .test_v11_joints2d import lip_over_bar
    out = {}
    for key, st, prof in (("hinge_lfp_200", _hinge_stack(lfp, 0.2), lfp),
                          ("hinge_300_200", _hinge_stack(p300, 0.2), p300),
                          ("hinge_lfp_100", _hinge_stack(lfp, 0.1), lfp),
                          ("lip_lfp", lip_over_bar(n=100), lfp),
                          ("apart_300", stack_from_mesh(trimesh.load(str(SYN / "SYNTH_parts_apart.stl")), p300,
                                                        name="apart"), p300),
                          ("arch_300", stack_from_mesh(trimesh.load(str(SYN / "SYNTH_arch_tongue.stl")), p300,
                                                       name="arch"), p300)):
        new, rep = articulate_chevron(st, prof)
        out[key] = (st, new, rep, prof)
    return out


# --------------------------------------------------------------------------- #
# the pin hinge, printed in place
# --------------------------------------------------------------------------- #
def test_pin_hinge_sizes_hold_the_knob():
    """The knob is wider than the socket's slot (else it slides out through it), ≥ 3 L; the slot is the neck + 2 g;
    the socket's wall ≥ 1 L; g open between the knob and the socket."""
    from ajslice.optimize.joints import pin_sizes
    for g, L in ((0.0875, 0.055), (0.161, 0.0563), (0.04, 0.055), (0.1, 0.03)):
        s = pin_sizes(g, L)
        assert 2 * s["r_k"] >= 3 * L - 1e-12 and 2 * s["r_k"] > s["slot"]
        assert s["w_n"] >= 1.5 * L - 1e-12 and s["slot"] == pytest.approx(s["w_n"] + 2 * g)
        assert s["r_in"] - s["r_k"] == pytest.approx(g) and s["r_out"] - s["r_in"] >= L - 1e-12
        assert s["room"] == pytest.approx(2 * s["r_out"])


@pytest.mark.parametrize("which", ["p300", "lfp"])
def test_pin_hinge_holds_in_plane_lifts_off_upward_vertical_walls_and_prints(which, request):
    """Two blocks 50 µm apart (closer than the joint gap): separated in place (one gives way, a vertical cut), then a
    pin hinge: held in the plane (no in-plane way out), it lifts off upward; ≥ g open on every layer; every wall
    vertical (each hinge layer is the one below); 0 FAIL at 300 and 300-LFP."""
    from ajslice.optimize.hold import hold_check, in_plane_held
    from ajslice.optimize.joints import pin_gap_mm, pin_hinge, separate_in_place
    from ajslice.optimize.skeleton import count_fail_layers, numbers
    from ajslice.pipeline import slice_sections
    from ajslice.slicer.support import NOISE_AREA_DROPLETS2
    prof = request.getfixturevalue(which)
    n = 100
    nb = numbers(prof, n)
    g, _ = pin_gap_mm(prof, n_layers=n)
    noise = NOISE_AREA_DROPLETS2 * float(prof.droplet_mm) ** 2
    A, B = _blocks(0.05, 2.0, n)
    sep = separate_in_place(B, A, B, A, g, nb["h"], nb["delta"], noise)
    assert sep["ok"] and sep["rest"] is None, sep["why"]
    A1 = sep["Y"]
    assert all(a.distance(b) >= g * (1 - 1e-3) for a, b in zip(A1, B))
    r = pin_hinge(A1, B, g, nb["L"], nb["h"], near_pt=(0.0, 0.0), noise_mm2=noise)
    assert r["ok"], r["why"]
    K, S = r["K"], r["S"]
    rec = hold_check([K, S], nb["h"], pairs=[(0, 1)]).pairs[(0, 1)]
    assert in_plane_held(rec) and "up" in rec["free"], rec
    assert not any(f.startswith("in-plane") for f in rec["free"])
    for k in range(n):
        assert K[k].distance(S[k]) >= g * (1 - 1e-3), k
    for k in range(1, r["k_h"]):
        for X in (K, S):
            assert X[k].symmetric_difference(X[k - 1]).area < 1e-9, k            # vertical walls
    assert count_fail_layers(K, prof, reach_check=True) == [] and count_fail_layers(S, prof, reach_check=True) == []
    assert _fails(slice_sections(_stack_of(K, S), prof)) == 0
    from ajslice.optimize.skeleton import section_bodies
    assert len(section_bodies(_stack_of(K, S).sections)) == 2                    # two parts, never one


@pytest.mark.parametrize("which", ["p300", "lfp"])
def test_g5_builds_a_pin_hinge_in_place_where_nothing_before_it_fits(which, request, monkeypatch):
    """G5's tier-5 path end to end (step 5, the stand pass, the as-printed check, the record, the title, the hold
    gate): two blocks 50 µm apart that the original is made to hold (the hold check stubbed) and where tiers 1–4 are
    made not to fit.  The link is a pin hinge printed in place: "pinned", two parts ≥ the gap apart, 0 FAIL."""
    from ajslice.optimize import joints as J
    from ajslice.optimize.hold import hold_gate, stack_bodies
    from ajslice.pipeline import slice_sections
    prof = request.getfixturevalue(which)
    monkeypatch.setattr(J, "_orig_hold", lambda hold0, ma, mb: {"level": "locked", "free": [], "lifts": None})
    monkeypatch.setattr(J, "_decide", lambda *a, **k: (None, []))
    monkeypatch.setattr(J, "_hook", lambda *a, **k: {"ok": False, "why": "no hook (test)", "need_layers": 10 ** 6})
    real_asm = J._assemble
    monkeypatch.setattr(J, "_assemble", lambda *a, **k: (real_asm(*a, **k) if a[7] == "pin" else
                                                         {"ok": False, "why": "no room (test)"}))
    A, B = _blocks(0.05, 1.4 if which == "p300" else 2.0, 100)
    st = _stack_of(A, B)
    new, rep = J.articulate_chevron(st, prof)
    e = rep.params["links"][0]
    assert e["state"] == "pinned" and e["tier"] == 5 and e["moves"], (e["state"], e["text"])
    assert rep.params["jointed_label"] == "Jointed · 1 pin hinge"
    assert e["height_um"] == pytest.approx(200.0, abs=0.1) and e["xy_mm"] is not None
    g = rep.params["gap_um"] / 1000.0
    two = stack_bodies(new)
    assert len(two) == 2
    for a, b in zip(*two):
        assert a.distance(b) >= min(g, rep.params["pin_gap_um"] / 1000.0) * (1 - 0.01)
    assert _fails(slice_sections(new, prof)) == 0
    why, info = hold_gate(new, [rep], prof)
    assert why is None and info["links"] == {"1": "loose"}, (why, info)           # (held in the plane: "pinned")
    assert hold_gate(new, [rep], prof, plain=True)[0] is None
    from ajslice.optimize.joints import link_lines
    assert link_lines(rep)[0]["line"] == "Link 1: pin hinge — turns, lifts off upward"


def test_a_link_too_small_for_a_knob_gets_no_pin_hinge(p300):
    from ajslice.optimize.joints import pin_gap_mm, pin_hinge, pin_sizes
    from ajslice.optimize.skeleton import numbers
    n = 60
    nb = numbers(p300, n)
    g, _ = pin_gap_mm(p300, n_layers=n)
    A, B = _blocks(0.1, 0.25, n)                                                 # 150 µm wide parts
    r = pin_hinge(A, B, g, nb["L"], nb["h"], near_pt=(0.0, 0.0))
    assert not r["ok"] and r["need_um"] == pytest.approx(pin_sizes(g, nb["L"])["room"] * 1000, abs=1)


def test_measured_fit_is_the_pin_hinges_gap():
    """`joint_fit_um` (the coupon's pin-hinge row) is the pin hinge's gap and the printed-apart fit."""
    from ajslice.optimize.joints import joint_fit_mm, pin_gap_mm
    p = ProcessProfile.from_nozzle(300)
    assert pin_gap_mm(p, n_layers=125)[0] == pytest.approx(0.0875)
    q = ProcessProfile.from_nozzle(300, joint_fit_um=60.0)
    assert q.joint_fit_um == 60.0
    assert pin_gap_mm(q, n_layers=125)[0] == pytest.approx(0.060) and joint_fit_mm(q)[0] == pytest.approx(0.060)


# --------------------------------------------------------------------------- #
# not in place → printed apart; too small → loose
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("key", ["hinge_lfp_200", "hinge_300_200"])
def test_an_arch_over_its_tongue_is_not_in_place_so_it_prints_apart(key, g5_runs):
    """The hinge fixture's loop roofs the pin's part: separating them in place would leave that roof over a gap, so
    the link prints apart (a pin on one part, a hole through the other) — the laid-apart parts never touch, 0 FAIL,
    and the hold gate passes on the assembled pose (own sections and as the STL reopens)."""
    from ajslice.optimize.hold import hold_gate, stack_bodies
    from ajslice.optimize.joints import _body_sections, separate_in_place
    from ajslice.optimize.skeleton import numbers, section_bodies
    from ajslice.pipeline import slice_sections
    st, new, rep, prof = g5_runs[key]
    bodies = _body_sections(st, section_bodies(st.sections))
    nb = numbers(prof, st.n_layers)
    g = rep.params["gap_um"] / 1000.0
    sep = separate_in_place(bodies[1], bodies[0], bodies[1], bodies[0], g, nb["h"], nb["delta"], 0.0)
    sep2 = separate_in_place(bodies[0], bodies[1], bodies[0], bodies[1], g, nb["h"], nb["delta"], 0.0)
    assert not (sep["ok"] and sep2["ok"]) and (sep["rest"] or sep2["rest"])     # one rests on the other
    e = rep.params["links"][0]
    assert e["state"] == "assemble" and e["shape"] == "pin" and e["tier"] == 6 and e["moves"]
    assert rep.params["jointed_label"] == "Jointed · 1 pin hinge"
    assert rep.elements_after["bodies"] == rep.elements_before["bodies"] == 2
    assert math.hypot(*e["offset_mm"]) > 0
    two = stack_bodies(new)
    assert len(two) == 2
    for a, b in zip(*two):
        if not a.is_empty and not b.is_empty:
            assert a.distance(b) >= g * (1 - 1e-6)
    assert _fails(slice_sections(new, prof)) == 0
    why, info = hold_gate(new, [rep], prof)
    assert why is None and info["pose"] == "assembled", (why, info)
    assert hold_gate(new, [rep], prof, plain=True)[0] is None
    assert any(s.startswith("set part") and "pin" in s for s in e["steps"])


def test_a_link_too_small_for_any_joint_is_loose_with_the_room_in_its_line(g5_runs):
    from ajslice.optimize.joints import link_lines
    from ajslice.pipeline import slice_sections
    st, new, rep, prof = g5_runs["hinge_lfp_100"]
    e = rep.params["links"][0]
    assert e["state"] == "loose" and not e["moves"] and e["tier"] in (7, 8)
    # work-package item 2 (2026-11-13; TARTNIK_v1.7_INSTRUCTIONS §6, the plan maintainer approved recorded date): the title counts PARTS
    # where it says parts (2 parts, 1 link); was "Jointed · 1 loose part"
    assert rep.params["jointed_label"] == "Jointed · 2 loose parts"
    assert rep.elements_after["bodies"] == 2 and rep.elements_after["fused_links"] == 0
    line = link_lines(rep)[0]["line"]
    assert line.startswith("Link 1: loose") and "needs ≈" in line and "µm of room" in line and len(line) <= 90
    assert _fails(slice_sections(new, prof)) == 0


def test_parts_the_original_leaves_apart_and_no_style_keeps_apart_print_apart(g5_runs):
    """1.2 fused the lip over the bar at 200 µm (no style kept them apart and printable); 1.3 keeps them separate
    parts, as designed — laid apart, since the lip rests on the bar."""
    from ajslice.pipeline import slice_sections
    st, new, rep, prof = g5_runs["lip_lfp"]
    e = rep.params["links"][0]
    assert e["state"] == "separate" and e["apart"] and not e["moves"] and e["original_hold"] == "loose"
    assert rep.elements_after["bodies"] == 2 and rep.elements_after["fused_links"] == 0
    assert _fails(slice_sections(new, prof)) == 0


# --------------------------------------------------------------------------- #
# the invariant
# --------------------------------------------------------------------------- #
def test_the_jointed_design_never_has_a_fused_link(g5_runs):
    """On every synthetic fixture: no link fused, as many parts as the original; `jointed_fused_links` (the
    articulated chain's gate in `optimize`) says 0 — and catches a report that does fuse."""
    import copy
    from ajslice.optimize.candidates import jointed_fused_links
    from ajslice.optimize.contracts import Candidate
    for key, (st, new, rep, prof) in g5_runs.items():
        assert not any(e.get("state") == "fused" for e in rep.params["links"]), key
        assert rep.elements_after["fused_links"] == 0, key
        # never fewer parts (the arch over a tongue on the substrate comes out in 3 — its chevron carve, as in 1.2)
        assert rep.elements_after["bodies"] >= rep.elements_before["bodies"], key
        c = Candidate(name=rep.params["jointed_label"], intent="preserve", ops=[rep], stack=new)
        assert jointed_fused_links(c) == 0, key
    st, new, rep, prof = g5_runs["hinge_lfp_200"]
    bad = copy.deepcopy(rep)
    bad.params["links"][0]["state"] = "fused"
    assert jointed_fused_links(Candidate(name="x", intent="preserve", ops=[bad], stack=new)) == 1
    one = _stack_of([shapely.box(-1, -1, 1, 1)] * new.n_layers)                   # two parts printing as one piece
    assert jointed_fused_links(Candidate(name="x", intent="preserve", ops=[rep], stack=one)) == 1


# --------------------------------------------------------------------------- #
# the words
# --------------------------------------------------------------------------- #
def test_link_lines_are_one_short_line_with_the_reasoning_behind_why(g5_runs):
    from ajslice.optimize.joints import LINE_MAX, link_lines
    seen = set()
    for key, (st, new, rep, prof) in g5_runs.items():
        rows = link_lines(rep)
        assert len(rows) == len(rep.params["links"]) >= 1, key
        for r in rows:
            assert len(r["line"]) <= LINE_MAX and r["line"].startswith(f"Link {r['link']}:"), r["line"]
            assert r["why"].strip() and len(r["why"]) >= len(r["line"]) - 20, key
            seen.add(r["kind"])
    assert {"pin hinge", "loose", "separate"} <= seen
    st, new, rep, prof = g5_runs["hinge_lfp_200"]
    assert link_lines(rep)[0]["line"] == "Link 1: pin hinge, printed apart — set part 2 on part 1's pin"
    assert link_lines(rep) == link_lines(rep.params["links"])                  # a report or its records


def test_a_pinned_link_line():
    from ajslice.optimize.joints import link_line
    r = link_line({"link": 1, "state": "pinned", "style": "pin hinge"})
    assert r["line"] == "Link 1: pin hinge — turns, lifts off upward" and r["kind"] == "pin hinge"


def test_the_title_is_six_words_at_most():
    from ajslice.optimize.joints import TITLE_MAX_WORDS, _words, jointed_title
    st = lambda s, **k: dict(state=s, **k)                                   # noqa: E731
    assert jointed_title([st("pinned")] * 3 + [st("loose")] * 2) == "Jointed · 3 pin hinges, 2 loose"
    # work-package item 2 (2026-11-13; TARTNIK_v1.7_INSTRUCTIONS §6, the plan maintainer approved recorded date): the title counts PARTS
    # where it says parts: a record that names no part is counted by its links, without "parts" (was "Jointed · 5
    # loose parts"); with its parts named, the parts (test_v17_j1)
    assert jointed_title([st("loose")] * 5) == "Jointed · 5 loose"
    assert jointed_title([st("locked")] * 5) == "Jointed · 5 locked"
    assert jointed_title([st("assemble", shape="pin")]) == "Jointed · 1 pin hinge"
    kinds = [st("locked"), st("hooked"), st("pinned"), st("assemble", shape="bayonet"), st("loose"), st("separate")]
    for n in range(1, 6):
        for combo in itertools.combinations_with_replacement(kinds, n):
            t = jointed_title(list(combo))
            assert t.startswith("Jointed") and _words(t) <= TITLE_MAX_WORDS, t


# --------------------------------------------------------------------------- #
# the link map
# --------------------------------------------------------------------------- #
def test_the_link_map_numbers_the_links_and_points_parts_printed_apart_home(g5_runs):
    pytest.importorskip("PySide6")
    from ajslice.gui.link_map import link_map_data
    from ajslice.optimize.contracts import Candidate
    st, new, rep, prof = g5_runs["hinge_lfp_200"]
    d = link_map_data(Candidate(name="x", intent="preserve", ops=[rep], stack=new))
    assert d is not None and len(d["parts"]) == 2
    assert [x["n"] for x in d["links"]] == [1] and d["links"][0]["kind"] == "pin hinge"
    assert len(d["arrows"]) == 1
    a = d["arrows"][0]
    off = rep.params["links"][0]["offset_mm"]
    assert math.hypot(a["from"][0] - a["to"][0], a["from"][1] - a["to"][1]) == pytest.approx(math.hypot(*off))
    x0, y0, x1, y1 = d["bounds"]
    for p in (a["from"], a["to"]):
        assert x0 - 1e-9 <= p[0] <= x1 + 1e-9 and y0 - 1e-9 <= p[1] <= y1 + 1e-9


def test_the_link_map_paints(g5_runs, qapp):
    from PySide6.QtGui import QColor
    from ajslice.gui.link_map import LinkMap
    from ajslice.optimize.contracts import Candidate
    st, new, rep, prof = g5_runs["hinge_lfp_200"]
    for theme in ("dark", "light"):
        w = LinkMap(Candidate(name="x", intent="preserve", ops=[rep], stack=new), theme=theme)
        w.resize(320, 200)
        img = w.grab().toImage()
        cols = {img.pixelColor(x, y).name() for x in range(0, 320, 7) for y in range(0, 200, 7)}
        assert len(cols) > 3, theme                                             # more than the background
        w.deleteLater()


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


# --------------------------------------------------------------------------- #
# H2 — the joint coupon's pin-hinge row and its fit
# --------------------------------------------------------------------------- #
def test_the_joint_coupon_has_a_pin_hinge_row(p300):
    # v1.4 (item 1, 2026-11-08): the row is the optimizer's pin and hole (maintainer 09:06: "a simple pin hole") — a pin (one
    # drop column) in a ring whose hole is the printed pin + the fit; it was the 1.3 pin hinge (a knob in a C socket)
    from ajslice.joint_coupon import DEFAULT_PIN_GAPS_UM, PIN_LAYERS, joint_coupon, joint_sheet_rows, pin_cell_sizes
    from ajslice.optimize.pins import pin_hole_sizes
    from ajslice.preview.frames import path_polyline
    assert DEFAULT_PIN_GAPS_UM == (40, 50, 60, 70, 80, 90, 100)
    plan, feats = joint_coupon(p300)
    pins = [f for f in feats if f.group == "pin"]
    assert [f.id for f in pins] == [f"P{g}" for g in DEFAULT_PIN_GAPS_UM] and all(f.n_layers == PIN_LAYERS for f in pins)
    assert all("pin and hole, fit" in f.design for f in pins)
    L, d = p300.line_width_mm, p300.droplet_mm
    for f in pins:                                     # the ring's inner edge is the fit from the pin's printed edge
        # v1.5 (P3, 2026-11-09): maintainer 11:51 — the pin "should be solid once printed … a circular print, or a pillar
        # like we have on our test coupons, depending on the size": this pin (printed 120 µm) is too wide for one solid
        # Arc, so it is a traced circle (its bead's outer edge at the pin's printed radius) with a centre drop
        sz = pin_hole_sizes(p300, 40, f.gap_um / 1000.0)
        assert sz["traced"]
        col = next(c for c in plan.columns if c.id == f"{f.id}pin")
        assert col.radius_mm == pytest.approx(d / 2) and [c[0] for c in col.centers] == list(range(PIN_LAYERS))
        circ = [pf for pf in plan.paths if pf.k == 0 and pf.id == f"{f.id}p_k0"]
        assert len(circ) == 1 and circ[0].closed
        c0 = shapely.Point(col.centers[0][1], col.centers[0][2])
        bead = shapely.LineString([tuple(q) for q in path_polyline(circ[0])]).buffer(L / 2, quad_segs=16)
        assert c0.hausdorff_distance(bead.exterior) == pytest.approx(sz["r_print"], abs=1e-3)
        assert bead.union(c0.buffer(d, quad_segs=16)).covers(c0.buffer(sz["r_print"] - 2e-3, quad_segs=32))   # solid
        pin = c0.buffer(sz["r_print"], quad_segs=32)
        for k in (0, PIN_LAYERS - 1):
            ring = [pf for pf in plan.paths if pf.k == k and pf.id == f"{f.id}r_k{k}"]
            assert len(ring) == 1
            gr = shapely.LineString([tuple(q) for q in path_polyline(ring[0])]).buffer(L / 2, quad_segs=16)
            assert gr.distance(pin) * 1000 == pytest.approx(f.gap_um, rel=0.02), (f.id, k)
        assert pin_cell_sizes(p300, f.gap_um)["r_hole"] == pytest.approx(
            pin_hole_sizes(p300, 40, f.gap_um / 1000.0)["r_hole"])
    rows = [r for r in joint_sheet_rows(feats) if r["group"] == "pin"]
    assert {r["measure"] for r in rows} == {"turns"} and len(rows) == len(pins)
    assert any("Pins and holes" in ln for ln in plan.extra_header)
    plan2, feats2 = joint_coupon(p300, pin_gaps_um=())
    assert not any(f.group == "pin" for f in feats2)


def test_the_pin_hinge_row_prints(p300):
    """The pin cells by our rules: 0 FAIL in the slice (every wall vertical)."""
    from ajslice.joint_coupon import joint_coupon
    from ajslice.optimize.contracts import SectionStack
    from ajslice.optimize.stack import EMPTY, as_section
    from ajslice.pipeline import slice_sections
    plan, _ = joint_coupon(p300, angles_deg=(60,), gaps_um=(60,), struts=(1,), controls=False,
                           pin_gaps_um=(40, 100))
    h = p300.layer_height_mm
    st = SectionStack(sections=[as_section(plan.design.get(k, EMPTY)) for k in range(plan.n_layers)],
                      z_mm=[(k + 0.5) * h for k in range(plan.n_layers)], layer_height_mm=h, name="jc")
    assert _fails(slice_sections(st, p300)) == 0


def _filled_sheet(tmp_path, turns_from: float):
    from ajslice.joint_coupon import joint_coupon, joint_sheet_csv
    _, feats = joint_coupon(ProcessProfile.from_nozzle(300), angles_deg=[60], gaps_um=[60, 100], struts=[1])
    rows = list(csv.DictReader(io.StringIO(joint_sheet_csv(feats))))
    for r in rows:
        g = float(r["gap_um"]) if r["gap_um"] else 0.0
        r["measured"] = ("yes" if g >= turns_from else "no") if r["measure"] == "turns" else "yes"
    p = tmp_path / "Joint_Coupon_joint_measurements.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return p


def test_the_fit_reads_the_smallest_gap_that_turns_into_joint_fit_um(tmp_path, capsys):
    """`fit_joint` (and `calibrate-fit`, `gen joint-coupon --fit` on the command line) → `joint_fit_um`: the smallest
    pin-hinge gap that turned with every wider one turning; the preset table gets it."""
    from ajslice.cli import main
    from ajslice.joint_coupon import fit_joint, fit_joint_report
    sheet = _filled_sheet(tmp_path, 70.0)
    fit = fit_joint(sheet.read_text(encoding="utf-8"))
    assert fit["joint_fit_um"] == pytest.approx(70.0) and fit["joint_min_gap_um"] == pytest.approx(60.0)
    _, notes = fit_joint_report(sheet.read_text(encoding="utf-8"))
    assert isinstance(notes, list)
    out = tmp_path / "t.json"
    assert main(["calibrate-fit", str(sheet), "--base", "300", "--id", "J70", "--out", str(out)]) == 0
    entry = json.loads(out.read_text(encoding="utf-8"))["presets"]["J70"]
    # v1.4 (item 1, 2026-11-08): the pin row is pins in rings — "pin fit", not "pin-hinge"
    assert entry["joint_fit_um"] == pytest.approx(70.0) and "pin fit" in entry["notes"]["joint_fit_um"]
    text = capsys.readouterr().out
    assert "joint-coupon sheet" in text and "pin fit (smallest that turns): 70 µm" in text
    out2 = tmp_path / "t2.json"
    assert main(["gen", "joint-coupon", "--fit", str(sheet), "--base", "300", "--id", "J70", "--out", str(out2)]) == 0
    assert json.loads(out2.read_text(encoding="utf-8"))["presets"]["J70"]["joint_fit_um"] == pytest.approx(70.0)
    from ajslice import model as M                     # (a preset entry carries the field into the profile)
    assert "joint_fit_um" in M._PRESET_FIELDS                                   # noqa: SLF001
    assert ProcessProfile(joint_fit_um=entry["joint_fit_um"]).joint_fit_um == pytest.approx(70.0)


# --------------------------------------------------------------------------- #
# the Jointed half's fallback: loose parts
# --------------------------------------------------------------------------- #
def test_g5_loose_only_makes_every_link_loose_parts(lfp):
    """G5 with ``loose_only`` (the articulated chain's fallback): no joint tried, every link loose parts — laid apart
    where separating in place would leave an overhang; never fused, 0 FAIL."""
    from ajslice.optimize.joints import articulate_chevron
    from ajslice.pipeline import slice_sections
    new, rep = articulate_chevron(_hinge_stack(lfp, 0.2), lfp, loose_only=True)
    e = rep.params["links"][0]
    assert rep.params["loose_only"] and e["state"] == "loose" and e["apart"] and not e["moves"]
    # work-package item 2 (2026-11-13; TARTNIK_v1.7_INSTRUCTIONS §6, the plan maintainer approved recorded date): the title counts PARTS
    # where it says parts (2 parts, 1 link); was "Jointed · 1 loose part"
    assert rep.params["jointed_label"] == "Jointed · 2 loose parts" and rep.elements_after["bodies"] == 2
    assert rep.elements_after["fused_links"] == 0
    assert _fails(slice_sections(new, lfp)) == 0


def test_when_the_joints_give_no_design_the_jointed_half_is_loose_parts(p300, monkeypatch):
    """The articulated chain: the joints made to fail → the Jointed half is still offered, as loose parts, saying
    why (Mike's plan: "A Jointed design that is all loose parts is still offered, named honestly")."""
    from ajslice.optimize import registry
    from ajslice.optimize.candidates import JOINTED_FALLBACK_CHAIN, jointed_fused_links, optimize
    registry.load_all()
    real = registry.OPERATORS["articulate_chevron"]

    def g5(stack, profile, **kw):
        if not kw.get("loose_only"):
            raise RuntimeError("forced failure (test)")
        return real(stack, profile, **kw)
    monkeypatch.setitem(registry.OPERATORS, "articulate_chevron", g5)
    # design rule (process rule, "Separate, not articulated"; changed 2026-11-13, work-package item 8): SYNTH_link_pair's
    # original holds neither part (its tongue slides out from under the bridge), so it is one design of separate
    # parts, not an articulated pair; the articulated chain is tested on SYNTH_pin_hinge, whose original holds both
    # (was SYNTH_link_pair)
    cands = optimize(trimesh.load(str(SYN / "SYNTH_pin_hinge.stl")), p300, intent="preserve",
                     operators=("articulate_chevron",))
    names = [c.name for c in cands]
    # changed 2026-11-21 (1.7a package A3, FOLLOWUPS_v1.7a row P; process rule): a Jointed design that sets
    # no joint is named for it, "Loose parts · N, no joint" (was "Jointed · N loose parts"); still the Jointed half
    from ajslice.optimize.candidates import _kind_of
    assert len(cands) == 1 and _kind_of(cands[0]) == "jointed" and re.fullmatch(r"Loose parts · \d+, no joint",
                                                                                names[0]), names
    c = cands[0]
    assert jointed_fused_links(c) == 0 and c.metrics.fail_layers == 0
    warns = [w for r in c.ops for w in (r.warnings or [])]
    assert any("did not give a printable design" in w and "forced failure" in w for w in warns), warns
    # v1.4 (item 1, 2026-11-08): the Jointed chain is "Pin joints" (pin and hole on every link; was "Chevron joints")
    assert any(s.get("chain") == "Pin joints" for s in cands.skipped) and JOINTED_FALLBACK_CHAIN == "Loose parts"
