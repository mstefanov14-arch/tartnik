"""
v1.2 B1 — joints PRINTED APART and ASSEMBLED after (a new tier 4, before "fused").

Mike 2026-11-05 02:40: "a hook from below, similar to a dovetail, where you might have a hollow cavity, with a block
printing up through the gap … the bodies are printed on the same plate, but do need to be assembled onto each other
using that hook geometry"; 02:54: "If printed separately, just space it further in clearance, such that the body of the
part with the hook, is entirely separate from the body which it will hook into."

Function tests on SYNTHETIC geometry only (fixtures/optimizer/synthetic/SYNTH_pin_hinge: two parts that hold as designed,
a pin through a loop — at 300-LFP 500 µm the print-in-place hooks need ≈ 810 µm, so 1.1.1 fused it).
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import shapely
import shapely.affinity as aff
import trimesh

from ajslice.model import ProcessProfile

ROOT = Path(__file__).resolve().parents[2]
SYN = ROOT / "fixtures" / "optimizer" / "synthetic"


@pytest.fixture(scope="module")
def p40():
    return ProcessProfile.from_nozzle(300, droplet_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


@pytest.fixture(scope="module")
def lfp():
    return ProcessProfile.from_nozzle("300-LFP")                      # 55° [ASSUMED]


def _stack(prof, height_mm=None):
    from ajslice.optimize.stack import stack_from_mesh
    return stack_from_mesh(trimesh.load(str(SYN / "SYNTH_pin_hinge.stl")), prof, name="hinge",
                           target_height_mm=height_mm)


def _pair(prof):
    """The hinge's two parts as G5 sees them (each standing on its own), its link, and the numbers."""
    from ajslice.optimize import joints as J
    from ajslice.optimize.skeleton import numbers, section_bodies, support_below
    st = _stack(prof)
    n = st.n_layers
    nb = numbers(prof, n)
    bodies = [support_below(b, prof)[0] for b in J._body_sections(st, section_bodies(st.sections))]
    g, _ = J.joint_gap_mm(prof, n_layers=n)
    ln = J._find_links(bodies, list(st.z_mm), g)[0]
    f, _ = J.joint_fit_mm(prof)
    da = nb["h"] / math.tan(math.radians(nb["theta"] + 2.0))
    return bodies, ln, f, da, nb


@pytest.fixture(scope="module")
def joints_lfp(lfp):
    """`_assemble` on the hinge at 300-LFP, both shapes, the socket in the plate (the part with room for it)."""
    from ajslice.optimize import joints as J
    bodies, ln, f, da, nb = _pair(lfp)
    out = {}
    for shape in J.ASM_SHAPES:
        out[shape] = J._assemble(bodies[0], bodies[1], ln["overlap"], f, da, nb["h"], nb["L"], shape,
                                 min_trace=nb["mt"], step_mm=nb["delta"])
    return out, f, nb


@pytest.fixture(scope="module")
def g5_lfp(lfp):
    from ajslice.optimize.joints import articulate_chevron
    st = _stack(lfp)
    new, rep = articulate_chevron(st, lfp)
    return st, new, rep


def test_tenon_in_socket(joints_lfp):
    """On every layer A's joint part lies inside B's socket with ≥ the fit all round, and the bayonet's head passes
    through the entry (its widest section, where it is when B is lowered, ≥ the fit from B on every layer up to the
    head's top)."""
    out, f, nb = joints_lfp
    for shape, r in out.items():
        assert r["ok"], (shape, r["why"])
        parts, B = r["parts"], r["B"]
        n_in = 0
        for k, (p, b) in enumerate(zip(parts, B)):
            if p.is_empty or b.is_empty:
                continue
            assert p.distance(b) >= f * (1 - 0.01), (shape, k, p.distance(b))
            n_in += 1
        assert n_in > 20, shape
    r = out["bayonet"]
    v, s = r["v"], r["slide_mm"]
    head = max((p for p in r["parts"] if not p.is_empty), key=lambda p: p.area)
    entry = aff.translate(head, v[0] * s, v[1] * s)                  # B's frame: where the head is as B comes down
    for k in range(r["k_end"] + 1):
        if not r["B"][k].is_empty:
            assert entry.distance(r["B"][k]) >= f * (1 - 0.01), (k, entry.distance(r["B"][k]))


def _juts(secs, prof, mult=3.0):
    """Layers whose section reaches more than mult × the step limit past the layer below (the jut rule)."""
    from ajslice.optimize.skeleton import numbers
    lim = mult * numbers(prof)["delta"]
    bad = []
    for k in range(1, len(secs)):
        s, b = secs[k], secs[k - 1]
        if s is None or s.is_empty:
            continue
        x = s.difference(b.buffer(lim)) if b is not None and not b.is_empty else s
        if x.area > (0.5 * float(prof.droplet_mm)) ** 2:
            bad.append(k)
    return bad


@pytest.mark.parametrize("which", ["p40", "lfp"])
def test_overhang_both_parts_print_on_their_own(which, request):
    """Every layer of both parts, as each prints on its own: no jut past 3 × the step limit, at 300 and 300-LFP."""
    from ajslice.optimize import joints as J
    prof = request.getfixturevalue(which)
    bodies, ln, f, da, nb = _pair(prof)
    for shape in J.ASM_SHAPES:
        r = J._assemble(bodies[0], bodies[1], ln["overlap"], f, da, nb["h"], nb["L"], shape, min_trace=nb["mt"],
                        step_mm=nb["delta"])
        assert r["ok"], (which, shape, r["why"])
        assert _juts(r["A"], prof) == [] and _juts(r["B"], prof) == [], (which, shape)


def test_assembled_hold(joints_lfp):
    """Assembled: the bayonet is locked; the dovetail is hooked, its only way off straight up."""
    out, f, nb = joints_lfp
    assert out["bayonet"]["level"] == "locked" and out["bayonet"]["free"] == []
    d = out["dovetail"]
    assert d["level"] == "hooked" and d["lifts"] == "up" and set(d["free"]) == {"up"}, d["free"]


def test_layout_apart_and_the_design_prints(g5_lfp, lfp):
    """Printed apart: on every layer the moved part is ≥ the joints' gap from every other part, everything inside the
    plate; the design slices with 0 FAIL; the hold gate (own layers and as the STL reopens) judges the assembled pose."""
    from ajslice.optimize.hold import hold_gate, stack_bodies
    from ajslice.optimize.joints import PLATE_MM
    from ajslice.pipeline import slice_sections
    st, new, rep = g5_lfp
    g = rep.params["gap_um"] / 1000.0
    asm = rep.params["assembly"]
    assert asm["moved"] and asm["plate_mm"] == PLATE_MM
    bodies = stack_bodies(new)
    assert len(bodies) == 2
    for k in range(new.n_layers):
        a, b = bodies[0][k], bodies[1][k]
        if not a.is_empty and not b.is_empty:
            assert a.distance(b) >= g * (1 - 1e-6), k
    x0, y0, x1, y1 = shapely.union_all([s for s in st.sections if not s.is_empty]).bounds
    cx, cy, half = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * asm["plate_mm"]
    plate = shapely.box(cx - half, cy - half, cx + half, cy + half)
    assert all(plate.contains(s) for s in new.sections if not s.is_empty)
    assert int(slice_sections(new, lfp).layer_status_counts().get("fail", 0)) == 0
    why, info = hold_gate(new, [rep], lfp)
    assert why is None and info["pose"] == "assembled" and info["links"] == {"1": "locked"}, (why, info)
    assert hold_gate(new, [rep], lfp, plain=True)[0] is None


def test_the_link_record_and_the_steps(g5_lfp):
    st, new, rep = g5_lfp
    e = rep.params["links"][0]
    assert e["state"] == "assemble" and e["tier"] == 4 and e["shape"] == "bayonet" and e["moves"]
    assert e["fit_um"] == pytest.approx(56.3, abs=0.1) and e["moved_part"] == "2" and e["onto_part"] == "1"
    assert len(e["offset_mm"]) == 2 and math.hypot(*e["offset_mm"]) > 0
    steps = e["steps"]
    assert any(s.startswith("lower part 2 onto part 1") for s in steps)
    assert any(s.startswith("slide part 2 toward") and "until it stops" in s for s in steps)
    assert "printed apart and assembled after" in e["text"] and "locked once assembled" in e["text"]
    # v1.3 (item 1, 2026-11-06): the candidate's title is ≤ 6 words ("Jointed · 1 to assemble"); 1.2's long name
    # stays in params["jointed_long"] (the details)
    assert rep.params["jointed_long"] == "Jointed (1 of 1 link: 1 to assemble)"
    assert rep.params["jointed_label"] == "Jointed · 1 to assemble"


def test_tier_order(p40, lfp, g5_lfp):
    """A link where the hook over a lip fits keeps it (tier 2, preset 300); where no print-in-place hook fits but an
    assembled joint does, tier 4 (300-LFP); too small for either: fused, with the size at which one would fit.
    v1.3 (item 1, 2026-11-06): too small for either is never fused any more — a pin printed apart (tier 6) here."""
    from ajslice.optimize.joints import articulate_chevron
    new, rep = articulate_chevron(_stack(p40), p40)
    e = rep.params["links"][0]
    assert e["tier"] == 2 and e["state"] == "locked", (e["tier"], e["state"])
    assert g5_lfp[2].params["links"][0]["tier"] == 4
    new, rep = articulate_chevron(_stack(lfp, 0.2), lfp)                 # 200 µm tall: room for neither
    e = rep.params["links"][0]
    # v1.3 (item 1, 2026-11-06): was fused (tier 5, with the size at which a dovetail would fit); now a pin printed
    # apart (tier 6) — the bayonet's and the dovetail's reasons are in its Why
    assert e["state"] == "assemble" and e["shape"] == "pin" and e["tier"] == 6 and e["moves"]
    assert "printed apart: a bayonet" in e["text"] and "printed apart: a dovetail" in e["text"]
    assert rep.params["jointed_label"] == "Jointed · 1 pin hinge" and rep.elements_after["fused_links"] == 0


def test_the_names():
    from ajslice.optimize.candidates import articulated_name
    from ajslice.optimize.contracts import OpReport
    from ajslice.optimize.joints import dir_words, jointed_label
    assert jointed_label(0, 0, 0, 0, 5) == "Jointed (5 of 5 links: 5 to assemble)"
    assert jointed_label(2, 0, 0, 0, 3) == "Jointed (5 links: 2 locked, 3 to assemble)"
    assert jointed_label(2, 0, 1, 0, 2) == "Jointed (5 links: 2 locked, 2 to assemble, 1 fused)"
    assert jointed_label(5, 0, 0, 0) == "Jointed (5 of 5 links locked)"            # unchanged without assembled
    rep = OpReport(op="articulate_chevron", params={"jointed_label": jointed_label(0, 0, 0, 0, 5)})
    assert articulated_name([rep], "x") == "Jointed (5 of 5 links: 5 to assemble)"
    assert dir_words(1, 0) == "+x" and dir_words(-1, 0.02) == "−x" and dir_words(0.7, 0.7) == "+x+y"
