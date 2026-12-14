"""
v1.1 fix round 3, builder E1 — design elements kept as Mike decided on 2026-11-03 (docs/PLAN_v1.1.md §4 items 16–18):

* item 16 — "Items with overhangs like text can be filled in, if its an overhang like a bridge or strut, these should
  aim to be preserved with support, or redesigned to make them viable and preserve design elements.": a hollow is a
  RECESS (lettering: filled, said with the count) or a SPACE (a room an opening looks into: kept open, supported);
  a hollow that is neither clearly the one nor the other is kept;
* item 17 — narrower is kept (KEEP_PRINT_MIN stays);
* item 18 — "if it was open, it was an intentional design, if viable to print it should be preserved, if not, then it
  gets filled in": a designed hole the original prints closed is widened and kept; one no redesign can open is filled,
  with the numbers.

The vault claim of `elements` / `repair` (a pointed vault over a closed hollow still FAILs) is measured here, and so is
the support that does print (a column whose corbelled capital stays an island).

SYNTHETIC geometry only (built here, or fixtures/optimizer/synthetic from fixtures/make_synthetic_v110_e1.py) — never a
third-party model.  Both profiles: Mike's app profile (preset 300, droplet 30 µm, layer 2 µm, critical 40°) and
300-LFP (55° [ASSUMED]).
"""
from __future__ import annotations

import math
import re
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("trimesh")
pytest.importorskip("shapely")
pytest.importorskip("manifold3d")

import shapely  # noqa: E402
from shapely.geometry import Point, box  # noqa: E402

from ajslice.model import ProcessProfile  # noqa: E402
from ajslice.optimize.contracts import SectionStack  # noqa: E402

OPT = Path(__file__).resolve().parents[2] / "fixtures" / "optimizer" / "synthetic"
H = 0.002


def mike() -> ProcessProfile:
    """Mike's app profile (v1.0.0 test, 2026-11-01): preset 300, droplet 30 µm, layer 2 µm, critical 40°."""
    return ProcessProfile.from_nozzle(300, droplet_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


def lfp() -> ProcessProfile:
    return ProcessProfile.from_nozzle("300-LFP")


PROFILES = {"300@40": mike, "300-LFP@55": lfp}
_RUNS: dict = {}


def _stack(secs, name: str) -> SectionStack:
    return SectionStack(list(secs), [(k + 0.5) * H for k in range(len(secs))], H, name)


def _mesh(name: str):
    from ajslice.io.stl import load_mesh
    return load_mesh(OPT / f"{name}.stl")


def run(name: str, prof_key: str, intent: str = "preserve"):
    """optimize() on a SYNTHETIC fixture at its own height, as the app's sheet calls it (max width 8 mm); once."""
    from ajslice.optimize.candidates import _source_stack
    from ajslice.tests.cachekit import cached_optimize
    key = (name, prof_key, intent)
    if key not in _RUNS:
        prof = PROFILES[prof_key]()
        mesh = _mesh(name)
        h = float(mesh.extents[2])
        # 2026-11-14, T-d (process rule, design rule: a shared cached run; this file keeps its own mesh developer and
        # its own assertions): the run goes through the test cache (`cachekit.cached_optimize`), the same mesh,
        # profile and options as before (was `optimize(…)` here, once per module)
        cands = cached_optimize(mesh, prof, intent=intent, target_height_mm=h, max_width_mm=8.0, name=name)
        orig = _source_stack(mesh, prof, h, 8.0, name)[0]
        _RUNS[key] = (prof, orig, cands)
    return _RUNS[key]


def own_fails(stack, prof) -> int:
    from ajslice.pipeline import slice_sections
    return int(slice_sections(stack, prof).layer_status_counts().get("fail", 0))


def judged(c, **match) -> list:
    return [j for j in c.stack.meta.get("elements_judged", []) if all(j.get(k) == v for k, v in match.items())]


def box_open_share(result, prof, xy_box, z0_mm: float, z1_mm: float) -> float:
    """The share of a box (x0, y0, x1, y1 mm × z0..z1) open in the app's own print of `result` (the .lsp's paths,
    `elements.printed_views`): the test's own probe of a window or a door."""
    from ajslice.optimize.elements import printed_views
    pv = printed_views(result, prof)
    zs = [L.z_mm for L in result.plan.layers]
    b = box(*xy_box)
    tot = kept = 0.0
    for k, z in enumerate(zs):
        if z0_mm <= z <= z1_mm:
            tot += b.area
            g = pv[k]
            kept += b.area if g is None or g.is_empty else b.difference(g).area
    return kept / tot if tot else 1.0


# --------------------------------------------------------------------------- #
# the vault claim, measured (module docs of elements / repair / openings)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_a_closed_vault_fails_and_a_column_island_prints(prof_key):
    """A pointed vault over a closed hollow: since 1.8 (F1, D-170) its last gap, narrower than the min trace and printed
    over, is a closing and the vault prints (until 1.8 the check called it a ceiling jutting ≥ min trace / 2: 15.3 µm at
    40°, 16.1 µm at 55°, ours); the optimizer judges it so too (E6: `vault_prints`).  A ceiling on columns whose
    corbelled capitals stay islands prints."""
    from ajslice.optimize.openings import vault_prints
    from ajslice.optimize.repair import fail_layers, fails_of
    from ajslice.pipeline import slice_sections
    from ajslice.slicer.support import FLAT_STEP_ALLOWED
    p = PROFILES[prof_key]()
    L = H / math.tan(math.radians(p.critical_angle_deg))
    d = 0.97 * L
    outer = box(-.15, -.15, .15, .15)
    secs = [outer] * 5 + [outer.difference(Point(0, 0).buffer(0.08, 64))] * 20
    r = 0.08
    while r > 0:                                       # the vault: the hole shrinks by one step a layer
        r -= d
        secs.append(outer.difference(Point(0, 0).buffer(r, 64)) if r > 1e-4 else outer)
    secs += [outer] * 5
    res = slice_sections(_stack(secs, "vault"), p)
    # 2026-12-03 (1.8 E6, design rule; the slicer's rule since F1): the vault's last gap is a closing — 0 FAIL, and
    # `vault_prints` says so (was: one FAIL layer, a 15.3 / 16.1 µm jut, and vault_prints False with jut_um 15.0)
    assert fail_layers(res) == [], [(f.k, f.code) for f in fails_of(res)]
    ok, num = vault_prints(p, H)
    assert ok and num["last_gap_um"] == 30.0 and num["flat_um"] == round(FLAT_STEP_ALLOWED * L * 1000, 1)
    # columns with corbelled capitals, separate islands until the last layer: 0 FAIL
    room, outer2 = box(-.14, -.14, .14, .14), box(-.2, -.2, .2, .2)
    cols = [box(x - .03, y - .03, x + .03, y + .03) for x in (-.07, 0, .07) for y in (-.07, 0, .07)]
    secs = [outer2] * 5 + [outer2.difference(room).union(shapely.union_all(cols))] * 20
    g = 0.0
    while True:
        g += d
        cap = shapely.union_all([c.buffer(g, join_style=2) for c in cols]).union(
            outer2.difference(room.buffer(-g, join_style=2)))
        secs.append(outer2.intersection(cap))
        if secs[-1].area >= outer2.area * 0.9999 or g > .1:
            break
    secs += [outer2] * 5
    assert fail_layers(slice_sections(_stack(secs, "columns"), p)) == []


# --------------------------------------------------------------------------- #
# item 16 — recess or space (the rule, with its numbers)
# --------------------------------------------------------------------------- #
def _classified(name: str, prof):
    from ajslice.optimize import elements as EL
    from ajslice.optimize.stack import stack_from_mesh
    mesh = _mesh(name)
    st = stack_from_mesh(mesh, prof, target_height_mm=float(mesh.extents[2]))
    els = EL.find_elements(st, prof)
    EL.classify_hollows(els, st, prof)
    return st, [e for e in els if e.kind == "hole" and e.roofed]


def test_the_hollow_rule_with_its_numbers():
    """A room an opening looks into is a space (its walls go on below with a gap); engraved lettering is a recess
    (open below, 6 µm deep, strokes 40 µm ≤ 2 lines); a wide pocket open to the substrate is neither clearly — kept."""
    p = mike()
    _st, room = _classified("SYNTH_room_window_door", p)
    assert len(room) == 1 and room[0].hollow == "space" and room[0].facts["looks_in"], room[0].facts
    assert room[0].facts["walled"] >= 0.5 and room[0].facts["below_open"] >= 0.5
    assert min(room[0].room) < room[0].k0 and min(room[0].room) == 20          # the room down to its floor
    _st, letters = _classified("SYNTH_lettered_slab", p)
    assert len(letters) == 3 and {e.hollow for e in letters} == {"recess"}, [e.facts for e in letters]
    for e in letters:
        assert e.facts["on_substrate"] and e.facts["depth_um"] == 6.0 and 39.0 <= e.facts["stroke_um"] <= 50.0
    _st, pocket = _classified("SYNTH_pocket_block", p)
    assert len(pocket) == 1 and pocket[0].hollow == "space", pocket[0].facts
    # v1.1 fix round 3 (E1b, process rule, PLAN §4 item 30), pinned result changed — before: "280 µm wide > 2
    # printed lines: a pocket, not lettering" (a space); now that pocket is a SOCKET: a blind pocket open to the
    # substrate (its room reaches layer 0), a roof above, no opening looking in
    assert pocket[0].is_socket and not pocket[0].facts["looks_in"] and min(pocket[0].room) == 0, pocket[0].facts
    assert pocket[0].facts["rule"] == ("a blind pocket open to the substrate under its roof (138 µm deep, 280 µm "
                                       "across), no opening looking in: a socket"), pocket[0].facts
    assert not room[0].is_socket and not any(e.is_socket for e in letters)     # the room and the lettering are not


# --------------------------------------------------------------------------- #
# the cabin: a room with a flat roof, a window and a door
# --------------------------------------------------------------------------- #
WINDOW = ((-0.11, -0.20, 0.01, -0.14), 0.14, 0.24)    # (x0, y0, x1, y1), z0, z1 mm — SYNTH_room_window_door
DOOR = ((0.20, -0.02, 0.26, 0.08), 0.04, 0.22)


@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_the_room_stays_open_and_its_window_and_door_too(prof_key):
    """Mike item 16: the room under the flat roof is kept open (its ceiling on a column with corbelled capitals, the
    window and the door pointed arches), 0 FAIL in the app's own slice and in an independent re-slice."""
    from ajslice.gui.optimizer import element_lines
    prof, orig, cands = run("SYNTH_room_window_door", prof_key)
    assert own_fails(orig, prof) >= 1
    assert cands, cands.why
    best = cands[0]
    assert judged(best, hollow="space")[0]["status"] == "supported", judged(best, hollow="space")
    assert judged(best, hollow="space")[0]["share_print"] >= 0.4
    assert any(r.op == "support_spaces" for r in best.ops)
    lines = [t for _s, t, _tip in element_lines(best)[0]]
    # v1.1 fix round 3 (E1b), pinned wording changed: the layers the support fills (its capitals under the ceiling)
    # are said — before: "kept open, the ceiling on 1 column, N % open in print (M % before)"
    # v1.6 work-package M1 (process rule: a drop prints stroke / 2 + ArcR − droplet / 2, smaller than 1.5's ArcR + d/2):
    # the support's capitals fill fewer layers under the ceiling — one layer is said "its top (layer 149)"
    # 2026-12-03 (1.8 E6): since F1 (design rule, the slicer's ring rule) the room's top layers are said "closed in print"
    # (seen at v18-w3 2f45180, before E6, and after E6 alike).  Measured (ours, scratch/e6/room_probe.json): the ring
    # between the capital (an island on its column: one body with the floor) and the walls' corbels drops under the
    # 30 µm min trace and is printed over — at 300 on layers 144–149, 29.55 → 24.17 → 19.07 → 13.74 → 8.31 → 2.78 µm
    # wide; at 300-LFP on 140–149, 29.99 → 1.62 µm; the roof is layer 150; 0 FAIL.  No flat roof: every printed-over
    # ring is under one trace.  "filled by the support" is still accepted
    assert any(re.match(r"Room under a roof, layers 20–149: (kept open, the ceiling on 1 column, |the ceiling on 1 "
                        r"column; open up to layer \d+, its top \((layers \d+–149|layer 149)\) "
                        r"(filled by the support|closed in print); )"
                        r"\d+ % open in print \(\d+ % before\)$", t) for t in lines), lines
    for c in cands:
        assert own_fails(c.stack, prof) == 0, c.name
        sp = judged(c, hollow="space")[0]
        assert sp["status"] in ("supported", "kept", "narrower", "part_filled"), (c.name, sp)
        for xy, z0, z1 in (WINDOW, DOOR):
            assert box_open_share(c.result, prof, xy, z0, z1) >= 0.25, (c.name, xy)
        assert not [w for r in c.ops for w in r.warnings if re.search(r"\b(SUPPORT|ANGLE|STEP)\b", w)]


# --------------------------------------------------------------------------- #
# lettering: filled, said with the count
# --------------------------------------------------------------------------- #
def test_lettering_is_filled_and_said_with_the_count():
    from ajslice.gui.optimizer import element_lines
    prof, _orig, cands = run("SYNTH_lettered_slab", "300@40")
    assert cands, cands.why
    for c in cands:
        assert own_fails(c.stack, prof) == 0
        rec = judged(c, hollow="recess")
        assert len(rec) == 3 and {j["status"] for j in rec} == {"recess"}, rec
        words = [w for r in c.ops for w in r.warnings]
        assert any("fills 3 shallow recesses in the bottom face (layers 0–2 ×3, 6 µm deep, like lettering cut into "
                   "the base): printed solid" in w for w in words), words
        lines = [t for _s, t, _tip in element_lines(c)[0]]
        assert "3 recesses in the bottom: filled — shallow (6 µm deep), like lettering" in lines, lines


# --------------------------------------------------------------------------- #
# item 18 — a designed hole: kept when a redesign prints it open, else filled with the numbers
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_a_designed_hole_the_original_prints_closed_is_widened_and_kept(prof_key):
    from ajslice.optimize import elements as EL
    from ajslice.gui.optimizer import element_lines
    prof, orig, cands = run("SYNTH_block_hole", prof_key)
    assert cands, cands.why
    for c in cands:
        assert own_fails(c.stack, prof) == 0, c.name
        h = judged(c, kind="hole")
        assert len(h) == 1 and h[0]["status"] == "widened", h
        assert h[0]["share_original_print"] < 0.5 and h[0]["share_print"] >= EL.KEEP_PRINT_MIN
        assert h[0]["after_um"] >= EL.BORE_WIDTH_MARGIN * prof.min_trace_mm * 1000 - 0.5
        assert any(r.op == "widen_holes" for r in c.ops)
    lines = [t for _s, t, _tip in element_lines(cands[0])[0]]
    assert any(re.match(r"Hole, layers 0–\d+: widened to 34 µm, \d+ % open in print \(0 % before\)$", t)
               for t in lines), lines


def test_a_hole_no_redesign_can_open_is_filled_with_its_numbers():
    from ajslice.gui.optimizer import element_lines
    prof, _orig, cands = run("SYNTH_twin_holes", "300@40")
    assert cands, cands.why
    for c in cands:
        hs = judged(c, kind="hole")
        assert len(hs) == 2 and {j["status"] for j in hs} == {"filled"}, hs
        for j in hs:
            assert "needs ≥ 34 µm with a 58 µm wall, has 20 µm and only 6 µm of material to the next hole" in j["text"]
            assert j["stays_open_at_um"] == 400.0
    lines = [t for _s, t, _tip in element_lines(cands[0])[0]]
    assert "2 holes: filled: needs ≥ 34 µm, has 20 µm, would print open at about 400 µm tall" in lines, lines


# --------------------------------------------------------------------------- #
# neither clearly a recess nor a space: kept (the never-delete rule decides); the gate
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_a_socket_is_tried_clear_and_offered_on_a_column_when_clear_does_not_print(prof_key):
    """Mike 2026-11-04 (PLAN §4 item 30: "i believe its a socket, but offer the column print anyway"): the socket is
    first tried clear — no column in it, its roof pointed at ≥ θc.  Until 1.8 that never printed at 40° / 55° (its
    roof's last gap, printed over, was judged a flat jut), so only the column version was offered.  Since 1.8 (F1,
    D-170) the last gap is a closing: the clear socket prints and is offered first, the column version beside it.  A
    candidate that closes the socket is not offered."""
    from ajslice.gui.optimizer import element_lines
    prof, _orig, cands = run("SYNTH_pocket_block", prof_key)
    assert cands, cands.why
    # 2026-12-03 (1.8 E6, design rule; the slicer's rule since F1 — failing at v18-w3 2f45180 already): the clear socket
    # prints at 40° and 55° (was: never; the best was "Socket on a column", its clear_why "its pointed roof ends in a
    # gap the slicer prints over …"), so a candidate may keep it clear (status "clear")
    for c in cands:
        assert own_fails(c.stack, prof) == 0
        sp = judged(c, hollow="space")
        assert len(sp) == 1 and sp[0]["socket"], sp
        assert sp[0]["status"] in ("clear", "supported", "kept", "narrower", "part_filled"), sp
        assert sp[0]["share_print"] >= 0.25 * sp[0]["share_redesign"] or sp[0]["share_print"] >= 0.10
    names = [c.name for c in cands]
    best = cands[0]
    assert best.name == "Socket kept clear" and "Socket on a column" in names, names
    j = judged(best, hollow="space")[0]
    assert j["status"] == "clear" and j["clear_why"] is None, j
    lines = [t for _s, t, _tip in element_lines(best)[0]]
    assert any(t.startswith("Socket, layers 0–68: kept clear, no column in it, its roof pointed") for t in lines), lines
    col = cands[names.index("Socket on a column")]
    assert judged(col, hollow="space")[0]["status"] == "supported"
    closed = [s for s in cands.skipped if s["reason"] == "elements"]
    assert all("closes the socket" in s["text"] for s in closed), cands.skipped


def test_a_socket_that_prints_clear_is_offered_clear_first_and_on_a_column_too():
    """Where the pointed roof does print (a SYNTHETIC profile at 10°: the step is 11 µm a layer), the clear socket is
    offered and ranks first in preserve, and the column version is offered beside it (Mike: "offer the column print
    anyway")."""
    from ajslice.gui.optimizer import element_lines
    from ajslice.optimize.candidates import optimize
    prof = ProcessProfile.from_nozzle(300, droplet_um=30.0, layer_height_um=2.0, critical_angle_deg=10.0)
    mesh = _mesh("SYNTH_pocket_block")
    cands = optimize(mesh, prof, intent="preserve", target_height_mm=float(mesh.extents[2]), max_width_mm=8.0,
                     name="SYNTH_pocket_block")
    st = [judged(c, hollow="space")[0]["status"] for c in cands]
    assert "clear" in st and "supported" in st, ([c.name for c in cands], st)
    assert st.index("clear") < st.index("supported"), st
    for c in cands:
        assert own_fails(c.stack, prof) == 0, c.name
    clear = cands[st.index("clear")]
    col = cands[st.index("supported")]
    assert clear.name == "Socket kept clear" and col.name == "Socket on a column", (clear.name, col.name)
    assert any(re.match(r"Socket, layers 0–68: kept clear, no column in it, its roof pointed; \d+ % open in print "
                        r"\(100 % before\)$", t) for _s, t, _tip in element_lines(clear)[0]), element_lines(clear)
    assert any(re.match(r"Socket, layers 0–68: a column stands in it(?: and its walls grow inward, 280 → \d+ µm across "
                        r"(?:at|near) its mouth \(layer \d+\); \d+ % open in print \(100 % before\)| \(\d+ % open in "
                        r"print, 100 % before\)) — it no longer takes a pin$", t) for _s, t, _tip in element_lines(col)[0]), element_lines(col)


# --------------------------------------------------------------------------- #
# the measure of a room: only what connects to its openings counts
# --------------------------------------------------------------------------- #
def test_a_sealed_cavity_inside_a_room_is_not_the_room_kept_open():
    from ajslice.optimize import elements as EL
    outer, room = box(-.2, -.2, .2, .2), box(-.14, -.14, .14, .14)
    door = box(.13, -.03, .21, .03)
    e = EL.Element(kind="hole", k0=10, k1=19, regions={k: room for k in range(10, 20)}, width_mm=0.28,
                   where_mm=(0.0, 0.0), roofed=True, hollow="space", room={k: room for k in range(0, 20)})
    walls = outer.difference(room)
    open_views = [walls.difference(door) if k < 10 else walls for k in range(20)]
    assert EL.open_share(e, open_views) > 0.95                # empty and reached through the door
    cavity = room.buffer(-0.03)                               # a support filling the room but for a sealed cavity
    sealed = [(outer.difference(door) if k < 10 else outer).difference(cavity) if 2 <= k <= 17
              else (outer.difference(door) if k < 10 else outer) for k in range(20)]
    share = EL.open_share(e, sealed)
    assert share < 0.05, share


# --------------------------------------------------------------------------- #
# what the user reads: the element lines of the new statuses (no flag codes, no placeholders)
# --------------------------------------------------------------------------- #
def test_element_lines_for_the_new_statuses():
    from ajslice.gui.optimizer import element_lines

    def j(kind, status, k0, k1, sp, p0, **kw):
        d = {"kind": kind, "status": status, "k0": k0, "k1": k1, "share_design": 0.9, "share_print": sp,
             "share_original_print": p0, "width_um": 20.0, "where_um": [0.0, 0.0], "roofed": False,
             "stays_open_at_um": None, "text": f"{kind} {status} sentence"}
        d.update(kw)
        return d
    rows = [j("hole", "supported", 120, 190, 0.88, 1.0, roofed=True, hollow="space", columns=1),
            j("hole", "widened", 34, 80, 0.71, 0.47, after_um=35.0),
            j("hole", "filled", 25, 63, 0.0, 0.0, needs_um=34.5, has_um=20.0, stays_open_at_um=830.0)]
    rows += [j("hole", "recess", 0, 1, 0.0, 0.0, roofed=True, hollow="recess", depth_um=4.0) for _ in range(7)]
    c = types.SimpleNamespace(stack=SectionStack([], [], H, "x", meta={"elements_judged": rows}))
    texts = [t for _s, t, _tip in element_lines(c)[0]]
    assert "Room under a roof, layers 120–190: kept open, the ceiling on 1 column, 88 % open in print (100 % before)" \
        in texts, texts
    assert "Hole, layers 34–80: widened to 35 µm, 71 % open in print (47 % before)" in texts, texts
    assert "Hole, layers 25–63: filled: needs ≥ 34 µm, has 20 µm, would print open at about 830 µm tall" in texts
    assert "7 recesses in the bottom: filled — shallow (4 µm deep), like lettering" in texts, texts
    from ajslice.ui.plain import honest_text
    for t in texts:
        assert honest_text(t) == t and "→" not in t and not re.search(r"\b[A-Z]{4,}\b", t), t


# --------------------------------------------------------------------------- #
# the redesign's cost: a perforated plate (many small holes) — fast, and bounded by the run's budget
# --------------------------------------------------------------------------- #
def perforated_plate(n: int = 20, hole_um: float = 20.0, pitch_um: float = 80.0, layers: int = 12) -> SectionStack:
    """A plate of n × n square holes of `hole_um` (narrower than the min trace: the slicer prints them closed), every
    layer the same — SYNTHETIC."""
    from shapely.geometry import Polygon
    p, h = pitch_um / 1000.0, hole_um / 1000.0
    side = n * p
    holes = [box(i * p + (p - h) / 2, j * p + (p - h) / 2, i * p + (p + h) / 2, j * p + (p + h) / 2).exterior.coords
             for i in range(n) for j in range(n)]
    sec = Polygon(box(0.0, 0.0, side, side).exterior.coords, holes)
    return _stack([sec] * layers, "SYNTH_perforated_plate")


def test_a_perforated_plate_is_redesigned_in_seconds_and_its_holes_left_to_the_pattern():
    """400 holes the original prints closed: a pattern, left to the pattern operators — never widened one by one
    (337 cells took 99 s of CPU that way, ours, and a lattice's candidates retile them anyway)."""
    import time
    from ajslice.optimize import elements as EL, openings as OPN
    from ajslice.pipeline import slice_sections
    prof = mike()
    st = perforated_plate()
    res0 = slice_sections(st, prof)
    els = EL.find_elements(st, prof)
    EL.classify_hollows(els, st, prof)
    EL.with_print_shares(els, res0, prof)
    holes = [e for e in els if e.kind == "hole" and not e.roofed]
    assert len(holes) > OPN.HOLE_PATTERN_MIN, len(holes)
    t = time.process_time()
    rd = OPN.redesign(st, prof, els, height_um=st.n_layers * 2.0, slice_fn=lambda s_: slice_sections(s_, prof))
    took = time.process_time() - t
    assert took < 5.0, took                                          # ours: well under a second
    assert not rd.reports and rd.stack is st
    assert all(e.info.get("pattern") == len(holes) for e in holes)


def test_the_redesign_stops_at_the_runs_budget_and_says_so():
    """The redesign runs under the run's own budget (the chains'), so a model with many elements never hangs the app:
    at a budget it cannot meet it stops, every chain starts from the design as it is, and one plain line says so."""
    from ajslice.optimize import openings as OPN
    from ajslice.optimize.candidates import optimize
    prof = mike()
    # 20 holes (under the pattern size): each widened one by one, far more than 0.01 s of CPU
    st = perforated_plate(n=4, layers=8)
    cands = optimize(st, prof, intent="preserve", target_height_mm=st.n_layers * H, max_width_mm=8.0,
                     name="SYNTH_perforated_plate", chain_budget_s=0.01)
    assert OPN.HOLE_PATTERN_MIN >= 16
    line = "design-element redesign stopped at its time budget (0.01 s), so every redesign starts from the design as it is"
    assert any(line in n.lower() for n in cands.notes), cands.notes
    if not len(cands):                                               # the line is in the why the empty page shows
        assert line in cands.why.lower(), cands.why
    assert all(r.op not in ("widen_holes", "support_spaces") for c in cands for r in c.ops)


# --------------------------------------------------------------------------- #
# a room kept only in part says which layers were filled (QA of the merged E1: Benchy's cabin at 300 read "kept, 42 %"
# while its print was solid over its top 20 layers)
# --------------------------------------------------------------------------- #
def test_a_room_filled_at_the_top_says_so_with_its_layers_and_a_room_left_open_says_kept():
    from ajslice.gui.optimizer import element_lines
    from ajslice.optimize import elements as EL
    n = 10
    room = {k: box(-0.1, -0.1, 0.1, 0.1) for k in range(n)}
    walls = box(-0.15, -0.15, 0.15, 0.15).difference(box(-0.1, -0.1, 0.1, 0.1)).difference(box(0.09, -0.03, 0.16, 0.03))
    solid = box(-0.15, -0.15, 0.15, 0.15)

    def room_element():
        return EL.Element(kind="hole", k0=6, k1=n - 1, regions={k: room[k] for k in range(6, n)}, width_mm=0.2,
                          where_mm=(0.0, 0.0), roofed=True, hollow="space", room=dict(room), viable=False,
                          share_print0=1.0, print0_layers={k: 1.0 for k in range(n)})
    prof = mike()
    lines = {}
    for case, views in (("open", [walls] * n), ("top filled", [walls] * 7 + [solid] * 3)):
        j = EL.judge([room_element()], None, None, prof, height_um=n * 2.0, views=(views, views))
        c = types.SimpleNamespace(stack=SectionStack([], [], H, "x", meta={"elements_judged": j}))
        lines[case] = ([t for _s, t, _tip in element_lines(c)[0]], j, EL.summary_lines(j))
    texts, j, _said = lines["open"]
    assert j[0]["status"] == "kept" and not j[0]["filled_runs"], j
    assert texts == ["Room under a roof, layers 0–9: kept, 100 % open in print (100 % before)"], texts
    texts, j, said = lines["top filled"]
    assert j[0]["status"] == "part_filled" and j[0]["filled_runs"] == [[7, 9, "support"]] and j[0]["open_to"] == 6, j
    assert texts == ["Room under a roof, layers 0–9: open up to layer 6, its top (layers 7–9) filled by the support; "
                     "70 % open in print (100 % before)"], texts
    assert "kept," not in texts[0]
    # the same in the candidate's warnings (and so in the command line's optimize_summary.json)
    assert any("only in part — open up to layer 6, its top (layers 7–9) filled by the support (70 % open in print"
               in t for t in said), said
