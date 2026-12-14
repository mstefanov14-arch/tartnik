"""1.8 (package D2): chains held back in the first pass — docs/v1.8/PASS_PRESCREEN.md.

In the first pass (a room held open on columns, the 1.5 route as its fallback) a chain whose design already closes an
element the gate keeps is never offered, so its slice, repair and gate wait: they are done, in order, only when the
first pass's answer is shown.  These tests pin that the answer is then word for word the one the pass gave before,
and that when the 1.5 route answers, the held chains are never finished.  SYNTHETIC fixture (a room with a window and
a door), at preset 300 (the values) and 300-LFP.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

pytest.importorskip("trimesh")
pytest.importorskip("shapely")
pytest.importorskip("manifold3d")

from ajslice.model import ProcessProfile  # noqa: E402
from ajslice.optimize import candidates as C  # noqa: E402
from ajslice.optimize import elements as EL  # noqa: E402

OPT = Path(__file__).resolve().parents[2] / "fixtures" / "optimizer" / "synthetic"
NAME = "SYNTH_room_window_door"
PROFILES = {
    "300": lambda: ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0),
    "300-LFP": lambda: ProcessProfile.from_nozzle("300-LFP"),
}
CLOCK = {"seconds", "chain_seconds", "timing_s", "timings", "timings_s", "gate_seconds"}
NUM_S = re.compile(r"\d+(\.\d+)? s\b")


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items() if k not in CLOCK}
    if isinstance(x, list):
        return [_plain(v) for v in x]
    if isinstance(x, str):
        return NUM_S.sub("N s", x)
    return x


def _answer(res, folder: Path) -> dict:
    lsp = []
    for i, c in enumerate(res):
        C.save_candidate(c, folder / str(i), overwrite=True)
        lsp.append(sorted((p.name, p.read_bytes()) for p in (folder / str(i)).rglob("*.lsp")))
    return {"designs": [c.name for c in res], "notes": _plain(list(res.notes)), "why": res.why,
            "skipped": _plain([dict(s) for s in (res.skipped or [])]),
            "records": [_plain(json.loads(json.dumps(C.candidate_record(c), default=str))) for c in res],
            "lsp": lsp}


def _run(prof):
    from ajslice.io.stl import load_mesh
    mesh = load_mesh(OPT / f"{NAME}.stl")
    return C.optimize(mesh, prof, intent="preserve", target_height_mm=float(mesh.extents[2]), max_width_mm=8.0,
                      name=NAME)


def _clear():
    for c in (C._DIAG_CACHE, C._KEEP_CACHE, C._OUTCOMES, C._VIEWS0):
        c.clear()


@pytest.mark.slow
@pytest.mark.parametrize("preset", list(PROFILES))
def test_held_chains_finished_after_an_empty_15_route_give_the_same_answer(preset, monkeypatch, tmp_path):
    """Every chain of the first pass held back (forced), the 1.5 route made to offer nothing: the first pass runs again
    with nothing held, and its answer — designs, notes in their order, skipped records, records, `.lsp` — is the one
    the pass gives without holding (where it offers the room kept open, from its first chain)."""
    prof = PROFILES[preset]()
    _clear()
    plain = _run(prof)
    assert len(plain) and plain.rooms_supported         # (the fixture's first pass answers: the case shown here)
    _clear()
    real = C._optimize
    seen: list = []

    def two_passes(source, profile, **kw):
        seen.append(kw.get("keep_rooms", True))
        if kw.get("keep_rooms", True) is False:          # the 1.5 route offers nothing
            r = C.Candidates([], notes=["nothing"], why="nothing prints")
            r.rooms_supported = False
            return r
        return real(source, profile, **kw)
    held: list = []
    monkeypatch.setattr(C, "_optimize", two_passes)
    monkeypatch.setattr(EL, "lost_in_design", lambda *a, **k: held.append(1) or [object()])
    forced = _run(prof)
    assert seen == [True, False, True] and len(held) >= 2      # held; the 1.5 route; the first pass again (it answers)
    assert _answer(forced, tmp_path / "forced") == _answer(plain, tmp_path / "plain")


@pytest.mark.slow
@pytest.mark.parametrize("preset", list(PROFILES))
def test_when_the_15_route_answers_the_held_chains_are_never_finished(preset, monkeypatch):
    prof = PROFILES[preset]()
    _clear()
    real = C._optimize
    repaired: list = []
    real_rep = C._repaired

    def two_passes(source, profile, **kw):
        if kw.get("keep_rooms", True) is False:
            r = C.Candidates(["the 1.5 route's design"], notes=["its note"])
            r.rooms_supported = False
            return r
        return real(source, profile, **kw)
    monkeypatch.setattr(C, "_optimize", two_passes)
    monkeypatch.setattr(EL, "lost_in_design", lambda *a, **k: [object()])
    monkeypatch.setattr(C, "_repaired", lambda *a, **k: repaired.append(1) or real_rep(*a, **k))
    out = _run(prof)
    assert list(out) == ["the 1.5 route's design"]
    assert out.notes[0].startswith("Holding the room under the roof open on columns gave no design")
    assert repaired == []                                # no held chain was sliced, repaired or gated


@pytest.mark.parametrize("preset", list(PROFILES))
def test_lost_in_design_only_for_a_design_that_closes_the_element(preset):
    """The test the chains are held on: the room of the fixture, judged on its original design (open), and on that
    design with the room filled (closed); filling more of the model never opens it again."""
    import shapely
    from ajslice.io.stl import load_mesh
    from ajslice.optimize.stack import derive
    from ajslice.pipeline import slice_sections
    prof = PROFILES[preset]()
    mesh = load_mesh(OPT / f"{NAME}.stl")
    orig = C._source_stack(mesh, prof, float(mesh.extents[2]), 8.0, NAME)[0]
    elems = EL.find_elements(orig, prof)
    EL.classify_hollows(elems, orig, prof)
    elems = EL.with_print_shares(elems, slice_sections(orig, prof), prof)
    rooms = [e for e in elems if e.is_space and e.room]
    assert rooms
    assert not [e for e in EL.lost_in_design(rooms, orig, prof) if e in rooms]
    room = rooms[0]
    filled = derive(orig, sections=[shapely.union_all([g, room.room[k]]) if k in room.room else g
                                    for k, g in enumerate(orig.sections)])
    if room.share_print0 is not None and room.share_print0 >= EL.PRINTABLE_SHARE and not room.roofed:
        assert room in EL.lost_in_design(rooms, filled, prof)
    more = derive(filled, sections=[g.buffer(0.002) for g in filled.sections])
    assert set(map(id, EL.lost_in_design(rooms, filled, prof))) <= set(map(id, EL.lost_in_design(rooms, more, prof)))


@pytest.mark.slow
@pytest.mark.parametrize("preset", list(PROFILES))
def test_a_design_after_a_held_chain_runs_the_pass_again(preset, monkeypatch, tmp_path):
    """The first chain held (forced), a later chain gives a design: the pass runs again with nothing held, no design
    is handed over twice, and the answer is the plain run's.  SYNTHETIC pocket block (a socket kept on a column)."""
    from ajslice.io.stl import load_mesh
    prof = PROFILES[preset]()
    mesh = load_mesh(OPT / "SYNTH_pocket_block.stl")

    def run(on_design=None):
        return C.optimize(mesh, prof, intent="preserve", target_height_mm=float(mesh.extents[2]), max_width_mm=8.0,
                          name="SYNTH_pocket_block", on_design=on_design)
    _clear()
    a_seen: list = []
    plain = run(lambda c, info: a_seen.append(c.name))
    _clear()
    calls: list = []
    real = EL.lost_in_design
    monkeypatch.setattr(EL, "lost_in_design",
                        lambda *a, **k: calls.append(1) or ([object()] if len(calls) == 1 else real(*a, **k)))
    b_seen: list = []
    again = run(lambda c, info: b_seen.append(c.name))
    if not calls or not plain.rooms_supported:
        pytest.skip("no chain could be held on this fixture at this preset")
    assert b_seen == a_seen
    assert _answer(again, tmp_path / "b") == _answer(plain, tmp_path / "a")
