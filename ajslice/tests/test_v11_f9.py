"""
v1.1 fix round, builder F9 (briefs/2026-11-02_v110/FIX9_wording_gui_cli_docs.md): QA3's defects 3 and 6–10 and QA2's
defect 13 — the wording, the GUI, the command line.
* the optimizer's own reading of the original says the share a strut printed as one drop covers, as the slicer does;
* the command line names a size only with its number, and its why / suggestions name its own flags;
* the command line gives optimize() what the app's worker gives it (the same mesh, size, intent and name);
* a socket its candidate's walls narrow says so with its width before → after; the clear version's failing layers as a
  range, and where its roof is;
* the Keyboard shortcuts sheet lists every key the window binds; *Use this design* says nothing is written;
* one name for the room; no "-0"; a bore printed closed before is "opened"; recesses in the bottom are under no
  ceiling; "volume kept" said as the match it is; the exported op summaries follow the pane's rule (no "a → a").
SYNTHETIC inputs only: shapes built here and the committed synthetic fixtures.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

pytest.importorskip("trimesh")
pytest.importorskip("shapely")
pytest.importorskip("manifold3d")
pytest.importorskip("PySide6")

import numpy as np  # noqa: E402
import shapely  # noqa: E402
from shapely.geometry import Point, box  # noqa: E402

from ajslice.model import ProcessProfile  # noqa: E402
from ajslice.optimize import candidates as C  # noqa: E402
from ajslice.optimize import elements as EL  # noqa: E402
from ajslice.optimize.contracts import OpReport, SectionStack  # noqa: E402
from ajslice.ui import plain as P  # noqa: E402

from .test_gui_app import pump, qapp, win  # noqa: E402,F401
from .test_v11_gui import link_pair_candidate  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OPT_SYN = REPO / "fixtures" / "optimizer" / "synthetic"


def mike() -> ProcessProfile:
    """Mike's app profile: preset 300, droplet 30 µm, layer 2 µm, critical 40°."""
    return ProcessProfile.from_nozzle(300, droplet_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


# --------------------------------------------------------------------------- #
# 1 — the optimizer gives the share for strut-drop layers (QA3 defect 6)
# --------------------------------------------------------------------------- #
def _cross_strut(arm_um: float = 170.0, w_um: float = 34.0):
    """A SYNTHETIC '+' strut 40 µm tall: printed as one drop per layer that cannot reach the arms' ends."""
    import manifold3d as m3
    import trimesh
    a = m3.Manifold.cube([arm_um / 1000, w_um / 1000, 0.04], center=True)
    b = m3.Manifold.cube([w_um / 1000, arm_um / 1000, 0.04], center=True)
    mm = (a + b).translate([0, 0, 0.02]).to_mesh()
    return trimesh.Trimesh(np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts))


def _leaning_round_strut(d_um: float = 90.0, lean_deg: float = 45.0, h_um: float = 40.0):
    """v1.6 WP-B4 (2026-11-10): a SYNTHETIC round strut, `h_um` tall, leaning `lean_deg` from the substrate along +x — an
    upright cylinder sheared: horizontal sections are ellipses d / sin(lean) × d, shifted dz·cot(lean)."""
    import math
    import trimesh
    m = trimesh.creation.cylinder(radius=d_um / 2000, height=h_um / 1000, sections=64)
    m.apply_translation([0, 0, h_um / 2000])
    t = math.radians(lean_deg)
    v = np.array(m.vertices)
    v[:, 0] = v[:, 0] / math.sin(t) + v[:, 2] / math.tan(t)
    return trimesh.Trimesh(v, np.asarray(m.faces))


@pytest.mark.parametrize("preset", ["300", "300-LFP", "300-NMC"])
def test_the_optimizer_says_the_strut_drop_share_as_the_slicer_does(preset):
    # v1.6 work-package / work-package (2026-11-10; D1, process rule, and "Check the true section"): the upright cross (Ø 115.1
    # µm by area, over the 115 µm one Arc prints to size) and a leaning 160 µm one (its drop would cover 65 % of its true
    # section; ours) print filled and have no STRUT_DROP; a round Ø 90 µm strut leaning 45° is a strut whose drop covers
    # 71 % of its sliced section (ours).  At three presets (300-LFP / NMC: 45° also FAILs ANGLE; the WARN and its
    # sentence stay)
    from ajslice.pipeline import slice_mesh_obj
    prof = mike() if preset == "300" else ProcessProfile.from_nozzle(preset)
    res = slice_mesh_obj(_leaning_round_strut(), prof, name="F9_strut", scale=1.0)
    plain = [r.detail.get("plain") for r in C.diagnose(res).reasons if r.code == "STRUT_DROP"]
    assert plain == P.strut_drop_lines(res.plan.flags), plain          # the slicer's own sentence, its share
    last = res.plan.n_layers - 1                                        # 19 (2 µm); 10 at 300-NMC's 3.59 µm
    assert last == (10 if preset == "300-NMC" else 19)
    assert re.fullmatch(rf"Layers 0–{last}: a strut printed as one drop covers only \d+ % of its section — slow the "
                        r"print speed well down at these layers\.", plain[0]), plain


# --------------------------------------------------------------------------- #
# 2 — the command line: a size with its number, its own flags (QA3 defect 7)
# --------------------------------------------------------------------------- #
def test_a_size_is_named_only_with_its_number():
    dropped = [("Solid support", "it still fails on 3 layers after 4 repair rounds (thin pillars lean too far at "
                                 "layers 2–9)")]
    why, sug = C.no_candidate_reason(None, {"fail_layers": 9}, dropped, [], "solid", False, profile=mike(),
                                     wording="app")
    assert "larger size" not in why and not any("larger size" in s for s in sug), (why, sug)
    why, sug = C.no_candidate_reason(None, {"fail_layers": 9}, dropped, [], "solid", False, profile=mike(),
                                     wording="app", size_um=640.0)
    assert sug[0] == "a larger size (about 640 µm tall)" and C.named_height_um(why) == 640.0, (why, sug)


def test_the_command_line_names_its_own_flags():
    app = ('No redesign prints at this size. What could work: a larger size (about 1060 µm tall), the Preserve design '
           'intent, a profile with a lower critical angle than 55° (preset 300 prints at 40°), '
           + C.REMOVAL_APP + " or " + C.UNLIMITED_APP + ".")
    cli = C.cli_text(app)
    for flag in ("--height 1060", "--intent preserve", "--preset 300", "--allow-removal", "--no-time-limit"):
        assert flag in cli, cli
    assert "about 1060 µm tall" in cli and not re.search(r"\bbox\b|\bbutton\b", cli), cli
    assert C.cli_text(cli) == cli                                           # said once, however often converted
    assert C.cli_suggestions(["the Solid / max infill intent", "a larger size (about 580 µm tall)"]) == \
        ["the Solid / max infill intent (--intent solid)", "a larger size, about 580 µm tall (--height 580)"]


def test_cli_optimize_prints_and_writes_the_flags(tmp_path, monkeypatch, capsys):
    from ajslice.cli import main
    why = ("No redesign keeps its design elements at this size. What could work: a larger size (about 580 µm tall), "
           "the Preserve design intent or " + C.UNLIMITED_APP + ".")
    sug = ["a larger size (about 580 µm tall)", "the Preserve design intent", C.UNLIMITED_APP]

    def fake_optimize(mesh, prof, **kw):
        return C.Candidates([], diagnosis=None, original={"fail_layers": 3}, notes=[why, "Solid support: stopped — "
                            "over its time budget (240 s of CPU); " + C.REMOVAL_APP], why=why, suggestions=sug)
    monkeypatch.setattr(C, "optimize", fake_optimize)
    rc = main(["optimize", str(OPT_SYN / "SYNTH_mushroom.stl"), "--intent", "solid", "--preset", "300", "--crit", "40",
               "--layer", "2", "--droplet", "30", "--out", str(tmp_path / "o")])
    assert rc == 1
    err = capsys.readouterr().err
    line = next(t for t in err.splitlines() if t.startswith("no candidate: "))
    assert "--height 580" in line and "--intent preserve" in line and "--no-time-limit" in line, line
    assert not re.search(r"\bbox\b|\bbutton\b", err), err
    summ = json.loads((tmp_path / "o" / "optimize_summary.json").read_text(encoding="utf-8"))
    assert summ["suggestions"] == ["a larger size, about 580 µm tall (--height 580)",
                                   "the Preserve design intent (--intent preserve)",
                                   "running it without the time limit (--no-time-limit)"], summ["suggestions"]
    assert not any(re.search(r"\bbox\b|\bbutton\b", n) for n in summ["notes"]), summ["notes"]
    assert summ["why"] == C.cli_text(why)


# --------------------------------------------------------------------------- #
# 3 — the command line gives optimize() what the app's worker gives it (QA3 defect 3)
# --------------------------------------------------------------------------- #
def _mesh_sha(m) -> str:
    v = np.ascontiguousarray(np.asarray(m.vertices, dtype=np.float64))
    f = np.ascontiguousarray(np.asarray(m.faces, dtype=np.int64))
    return hashlib.sha256(v.tobytes() + f.tobytes()).hexdigest()


def test_the_cli_passes_optimize_what_the_app_passes(tmp_path, monkeypatch):
    import types
    from ajslice.cli import main
    from ajslice.gui.stl_panel import load_model
    from ajslice.optimize import worker as W
    stl = OPT_SYN / "SYNTH_room_window_door.stl"
    seen: dict = {}

    def capture(tag):
        def fake(mesh, prof, *, intent, target_height_mm=0.5, max_width_mm=8.0, allow_removal=False, progress=None,
                 cancel=None, max_candidates=3, name=None, operators=None, chain_budget_s="auto", other_outcome=None):
            kw = dict(intent=intent, target_height_mm=target_height_mm, max_width_mm=max_width_mm,
                      allow_removal=allow_removal, max_candidates=max_candidates, name=name,
                      chain_budget_s=chain_budget_s, other_outcome=other_outcome)
            seen[tag] = (_mesh_sha(mesh), prof, kw)
            return C.Candidates([], why="test", suggestions=[])
        return fake
    monkeypatch.setattr(W, "envelope_reasons", lambda *a, **k: None)      # (the app's no-candidate page only)
    monkeypatch.setattr(C, "optimize", capture("cli"))
    main(["optimize", str(stl), "--intent", "preserve", "--height", "340", "--preset", "300", "--crit", "40", "--layer",
          "2", "--droplet", "30", "--out", str(tmp_path / "o")])
    # the app: the model card's loader, the sheet's parameters (max width 8000 µm), the model's file name as the stem
    model = load_model(str(stl))
    prm = dict(intent="preserve", target_height_mm=0.34, max_width_mm=8.0, allow_removal=False)
    fakeC = types.SimpleNamespace(optimize=capture("app"), diagnose=C.diagnose)
    W.run_task(fakeC, model.mesh, mike(), prm, Path(model.disp).stem)
    (sha_c, prof_c, kw_c), (sha_a, prof_a, kw_a) = seen["cli"], seen["app"]
    assert sha_c == sha_a                                                   # the same mesh, as loaded
    assert kw_c["target_height_mm"] == pytest.approx(kw_a["target_height_mm"])
    kw_c.pop("target_height_mm"), kw_a.pop("target_height_mm")
    assert kw_c == kw_a and kw_c["name"] == "SYNTH_room_window_door", (kw_c, kw_a)    # (the stem, as the app)
    for f in ("droplet_um", "layer_height_um", "critical_angle_deg", "min_trace_um", "line_width_mm"):
        assert getattr(prof_c, f) == pytest.approx(getattr(prof_a, f)), f


# --------------------------------------------------------------------------- #
# 4 — the socket: narrower with its numbers; the clear version's layers as a range (QA3 defects 8, 10)
# --------------------------------------------------------------------------- #
def _socket(n: int = 20) -> EL.Element:
    hole = box(-0.14, -0.14, 0.14, 0.14)
    room = {k: hole for k in range(n)}
    return EL.Element(kind="hole", k0=0, k1=n - 1, regions=dict(room), width_mm=0.28, where_mm=(-1e-7, -2e-7),
                      roofed=True, hollow="space", facts={"socket": True}, room=room)


def test_a_socket_its_walls_narrow_is_said_narrower_with_before_and_after():
    e = _socket()
    block = box(-0.3, -0.3, 0.3, 0.3)
    col = Point(0, 0).buffer(0.02)
    grown = [shapely.union_all([block.difference(box(-0.09, -0.09, 0.09, 0.09)), col]) for _ in range(20)]
    clear = [shapely.union_all([block.difference(box(-0.14, -0.14, 0.14, 0.14)), col]) for _ in range(20)]
    m = EL.socket_mouth_um(e, grown)
    assert m == {"k": 0, "k0": 0, "before_um": 280.0, "after_um": 180.0}, m   # the column in it does not count
    assert EL.socket_mouth_um(e, clear)["after_um"] == 280.0 and not EL.mouth_narrower(EL.socket_mouth_um(e, clear))
    from ajslice.gui.optimizer import _el_words
    j = {"socket": True, "share_print": 0.32, "share_original_print": 0.61, "mouth_um": m,
         "clear_runs": [[1, 30], [34, 65]], "roof_layer": 75, "clear_layer": 1}
    t = _el_words("supported", [j])
    assert t == ("a column stands in it and its walls grow inward, 280 → 180 µm across at its mouth (layer 0); 32 % "
                 "open in print (61 % before) — it no longer takes a pin; without the column its pointed roof, closing "
                 "over layer 75, would not print: the clear version fails at layers 1–65"), t
    j2 = dict(j, mouth_um=EL.socket_mouth_um(e, clear), share_print=0.72, share_original_print=1.0)
    assert _el_words("supported", [j2]).startswith("a column stands in it (72 % open in print, 100 % before) — it no "
                                                   "longer takes a pin; without the column its pointed roof")
    assert "280 → 180 µm across" in _el_words("narrower", [j]) and "280 → 180 µm" in _el_words("clear", [j])


# --------------------------------------------------------------------------- #
# 5 — the GUI: every key on the shortcuts sheet; Use this design (QA3 defect 9)
# --------------------------------------------------------------------------- #
def test_the_shortcuts_sheet_lists_every_key_the_window_binds(win):
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QLabel
    win.open_shortcuts()
    pump(0.3)
    sk = win._shortcuts_sheet
    shown = {x.text() for x in sk.findChildren(QLabel)}
    alias = {"Ctrl+Return": "Ctrl+Enter"}
    bound = {alias.get(s.toString(), s.toString()) for a in win.findChildren(QAction) for s in a.shortcuts()
             if s.toString()}
    assert {"Ctrl+Z", "Ctrl+Y", "Ctrl+Shift+O", "Ctrl+S", "Ctrl+Alt+O", "Ctrl+/", "F1"} <= bound, bound
    missing = sorted(k for k in bound if k not in shown)
    assert not missing, missing


def test_use_this_design_says_nothing_is_written_until_export(qapp):
    from ajslice.gui.optimizer import CandidatePane
    pane = CandidatePane("A · test", candidate=link_pair_candidate(mike()), gl=False)
    tip = pane.use.toolTip()
    pane.deleteLater()
    assert "nothing is written until Export" in tip and not re.search(r"folder you choose|Save it as a NEW", tip), tip


# --------------------------------------------------------------------------- #
# 6 — the wording (QA3 defect 10, QA2 defect 13)
# --------------------------------------------------------------------------- #
def test_the_room_has_one_name_and_no_coordinate_says_minus_zero():
    room = EL.Element(kind="hole", k0=5, k1=9, regions={}, width_mm=0.152, where_mm=(-1e-7, 2.6e-2), roofed=True,
                      hollow="space", room={k: box(0, 0, 0.1, 0.1) for k in range(5, 10)})
    assert room.label() == "the room under a roof near (0, 26) µm at layers 5–9 (152 µm across)", room.label()
    rep = OpReport(op="support_spaces", params={"spaces": 1, "columns": 1, "sockets_clear": 0, "sockets_column": 0})
    assert C.quiet_name_bits([rep]) == ["room kept open"]
    assert P.honest_text("Bore near (-58, -0) µm, layers 224–289") == "Bore near (-58, 0) µm, layers 224–289"
    assert P.honest_text("a jut at (−0, 12) µm; −0.5 µm") == "a jut at (0, 12) µm; −0.5 µm"


def test_a_bore_wide_enough_says_so_and_has_no_minus_zero():
    prof = mike()
    h = float(prof.layer_height_mm)
    c = (-0.058, -4e-7)
    hole = Point(*c).buffer(0.020, quad_segs=32)
    sec = Point(*c).buffer(0.060, quad_segs=32).difference(hole)
    st = SectionStack(sections=[sec] * 10, z_mm=[(k + 0.5) * h for k in range(10)], layer_height_mm=h, name="bore")
    e = EL.Element(kind="bore", k0=0, k1=9, regions={k: hole for k in range(10)}, width_mm=0.040, where_mm=c,
                   host_d_mm=0.12)
    _new, rep = EL.widen_bores(st, prof, [e])
    assert rep is not None and rep.details[0].startswith("Bore near (-58, 0) µm, layers 0–9: 40 µm across (wide "
                                                         "enough), the column grown"), rep.details


def test_a_bore_printed_closed_before_is_opened_not_kept():
    from ajslice.gui.optimizer import _el_words
    j = {"kind": "bore", "status": "widened", "share_print": 0.73, "share_original_print": 0.0, "after_um": 36.2,
         "has_um": 36.2, "wall_um": 59.1}
    assert _el_words("widened", [j]) == "opened, its wall thickened to ≥ 59 µm, 73 % open in print (0 % before)"
    j2 = dict(j, share_original_print=0.6, share_print=0.7)
    assert _el_words("widened", [j2]).startswith("kept, its wall thickened")


def test_recesses_in_the_bottom_are_under_no_ceiling():
    bottom = [{"k0": 0, "k1": 1, "depth_um": 4.0} for _ in range(7)]
    t = EL.recess_line(bottom)
    assert t == "fills 7 shallow recesses in the bottom face (layers 0–1 ×7, 4 µm deep, like lettering cut into the " \
                "base): printed solid", t
    under = [{"k0": 30, "k1": 31, "depth_um": 4.0}]
    assert EL.recess_line(under).endswith("under a flat ceiling")


def test_volume_kept_is_said_as_the_match_it_is():
    t = P.honest_text("Low-poly: links fused, 12,000 → 3,000 faces, volume kept 95%.")
    assert "volume kept" not in t and "volume match 95 % (IoU" in t, t


def test_the_exported_op_summaries_follow_the_panes_rule():
    c = link_pair_candidate(mike())
    c.ops = [OpReport(op="lattice_coarsen", summary="Free-form pattern kept: gaps opened to 161 µm, thin strokes drawn "
                                                    "at one line (8 → 8 openings)",
                      details=["Bore near (-58, -0) µm, layers 224–289: 36 → 36 µm across, the column grown by 5 µm",
                               "symmetry order 1 → 1"])]
    rec = C.candidate_record(c)
    op = rec["ops"][0]
    text = json.dumps(op, ensure_ascii=False)
    assert "8 → 8" not in text and "36 → 36" not in text and "-0)" not in text and "1 → 1" not in text, text
    assert op["summary"].endswith("(8 openings, unchanged)"), op["summary"]
