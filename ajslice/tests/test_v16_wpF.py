"""
v1.6 — suggest turning the model (D8: Tartnik suggests turning the model; it never turns
it silently; the outside review's A1 / T09).

* `ajslice.orient`: the ways up (six axis flips + the hull's resting faces, merged), the cheap score, the confirming
  slice; deterministic and fast.
* Done when (ours, presets 300, 300-LFP, 300-NMC): the suggested pose of SYNTH_v160_bracket and SYNTH_v160_table has
  0 FAIL layers; SYNTH_v160_mug and SYNTH_v160_mushroom say "No better way up found" (or a pose with fewer FAIL
  layers). Two shapes made here (not the samples): a cap on a post (prints upside down) and a cube (already prints).
* CLI: `estimate` prints the one line, `slice --orient best` slices the turned model and says so in the summary and
  the .lsp header; `--orient as-loaded` (the default) is the as-loaded slice, byte for byte.
* App: the Size step's line and *Turn it*; nothing changes until it is clicked; the turn is one undo step; Slice slices
  the turned model.

SYNTHETIC fixtures only (fixtures/synthetic_v160, or built here). Every number is ours.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
import trimesh

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ajslice import orient as O  # noqa: E402
from ajslice.model import ProcessProfile  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
FX = REPO / "fixtures" / "synthetic_v160"
PRESETS = ("300", "300-LFP", "300-NMC")
P300 = ["--nozzle", "300", "--crit", "40", "--layer", "2", "--droplet", "30"]


def _prof(name: str) -> ProcessProfile:
    if name == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle(name)


def _fx(name: str):
    return trimesh.load(FX / f"SYNTH_v160_{name}.stl", force="mesh")


def _scale(mesh, height_um: float) -> float:
    return height_um / 1000.0 / float(mesh.extents[2])


def _cap_on_post():
    """SYNTHETIC: a 20 × 20 × 2 cap on a 4 × 4 × 10 post (a flat ceiling all round) — upside down it prints."""
    post = trimesh.creation.box([4.0, 4.0, 10.0])
    post.apply_translation([0, 0, 5.0])
    cap = trimesh.creation.box([20.0, 20.0, 2.0])
    cap.apply_translation([0, 0, 11.0])
    return trimesh.boolean.union([post, cap], engine="manifold")


def _cube():
    """SYNTHETIC: a cube — prints as loaded, no other way up is better."""
    c = trimesh.creation.box([10.0, 10.0, 10.0])
    c.apply_translation([0, 0, 5.0])
    return c


# --------------------------------------------------------------------------- #
# the ways up
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("down,text", [((0, 1, 0), "turned 90° about X (+Y side down)"),
                                       ((0, -1, 0), "turned 90° about X (−Y side down)"),
                                       ((1, 0, 0), "turned 90° about Y (+X side down)"),
                                       ((0, 0, 1), "turned upside down (180° about X)"),
                                       ((0, 0, -1), "as loaded")])
def test_a_pose_turns_its_named_side_down(down, text):
    p = O.Pose(down)
    assert p.text() == text
    r = p.matrix()[:3, :3]
    assert np.allclose(r @ p.d, [0, 0, -1]) and np.isclose(np.linalg.det(r), 1.0)
    m = p.apply(_cube())
    assert np.allclose(m.extents, [10, 10, 10]) and m is not None


def test_the_ways_up_are_the_six_flips_and_the_resting_faces_merged():
    cube = _cube()
    poses, notes = O.candidate_poses(cube)
    assert [p.text() for p in poses] == [p.text() for p in O.AXIS_FLIPS] and not notes   # a box: faces = flips
    wedge = trimesh.creation.extrude_polygon(__import__("shapely.geometry", fromlist=["Polygon"]).Polygon(
        [(0, 0), (10, 0), (0, 4)]), 3.0)                                                  # SYNTHETIC: a ramp
    poses, _ = O.candidate_poses(wedge)
    assert any(p.source == "resting face" for p in poses)                                 # its sloped face
    again, _ = O.candidate_poses(wedge)
    assert [p.down for p in poses] == [p.down for p in again]                             # deterministic


def test_the_resting_faces_are_capped_and_cheap_on_a_round_hull():
    ball = trimesh.creation.icosphere(subdivisions=6, radius=10.0)                        # 81,920 faces
    t0 = time.perf_counter()
    poses, _ = O.candidate_poses(ball)
    sc = O.score_poses(ball, _prof("300"), _scale(ball, 300.0), poses)
    dt = time.perf_counter() - t0
    assert len(poses) <= 6 + O.STABLE_POSES_MAX and len(sc) == len(poses)
    assert dt < 5.0, f"{dt:.2f} s (ours)"                                                 # "a few seconds" at most


def test_scoring_a_500_layer_model_takes_well_under_a_few_seconds():
    """Stop condition of the brief: a 500-layer model (the vase at 1,000 µm, preset 300) scores before its one
    confirming slice in under a few seconds (ours)."""
    vase = _fx("vase")
    s = _scale(vase, 1000.0)
    t0 = time.perf_counter()
    sc = O.score_poses(vase, _prof("300"), s)
    dt = time.perf_counter() - t0
    assert sc[0].n_layers == 500 and dt < 3.0, (sc[0].n_layers, f"{dt:.2f} s")


# --------------------------------------------------------------------------- #
# done when (ours, three presets)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("name", ["bracket", "table"])
def test_the_bracket_and_the_table_turned_print_with_no_fail_layer(name, preset):
    m = _fx(name)
    sug = O.suggest(m, _prof(preset), scale=_scale(m, 300.0))
    assert sug.as_loaded is not None and sug.as_loaded.fail > 0                           # as loaded fails
    assert sug.best is not None and sug.best.fail == 0, sug.as_dict()
    assert not sug.best.pose.is_as_loaded() and sug.line().startswith("Turned ")
    assert f"0 of {sug.best.n_layers} layers fail (now {sug.as_loaded.fail})" in sug.line()


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("name,height", [("mug", 400.0), ("mushroom", 300.0)])
def test_the_mug_and_the_mushroom_find_no_better_way_up(name, height, preset):
    m = _fx(name)
    sug = O.suggest(m, _prof(preset), scale=_scale(m, height))
    if sug.best is None:
        assert sug.line() == "No better way up found" and sug.reason
    else:                                                       # allowed: a pose with fewer FAIL layers, said why
        assert sug.best.fail < sug.as_loaded.fail, sug.as_dict()


@pytest.mark.parametrize("preset", PRESETS)
def test_a_cap_on_a_post_prints_upside_down(preset):
    m = _cap_on_post()
    sug = O.suggest(m, _prof(preset), scale=_scale(m, 200.0))
    assert sug.best is not None and sug.best.fail == 0 and sug.best.pose.text().startswith("turned upside down")


@pytest.mark.parametrize("preset", PRESETS)
def test_a_cube_is_never_sliced_to_find_no_better_way(preset):
    calls = []

    def fn(pose):
        calls.append(pose)
        raise AssertionError("no slice expected")
    m = _cube()
    sug = O.suggest(m, _prof(preset), scale=_scale(m, 100.0), slice_fn=fn)
    assert sug.best is None and not calls and sug.line() == "No better way up found"


def test_the_suggestion_is_deterministic():
    m = _fx("bracket")
    a = O.suggest(m, _prof("300"), scale=_scale(m, 300.0)).as_dict()
    b = O.suggest(m, _prof("300"), scale=_scale(m, 300.0)).as_dict()
    for d in (a, b):
        d.pop("scoring_seconds"), d.pop("slicing_seconds")
    assert a == b and a["suggested"]["text"] == "turned 90° about X (+Y side down)"


def test_too_big_to_slice_gives_the_score_only():
    m = _fx("bracket")
    sug = O.suggest(m, _prof("300"), scale=_scale(m, 300.0), confirm=False, not_confirmed_reason="too big")
    assert sug.best is None and sug.unconfirmed is not None and sug.as_loaded is None and "not checked" in sug.line()


def test_the_new_values_are_in_the_assumptions_registry():
    from ajslice.assumptions import find
    for nm in ("STABLE_POSES_MAX", "SURFACE_MARGIN_DROPS"):
        a = find(nm, "ajslice.orient")
        assert a is not None and a.value() == getattr(O, nm) and "[ASSUMED]" in a.source


# --------------------------------------------------------------------------- #
# the pipeline: the pose passes through, the as-loaded path does not change
# --------------------------------------------------------------------------- #
def test_slice_stl_turns_only_when_given_a_pose():
    from ajslice.pipeline import slice_stl
    p, f = _prof("300"), FX / "SYNTH_v160_bracket.stl"
    s = _scale(_fx("bracket"), 300.0)
    turned = slice_stl(f, p, scale=s, pose=O.Pose((0, 1, 0)), workers=1)
    assert len(turned.plan.layers) == 30 and turned.layer_status_counts().get("fail", 0) == 0
    line = O.header_line(O.Pose((0, 1, 0)))
    assert turned.notes[-1] == line and line in turned.plan.extra_header and "unchanged" in line
    plain = slice_stl(f, p, scale=s, workers=1)
    assert len(plain.plan.layers) == 150 and not any("orientation" in ln for ln in plain.plan.extra_header)


# --------------------------------------------------------------------------- #
# the CLI
# --------------------------------------------------------------------------- #
@pytest.fixture
def cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_estimate_prints_the_one_line(cwd, capsys):
    from ajslice.cli import main
    br = FX / "SYNTH_v160_bracket.stl"
    assert main(["estimate", str(br), "--height", "300", *P300, "--json"]) == 0
    out = capsys.readouterr().out
    assert "Turned 90° about X (+Y side down): 0 of 30 layers fail (now 1) (ours) — --orient best" in out
    assert "| predicted features n/a" in out.splitlines()[-1]                     # the last line stays the last
    d = json.loads(out[out.index("{"):out.rindex("}") + 1])
    assert d["orient"]["suggested"]["text"] == "turned 90° about X (+Y side down)" and d["orient"]["confirmed_by_slice"]
    assert list(cwd.iterdir()) == []                                               # nothing written
    cube = cwd / "cube.stl"
    _cube().export(cube)
    assert main(["estimate", str(cube), "--height", "100", *P300]) == 0
    out = capsys.readouterr().out
    assert "No better way up found" in out.splitlines()
    assert main(["estimate", str(br), "--height", "300", *P300, "--orient", "best"]) == 0
    out = capsys.readouterr().out
    assert "estimate turned 90° about X (+Y side down): 30 layers, height 60.0 µm" in out


def test_slice_orient_best_writes_the_turned_model_and_says_so(cwd, capsys):
    from ajslice.cli import main
    br = FX / "SYNTH_v160_bracket.stl"
    assert main(["slice", str(br), "--height", "300", *P300, "--orient", "best", "--summary-json", "--out", "b"]) == 0
    out = capsys.readouterr().out
    assert "orientation: turned 90° about X (+Y side down) before slicing — 0 of 30 layers fail (now 1) (ours)" in out
    s = json.loads((cwd / "b" / "SYNTH_v160_bracket_summary.json").read_text(encoding="utf-8"))
    assert s["layers"] == 30 and s["layer_status_counts"].get("fail", 0) == 0
    assert any(n.startswith("orientation: turned 90° about X") for n in s["notes"])
    assert s["estimate"]["orient"]["suggested"]["text"] == "turned 90° about X (+Y side down)"
    lsp = (cwd / "b" / "SYNTH_v160_bracket.lsp").read_text(encoding="ascii", errors="replace")
    assert "orientation: turned 90" in lsp and "about X (+Y side down) before slicing" in lsp


def test_as_loaded_is_the_default_and_byte_identical(cwd, capsys):
    from ajslice.cli import main
    br = FX / "SYNTH_v160_bracket.stl"
    assert main(["slice", str(br), "--height", "300", *P300, "--out", "a"]) == 1             # 1 FAIL layer as loaded
    assert main(["slice", str(br), "--height", "300", *P300, "--orient", "as-loaded", "--out", "b"]) == 1
    a = (cwd / "a" / "SYNTH_v160_bracket.lsp").read_bytes()
    assert a == (cwd / "b" / "SYNTH_v160_bracket.lsp").read_bytes() and b"orientation" not in a


def test_orient_best_with_nothing_better_slices_as_loaded_and_says_so(cwd, capsys):
    from ajslice.cli import main
    cube = cwd / "cube.stl"
    _cube().export(cube)
    assert main(["slice", str(cube), "--height", "100", *P300, "--orient", "best", "--out", "c"]) == 0
    out = capsys.readouterr().out
    assert "orientation: no better way up found — sliced as loaded" in out
    assert "orientation: as loaded, no better way up found (ours)" in (cwd / "c" / "cube.lsp").read_text(
        encoding="ascii", errors="replace")


def test_orient_best_refuses_a_separately_scaled_height(cwd, capsys):
    from ajslice.cli import main
    br = FX / "SYNTH_v160_bracket.stl"
    assert main(["slice", str(br), *P300, "--orient", "best", "--max-height", "300", "--max-width", "400",
                 "--separate-height", "--out", "x"]) == 2
    assert "--separate-height" in capsys.readouterr().err and not (cwd / "x").exists()


# --------------------------------------------------------------------------- #
# the app: one line, *Turn it*, one undo step
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_the_lines_are_one_short_line_with_est(qapp):
    from ajslice.gui import stl_panel as SP
    long = O.Pose((0.07, -1.0, 0.33), "resting face")
    a = O.Checked(O.AS_LOADED, 1234, 13, 40)
    for pose in (long, O.Pose((0, 1, 0)), O.Pose((0, 0, 1))):
        for b in (O.Checked(pose, 1234, 12, 9), O.Checked(pose, 1234, 13, 9)):
            sug = O.OrientSuggestion(scores=[], ranked=[], as_loaded=a, best=b)
            kind, text = SP.orient_line(sug)
            assert len(text) <= 100 and text.endswith("(est.)") and "(ours)" not in text, text
        sc = O.PoseScore(pose, 1, 99, 50.0, 0.0, 0.0, 1.0, 1.0)
        kind, text = SP.orient_line(O.OrientSuggestion(scores=[sc], ranked=[sc], unconfirmed=sc, reason="big"))
        assert len(text) <= 100 and "(est., not sliced)" in text
    assert SP.orient_line(O.OrientSuggestion(scores=[], ranked=[]))[1] == "No better way up found."


def test_a_turned_model_is_held_in_memory_and_turns_back(qapp):
    from ajslice.gui import stl_panel as SP
    base = SP.load_model(str(FX / "SYNTH_v160_bracket.stl"))
    t = SP.turned_model(base, O.Pose((0, 1, 0)))
    assert t.sha != base.sha and not Path(t.path).exists() and t.source_path == base.path and t.file_model is base
    assert np.allclose(t.info.extents_mm, [20, 20, 4]) and np.allclose(base.mesh.extents, [20, 4, 20])
    assert SP.model_file_line(t)[0] == "SYNTH_v160_bracket.stl  ·  turned 90° about X (+Y side down)"
    back = SP.turned_model(t, O.Pose((0, -1, 0)))                 # the inverse turn: the file's own model again
    assert back is base
    again = SP.turned_model(t, O.Pose((0, 0, 1)))                 # composed from the file: +Y up now
    assert again.pose.text() == "turned 90° about X (−Y side down)" and again.file_model is base


def _window(tmp: Path):
    from PySide6.QtCore import QSettings
    from ajslice.gui.window import MainWindow, Prefs
    os.environ["AJSLICE_LIBRARY"] = str(tmp / "lib")
    prefs = Prefs(QSettings(str(tmp / "prefs.ini"), QSettings.Format.IniFormat))
    win = MainWindow(theme="dark", library=str(tmp / "lib"), prefs=prefs)
    win.resize(1600, 1000)
    win.show()
    return win


def test_the_size_step_suggests_and_turns_only_on_the_click(qapp, tmp_path):
    from ajslice.gui import demo as D
    win = _window(tmp_path)
    try:
        D.load(win, FX / "SYNTH_v160_bracket.stl")
        card = win.model_card
        card.height.setValue(300.0)
        card._typed("height")
        D.settle(win)
        assert card.wait_orientation(120)
        D.pump(0.2)
        sha0 = win.model.sha
        assert card.orient_row.isVisible() and card.turn_btn.isVisible()
        # v1.6.0 (UI review UI-17): the line says the height the turn gives (the scale stays)
        assert card.orient_line.text() == "Turned 90° about X (+Y side down): 0 of 30 layers fail (now 1), 60 µm tall " \
                                          "(est.)"
        assert "(ours)" not in card.orient_line.toolTip()
        assert win.model.sha == sha0 and win.model.pose is None and card.height.value() == 300.0   # nothing changed
        card.turn_btn.click()
        D.settle(win)
        assert win.model.pose is not None and win.model.sha != sha0 and card.height.value() == 60.0
        assert "turned 90° about X" in card.file_line.text()
        assert win.undo.stack.undo_text().startswith("Turn 90° about X")
        D.slice_now(win)
        assert win.ps is not None and win.ps.plan.n_layers == 30, getattr(win, "_job_msg", None)
        assert any(ln.startswith("orientation: turned 90° about X") for ln in win.ps.plan.extra_header)
        assert card.wait_orientation(120)
        D.pump(0.2)
        assert card.orient_line.text() == "No better way up found." and not card.turn_btn.isVisible()
        win.do_undo()
        D.settle(win)
        assert win.model.sha == sha0 and win.model.pose is None and card.height.value() == 300.0
        win.do_redo()
        D.settle(win)
        assert win.model.pose is not None and card.height.value() == 60.0
    finally:
        win.dialogs.ask = lambda *a, **k: "discard"
        if win.job is not None and win.job.running:
            win.job.cancel()
        win.close()
