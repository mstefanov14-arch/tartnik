"""1.9 (C1, C4): the multi-material tool takes the window's model; a material map kept with the project.

* C4 — the material map (`ajslice.material_map`, Qt-free): bodies as the command line numbers them, labels, groups
  (name, ink, colour, bodies), Z bands, a default ink; it compiles to the text `ajslice multi` takes.
* C4 — in the window: a click in the model view is a ray from the view's camera, cast against the model's triangles in
  Python (`gui.pick`, no GL context), and selects the body under it (highlighted); the Materials panel labels it, puts
  it in a group and gives the group an ink; each edit is one undo step; the map is saved in the project and restored;
  the multi-material sheet reads it and writes the command line's files for the same text.
* C1 — a turned, an embedded and a never-saved model open in the sheet without Browse.

Geometry: the synthetic multi-body fixture SYNTH_mm_bar_posts (a bar across two posts); inks of presets 300 and
300-LFP.  The values below are test inputs, not process values.  One test reads the maintainer's manta and skips unless
AJSLICE_TEST_MODELS names its folder."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import os
import shlex
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from ajslice import cli
from ajslice import material_map as MMAP
from ajslice.material_map import BodyFacts, MapError, MaterialMap

REPO = Path(__file__).resolve().parents[2]
BARS = REPO / "fixtures" / "synthetic_mm" / "SYNTH_mm_bar_posts.stl"
TYPED = {"critical_angle_deg": 47.5, "arc_diameter_um": 28.0, "layer_height_um": 2.5}     # test inputs
FLAGS = (("critical_angle_deg", "--crit"), ("arc_diameter_um", "--arc-diameter"), ("layer_height_um", "--layer"))
TOP = dict(center=(0.0, 0.0, 40.0), distance=900.0, elevation=90.0, azimuth=-90.0, fov=30.0, width=800, height=600,
           zscale=1.0)


def _flags(values: dict) -> list[str]:
    from ajslice.services.multimat import _num_text
    return [x for k, f in FLAGS if k in values for x in (f, _num_text(values[k]))]


def _facts():
    return [BodyFacts(1, 12, True, False, (0.0, 60.0)), BodyFacts(2, 12, True, False, (0.0, 60.0)),
            BodyFacts(3, 12, True, False, (60.0, 80.0)), BodyFacts(4, 2, True, True, (0.0, 0.0))]


# --------------------------------------------------------------------------------------------- the map (Qt-free)
@pytest.mark.tier0
def test_the_map_api():
    m = MaterialMap()
    assert m.is_empty() and m.body_map_text() == "" and m.segments_text() == "" and m.ink_at_z(5) is None
    m.set_bodies(_facts(), "sha-a")
    assert m.offered() == [1, 2, 3] and m.empty_shells() == [4] and m.label_of(2) == "Body 2"
    m.set_label(3, " bar ")
    assert m.label_of(3) == "bar" and not m.is_empty()
    posts = m.add_group("Posts", "300")
    m.assign(1, "Posts")
    m.assign(2, "Posts")
    g2 = m.add_group()                                       # a name and a colour of its own
    assert g2.name == "Group 2" and g2.colour != posts.colour and g2.ink is None
    m.assign(3, g2.name)
    assert m.ink_of_body(3) is None                          # no group ink, no default: no ink yet
    m.set_default_ink("300-LFP")
    assert m.ink_of_body(3) == "300-LFP" and m.ink_of_body(1) == "300" and m.ink_of_body(4) is None
    m.set_group_ink("Group 2", "300-LFP")
    assert m.body_map_text() == "1:300,2:300,3:300-LFP" and m.default_ink == "300-LFP"
    m.assign(3, "Posts")                                     # a body is in one group at most
    assert m.group_of(3).name == "Posts" and 3 not in m.group("Group 2").bodies
    m.assign(3, None)
    assert m.group_of(3) is None and m.body_map_text() == "1:300,2:300"
    assert m.colour_of_body(1) == posts.colour and m.colour_of_body(3) == m.colour_of_ink("300-LFP")
    m.rename_group("Group 2", "Bar")
    with pytest.raises(MapError):
        m.rename_group("Bar", "Posts")
    with pytest.raises(MapError):
        m.assign(4, "Posts")                                 # an empty shell takes no ink
    with pytest.raises(MapError):
        m.assign(9, "Posts")
    # Z bands: from the plate up; the split keeps the ink below
    m.split_at(60.0, "300")
    assert m.segments_text() == "300-LFP:60um,300:top"
    m.split_at(70.0, "300-LFP")
    assert m.segments_text() == "300-LFP:60um,300:10um,300-LFP:top"
    assert [b[:3] for b in m.bands_z(80.0)] == [(0.0, 60.0, "300-LFP"), (60.0, 70.0, "300"), (70.0, 80.0, "300-LFP")]
    assert m.ink_at_z(59.9) == "300-LFP" and m.ink_at_z(60.0) == "300" and m.ink_at_z(75) == "300-LFP"
    assert m.ink_of_layer(29, 2.0) == "300-LFP" and m.ink_of_layer(30, 2.0) == "300"
    assert m.colour_of_ink("300") == posts.colour            # a band shows its ink in the group's colour
    with pytest.raises(MapError):
        m.split_at(60.0, "300")
    with pytest.raises(MapError):
        m.set_z_bands([("300", None), ("300-LFP", None)])
    with pytest.raises(MapError):
        m.set_z_bands([("300", 50.0), ("300-LFP", 40.0)])
    # stored and read back; a map for other bodies says so
    d = m.to_dict()
    assert d["schema"] == MMAP.SCHEMA and MaterialMap.from_dict(d) == m
    assert MaterialMap.from_dict(None).is_empty()
    with pytest.raises(MapError):
        MaterialMap.from_dict({"schema": "other/9"})
    assert m.check_bodies(_facts()) is None
    assert "4 bodies" in m.check_bodies(_facts()[:3])
    changed = _facts()
    changed[1] = BodyFacts(2, 14)
    assert "Body 2" in m.check_bodies(changed)
    assert m.matches("sha-a") and not m.matches("sha-b")
    # bodies found again for the same model keep their labels; a group keeps only bodies that still exist
    m.set_bodies(_facts()[:3], "sha-a")
    assert m.label_of(3) == "bar" and m.offered() == [1, 2, 3]


@pytest.mark.tier0
def test_bodies_are_the_command_lines():
    """The map's bodies are `multi --list-bodies`' numbers (the same sort-out)."""
    (prepared, _note), bodies = MMAP.detect_bodies(BARS)
    facts = MMAP.facts_from_bodies(bodies)
    assert [f.number for f in facts] == [1, 2, 3] and all(f.closed and not f.empty for f in facts)
    assert [f.z_um for f in facts][2] == pytest.approx((60.0, 80.0), abs=1e-3)      # the bar on top is body 3


def test_the_camera_ray_is_the_views_matrix():
    """`pick.camera_mvp` is the matrix the 3D view draws with (pyqtgraph's orbit camera and the Z display scale, built
    with Qt's own matrices here), and the ray through a drawn point passes through it."""
    import math

    from PySide6 import QtGui

    from ajslice.gui import pick as P
    c, d, el, az, fov, w, h, zs = (10.0, -20.0, 30.0), 500.0, 25.0, -60.0, 30.0, 800, 600, 2.0
    tr = QtGui.QMatrix4x4()
    tr.translate(0, 0, -d)
    tr.rotate(el - 90, 1, 0, 0)
    tr.rotate(az + 90, 0, 0, -1)
    tr.translate(-c[0], -c[1], -c[2])
    tr.scale(1, 1, zs)
    near, far = d * 0.001, d * 1000.0
    r = near * math.tan(0.5 * math.radians(fov))
    pm = QtGui.QMatrix4x4()
    pm.frustum(-r, r, -r * h / w, r * h / w, near, far)
    qt = np.array((pm * tr).data(), dtype=float).reshape(4, 4).T
    mine = P.camera_mvp(c, d, el, az, fov, w, h, zs)
    assert np.allclose(mine, qt, rtol=1e-5, atol=1e-4 * np.abs(qt).max())
    for pt in ((33.0, -5.0, 12.0), (-80.0, 40.0, 70.0)):
        sx, sy = P.project(mine, w, h, pt)
        o, dvec = P.pixel_ray(mine, w, h, sx, sy)
        v = np.asarray(pt) - o
        assert np.linalg.norm(v - (v @ dvec) * dvec) < 1e-6 * d


# --------------------------------------------------------------------------------------------- in the window
@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    from ajslice.ui import jobs as J

    from .test_gui_app import _build_win, _close_win
    J.RESULTS.clear()
    w = _build_win(tmp_path, monkeypatch)
    w.settings.set_values(TYPED)                 # every ink at these values (preset 300 has no critical angle)
    yield w
    w.dialogs.ask = lambda *a, **k: "discard"
    _close_win(w)


def _open(w, path) -> None:
    from .test_gui_app import settle, wait
    w.open_model(str(path))
    assert wait(lambda: w.model is not None, 30)
    settle(w)
    assert wait(w.material_bodies_ready, 60)


def _pick_at(w, cam: dict, xyz) -> int:
    """Click where the display point `xyz` (µm) is drawn with camera `cam`."""
    from ajslice.gui import pick as P
    m = P.camera_mvp(cam["center"], cam["distance"], cam["elevation"], cam["azimuth"], cam["fov"], cam["width"],
                     cam["height"], cam["zscale"])
    sx, sy = P.project(m, cam["width"], cam["height"], xyz)
    return w.material_pick_at(sx, sy, cam)


def _make_map(w) -> None:
    """Pick, label, group and ink on the bar-and-posts model through the panel's own controls."""
    p = w.material_panel
    assert _pick_at(w, TOP, (50.0, -2.5, 80.0)) == 3          # from above, the bar hides the post under it
    assert w.material_selected() == 3 and w.material_showing()
    p.label_edit.setText("bar")
    p._label_done()
    p.group_combo.setCurrentIndex(p.group_combo.findData("\x00new"))
    p._group_chosen(0)
    p.group_name.setText("Bar")
    p._group_renamed()
    p.ink_combo.setCurrentIndex(p.ink_combo.findData("300-LFP"))
    p._ink_chosen(0)
    assert _pick_at(w, TOP, (50.0, -30.0, 60.0)) == 1          # a post's end beside the bar
    p.group_combo.setCurrentIndex(p.group_combo.findData("\x00new"))
    p._group_chosen(0)
    p.group_name.setText("Posts")
    p._group_renamed()
    p.ink_combo.setCurrentIndex(p.ink_combo.findData("300"))
    p._ink_chosen(0)
    assert _pick_at(w, TOP, (-50.0, 30.0, 60.0)) == 2
    p.group_combo.setCurrentIndex(p.group_combo.findData("Posts"))
    p._group_chosen(0)


def test_the_panel_is_folded_until_the_map_holds_something(win):
    """The default inspector stays critical-only: the Materials panel shows its title and a Show button; it opens
    with the button, when a body is picked, and stays open once the map holds something the user set."""
    w = win
    _open(w, BARS)
    p = w.material_panel
    assert p.isVisible() and p.title.isVisible() and not p.content.isVisibleTo(p) and p.fold_btn.text() == "Show"
    assert "3 bodies" in p.fold_btn.toolTip()                 # (the status line, one hover away)
    p.fold_btn.click()
    assert p.content.isVisibleTo(p) and p.fold_btn.text() == "Hide"
    p.fold_btn.click()
    assert not p.content.isVisibleTo(p)
    assert _pick_at(w, TOP, (50.0, -2.5, 80.0)) == 3          # a body picked: it opens to show it
    assert p.content.isVisibleTo(p)
    w.material_select(None)                                  # nothing selected, nothing set: folded again
    assert not p.content.isVisibleTo(p)
    w.material_edit("Label", lambda m: m.set_label(3, "bar"))
    assert w.material_map.label_of(3) == "bar" and p.content.isVisibleTo(p)


def test_pick_group_label_ink_undo_and_the_project(win, tmp_path):
    from .test_gui_app import settle, wait
    w = win
    _open(w, BARS)
    assert w.material_panel.isVisible() and w.material_map.offered() == [1, 2, 3]
    assert "3 bodies" in w.material_panel.status.text()
    assert _pick_at(w, TOP, (500.0, 500.0, 0.0)) is None and w.material_selected() is None   # a miss: none
    steps = len(w.undo.stack.done)
    _make_map(w)
    mm = w.material_map
    assert mm.body_map_text() == "1:300,2:300,3:300-LFP" and mm.label_of(3) == "bar"
    assert [g.name for g in mm.groups] == ["Bar", "Posts"] and mm.group("Posts").bodies == [1, 2]
    assert len(w.undo.stack.done) - steps == 8 and w.undo.stack.undo_text().endswith("Body 2 → Posts")
    # the selected body is highlighted, the groups in their colours (the model view's faces)
    from ajslice.gui import tokens as T
    from ajslice.gui.viewdata import view_colors
    fc, fb = w.ws.md.face_rgba, w._c4_bodies["face_body"]
    hi = np.array(T.rgbaf(view_colors(w.theme)["measure"], 1.0), dtype=np.float32)
    assert fc is not None and np.allclose(fc[fb == 2], hi) and not np.allclose(fc[fb == 1], hi)
    assert np.allclose(fc[fb == 3], T.rgbaf(mm.group("Bar").colour, 1.0))
    assert any("selected: Body 2" in e[2] for e in w.ws.md.legend)
    # undo / redo cover the map
    w.do_undo()
    assert w.material_map.group_of(2) is None and w.material_map.body_map_text() == "1:300,3:300-LFP"
    w.do_redo()
    assert w.material_map.body_map_text() == "1:300,2:300,3:300-LFP"
    # saved in the project, restored with it (another model in between starts an empty map)
    assert w.save_project_as()
    proj = w.project_path
    import json
    import zipfile
    with zipfile.ZipFile(proj) as z:
        data = json.loads(z.read("project.json"))
    assert data["materials"]["groups"][0]["name"] == "Bar"
    _open(w, REPO / "fixtures" / "synthetic_mm" / "SYNTH_mm_gap.stl")
    assert w.material_map.is_empty() and w.material_map.offered() == [1, 2]
    w.open_project(proj)
    assert wait(lambda: w.model is not None and w.model.disp == BARS.name and not w._g3_loading, 60)
    settle(w)
    assert wait(w.material_bodies_ready, 60)
    mm = w.material_map
    assert mm.body_map_text() == "1:300,2:300,3:300-LFP" and mm.label_of(3) == "bar" and mm.matches(w.model.sha)
    assert [g.name for g in mm.groups] == ["Bar", "Posts"]


def _cli_files(tmp_path: Path, args: list[str], name: str) -> Path:
    out = tmp_path / f"cli_{name}"
    rc = cli.main(["multi", *args, "--name", name, "--out", str(out), "--workers", "1"])
    assert rc in (0, 1)
    return out


def _same_files(sheet_dir: Path, cli_dir: Path) -> list[str]:
    mine = sorted(p.name for p in sheet_dir.iterdir())
    theirs = sorted(p.name for p in cli_dir.iterdir() if not p.name.endswith(".provenance.json"))
    assert mine and mine == theirs
    for n in mine:
        assert (sheet_dir / n).read_bytes() == (cli_dir / n).read_bytes(), n
    return mine


def _slice(sheet, name: str) -> None:
    sheet.name_edit.setText(name)
    sheet._update_cli_command()
    sheet._outcome = None
    sheet.start_slice()
    assert sheet.wait_idle(timeout_s=120.0) and sheet._outcome is not None, sheet.run_banner._text.text()


def _cli_args(sheet, stl: Path) -> list[str]:
    """The sheet's own command line (Copy CLI), with the file it read named by its full path."""
    args = shlex.split(sheet.cli_edit.text())[3:]
    return [str(stl), *args[: args.index("--name")], *args[args.index("--name") + 2:]]


def test_the_sheet_reads_the_map_and_writes_the_command_lines_files(win, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    w = win
    _open(w, BARS)
    _make_map(w)
    w.material_edit("Default ink", lambda m: m.set_default_ink("300"))
    sheet = w.open_multi()
    assert sheet.wait_idle(60.0)
    assert sheet.current_mode() == "body" and sheet.reading_window_model() and sheet.map_lbl.isVisible()
    assert sheet._collect_body_inputs()[:2] == ("1:300,2:300,3:300-LFP", "300")
    _slice(sheet, "MB")
    sheet.export_folder(tmp_path / "sheet_b")
    args = _cli_args(sheet, BARS)
    assert args[1:5] == ["--bodies", "1:300,2:300,3:300-LFP", "--default", "300"] and " ".join(_flags(TYPED)) in \
        " ".join(args)
    _same_files(tmp_path / "sheet_b", _cli_files(tmp_path, args, "MB"))
    # by height: the map's Z bands are the segments
    sheet.close_sheet()
    w.material_edit("Split", lambda m: (m.set_z_bands([("300", 40.0), ("300-LFP", None)]), m.set_method("height")))
    sheet = w.open_multi()
    assert sheet.current_mode() == "height" and sheet.segments_edit.text() == "300:40um,300-LFP:top"
    _slice(sheet, "MH")
    sheet.export_folder(tmp_path / "sheet_h")
    _same_files(tmp_path / "sheet_h", _cli_files(tmp_path, _cli_args(sheet, BARS), "MH"))
    sheet.close_sheet()


def test_turned_embedded_and_unsaved_models_open_in_the_sheet_without_browse(win, tmp_path, monkeypatch):
    """C1: the sheet reads the model the window holds, as it is on screen — no file asked for."""
    from ajslice.gui.project import load_model_bytes
    from ajslice.gui.stl_panel import memory_model, turned_model
    from ajslice.orient import Pose
    from ajslice.io.stl import load_mesh

    from .test_gui_app import settle, wait
    monkeypatch.chdir(tmp_path)
    w = win
    _open(w, BARS)
    opens = list(w.dialogs.opens)

    def sheet_reads(kind: str):
        sheet = w.open_multi()
        assert sheet.wait_idle(60.0) and wait(lambda: sheet._source is not None and sheet._source["kind"] == kind, 30)
        assert sheet.reading_window_model() and Path(sheet.stl_edit.text()).is_file()
        if sheet.current_mode() != "body":
            sheet.set_mode("body")
        sheet.inspect_bodies()
        assert sheet._bodies_info is not None and len([b for b in sheet._bodies_info.bodies if not b.empty]) == 3
        assert w.dialogs.opens == opens                       # Browse never asked
        return sheet

    w.material_edit("Label", lambda m: m.set_label(3, "bar"))
    # turned upside down: the window's mesh — the bar now lies on the plate and is body 1, the posts stand on it
    t = turned_model(w.model, Pose((0.0, 0.0, 1.0)))
    w.g3_design_step("Turn", lambda: w.g3_apply_design({"model": t, "ps": None, "size": None, "collapsed": False}))
    settle(w)
    # the map made for the model the other way up is not used for this one; a new map is one click (and one step)
    assert wait(w.material_bodies_ready, 60) and not w.material_map.matches(w.model.sha)
    assert w.material_status()[1] and w.material_panel.new_map_btn.isVisibleTo(w.material_panel)
    w.material_panel.new_map_btn.click()
    assert w.material_map.matches(w.model.sha) and w.material_map.is_empty() and w.material_map.offered() == [1, 2, 3]
    assert w.undo.stack.undo_text() == "New material map"
    sheet = sheet_reads("turned")
    got = load_mesh(sheet.stl_edit.text())
    assert np.allclose(got.bounds, t.mesh.bounds, atol=1e-6) and "turned" in sheet.source_lbl.text()
    assert sheet._bodies_info.bodies[0].z_um == pytest.approx((0.0, 20.0), abs=1e-3)
    assert sheet._cli_stl() == Path(sheet.stl_edit.text()).name
    for n in (1, 2, 3):
        sheet.set_body_profile(n, "300-LFP" if n == 1 else "300")
    _slice(sheet, "TB")
    sheet.export_folder(tmp_path / "sheet_t")
    _same_files(tmp_path / "sheet_t", _cli_files(tmp_path, _cli_args(sheet, Path(sheet.stl_edit.text())), "TB"))
    sheet.close_sheet()
    # a project's embedded copy whose file is gone: its bytes, verbatim
    blob = BARS.read_bytes()
    w._model_loaded(load_model_bytes(blob, BARS.name, str(tmp_path / "gone" / BARS.name)))
    settle(w)
    sheet = sheet_reads("embedded")
    assert Path(sheet.stl_edit.text()).read_bytes() == blob and Path(sheet.stl_edit.text()).name == BARS.name
    sheet.close_sheet()
    # a model made in the window, never saved
    w._model_loaded(memory_model(load_mesh(BARS), "SYNTH_made_here"))
    settle(w)
    sheet = sheet_reads("memory")
    assert Path(sheet.stl_edit.text()).name == "SYNTH_made_here.stl"
    sheet.close_sheet()


@pytest.mark.slow
def test_the_manta_bodies_and_a_pick(win, tmp_path):
    """The maintainer's manta (third-party, read from AJSLICE_TEST_MODELS only): its bodies found as the command line
    finds them, and a click on a body's top selects that body."""
    root = os.environ.get("AJSLICE_TEST_MODELS", "")
    stl = Path(root) / "manta.stl" if root else None
    if stl is None or not stl.is_file():
        pytest.skip("AJSLICE_TEST_MODELS does not hold manta.stl")
    from ajslice.gui import pick as P
    w = win
    _open(w, stl)
    mm = w.material_map
    (_p, _n), bodies = MMAP.detect_bodies(stl)
    assert [(f.number, f.faces, f.empty) for f in mm.bodies.values()] == \
        [(f.number, f.faces, f.empty) for f in MMAP.facts_from_bodies(bodies)]
    assert len(mm.offered()) >= 2
    md = w.ws.md
    shift = P.mesh_shift(w.model.mesh, _p)
    cam = dict(TOP, center=(0.0, 0.0, 0.0), distance=max(md.extents_um) * 3.0)
    for n in mm.offered()[:3]:
        b = next(x for x in bodies if x.number == n)
        up = np.flatnonzero(b.mesh.face_normals[:, 2] > 0.5)
        f = up[np.argmax(b.mesh.triangles_center[up, 2])]            # its highest face that looks up
        xyz = (b.mesh.triangles_center[f] - shift) * 1000.0 * md.scale - np.asarray(md.offset_um)
        assert _pick_at(w, cam, xyz) == n, n
    p = w.material_panel
    p.group_combo.setCurrentIndex(p.group_combo.findData("\x00new"))
    p._group_chosen(0)
    p.ink_combo.setCurrentIndex(p.ink_combo.findData("300-LFP"))
    p._ink_chosen(0)
    p.label_edit.setText("picked")
    p._label_done()
    n = w.material_selected()
    assert w.material_map.ink_of_body(n) == "300-LFP" and w.material_map.label_of(n) == "picked"
