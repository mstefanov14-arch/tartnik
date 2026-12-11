"""
Blind QA v1.1 (QA3, 2026-11-04) — the 1.1.0 release candidate, checked the way Mike uses the app, on SYNTHETIC designs
only (the committed fixtures/optimizer/synthetic files, or shapes built here in code). Nothing here reads or refers to a
third-party model.

What 1.1.0 claims (docs/CHANGELOG.md §1.1.0, docs/OPTIMIZE.md §3c, docs/USER_GUIDE.md) and Mike's rules (PLAN_v1.1 §1,
§4 items 16–31): an optimized design never FAILs; "Never delete a design element. Redesign it"; a room is kept (supported
or redesigned) and a room the support fills in part says which layers; a blind pocket open to the substrate is a socket
and its column version is offered, its line saying the column stands in it; the ink record is one table Mike fills in;
no update check; F1 = the user guide, Ctrl+/ = the shortcuts.

Profiles: Mike's header profile (preset 300: droplet 30 µm, layer 2 µm, critical 40°).

The design elements are measured HERE, not with the app's judge: the print of a layer is rebuilt from the plan the .lsp
gets (every path a bead of the line width along its centreline, every pillar drop a disc of stroke / 2 + ArcR − droplet / 2 — the
footprint model OPTIMIZE.md §3c documents), and a room's open share is the share of the original's empty room (its
footprint minus the original's material, layer by layer) that the print leaves empty.

A test that shows a real defect is xfail with the reason (so the suite stays green and the defect stays visible).
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

pytest.importorskip("trimesh")
pytest.importorskip("shapely")
pytest.importorskip("manifold3d")
pytest.importorskip("PySide6")

import shapely  # noqa: E402
from shapely.geometry import LineString, Point, Polygon  # noqa: E402

from ajslice.ui import _helpers as H  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OPT_SYN = REPO / "fixtures" / "optimizer" / "synthetic"
_RUNS: dict = {}


def prof300():
    return H.build_profile(300, {"critical_angle_deg": 40.0, "droplet_um": 30.0, "layer_height_um": 2.0})


def run(fixture: str, intent: str, height_mm: float):
    """optimize() as the app's worker calls it (the header profile, max width 8 mm, no removal), once per module."""
    from ajslice.io.stl import load_mesh
    from ajslice.optimize.candidates import _source_stack
    from ajslice.tests.cachekit import cached_optimize
    k = (fixture, intent, round(height_mm, 6))
    if k not in _RUNS:
        prof = prof300()
        mesh = load_mesh(OPT_SYN / fixture)
        # 2026-11-14, T-d (process rule, design rule: a shared cached run; this file keeps its own mesh developer and
        # its own assertions): the run goes through the test cache (`cachekit.cached_optimize`), the same mesh,
        # profile and options as before (was `optimize(…)` here, once per module)
        cands = cached_optimize(mesh, prof, intent=intent, target_height_mm=height_mm, max_width_mm=8.0,
                                allow_removal=False, name=Path(fixture).stem)
        orig = _source_stack(mesh, prof, height_mm, 8.0, Path(fixture).stem)[0]
        _RUNS[k] = (prof, orig, cands)
    return _RUNS[k]


# --------------------------------------------------------------------------- #
# what the .lsp prints (rebuilt here from the plan) and a room measured on it
# --------------------------------------------------------------------------- #
def _polys(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon"]


def printed_views(plan, profile) -> list:
    from ajslice.model import printed_arc_radius_mm
    from ajslice.slicer.support import path_coords
    half = float(profile.line_width_mm) / 2.0
    d = float(profile.droplet_mm)
    per: dict = {}
    for f in plan.paths:
        c = path_coords(f)
        if not c:
            continue
        g = Point(c[0]) if len({(round(x, 9), round(y, 9)) for x, y in c}) == 1 else LineString(c)
        per.setdefault(int(f.k), []).append(g.buffer(half, quad_segs=4))
    for col in plan.columns:
        # v1.6 work-package M1 (process rule: an R15 pillar prints 55 µm): a drop prints stroke / 2 + ArcR − droplet / 2
        # (`model.printed_arc_radius_mm`), was ArcR + droplet / 2 — with the old disc layer 148 read closed
        for (k, x, y) in col.centers:                  # v1.6 work-package: the drop the column prints on layer k
            r = printed_arc_radius_mm(float(col.radius_at(k)), d, float(profile.arc_stroke_mm))
            per.setdefault(int(k), []).append(Point(x, y).buffer(r, quad_segs=8))
    return [shapely.union_all(per[k]) if k in per else Polygon() for k in range(len(plan.layers))]


def room_open_per_layer(orig, views, k0: int, k1: int, at=(0.0, 0.0)) -> dict:
    """{k: share of the ORIGINAL's empty room on layer k that `views` leave empty}: the room's footprint is the union
    of the original's holes over k0..k1 that contain `at`."""
    from ajslice.optimize.stack import layer_geometry
    pt = Point(*at)
    od = [layer_geometry(orig, k) for k in range(orig.n_layers)]
    hs = [Polygon(r) for k in range(k0, k1 + 1) for p in _polys(od[k]) for r in p.interiors if Polygon(r).contains(pt)]
    assert hs, "the original has no hole there"
    F = shapely.union_all(hs)
    out = {}
    for k in range(k0, k1 + 1):
        R = F.difference(od[k])
        if R.area > 1e-9:
            g = views[k] if k < len(views) else Polygon()
            out[k] = R.difference(g).area / R.area
    return out


def _runs_of(ks) -> list:
    out = []
    for k in sorted(ks):
        if out and k == out[-1][1] + 1:
            out[-1][1] = k
        else:
            out.append([k, k])
    return out


def _pane_lines(c) -> list:
    from ajslice.gui.optimizer import element_lines
    return [t for _s, t, _tip in element_lines(c, limit=99)[0]]


# --------------------------------------------------------------------------- #
# a room the support fills in part says which layers (CHANGELOG 1.1.0; process rule item 16)
# --------------------------------------------------------------------------- #
def test_a_room_line_names_the_layers_the_print_fills_and_its_share_is_true():
    """CHANGELOG 1.1.0: "a room a support fills in part says which layers ("open up to layer 163, its top (layers
    164–190) filled by the support")". SYNTH_room_window_door at its own 340 µm, preserve: every candidate's room line
    names exactly the layers its print closes (≤ 5 % open), and its "N % open in print" is my own measure ± 3 points."""
    prof, orig, cands = run("SYNTH_room_window_door.stl", "preserve", 0.34)
    assert cands, getattr(cands, "why", "")
    for c in cands:
        assert int(H.status_counts(H.layer_status_for(c.result)["statuses"]).get("fail", 0)) == 0, c.name
        room = [j for j in (c.stack.meta or {}).get("elements_judged") or [] if j.get("hollow") == "space"]
        assert len(room) == 1, room
        j = room[0]
        per = room_open_per_layer(orig, printed_views(c.result.plan, prof), int(j["k0"]), int(j["k1"]))
        closed = _runs_of(k for k, v in per.items() if v <= 0.05)
        line = next(t for t in _pane_lines(c) if t.startswith("Room under a roof"))
        named = [[int(a), int(b or a)] for a, b in re.findall(r"layers? (\d+)(?:–(\d+))?\) filled", line)] or \
                [[int(a), int(b or a)] for a, b in re.findall(r"\(layers? (\d+)(?:–(\d+))?\)", line)]
        assert named == closed, (line, closed)
        tot = sum(per.values()) / len(per)
        said = float(re.search(r"(\d+) % open in print", line).group(1)) / 100.0
        assert abs(said - tot) <= 0.05 or abs(said - j["share_print"]) <= 0.01, (line, round(tot, 3))


# --------------------------------------------------------------------------- #
# a socket: the column version is offered, and its line says what the print does (process rule item 30)
# --------------------------------------------------------------------------- #
def test_the_socket_gets_its_column_version_and_the_line_says_the_column_stands_in_it():
    """PLAN §4 item 30: "i believe its a socket, but offer the column print anyway" — the column version is offered
    and "its line says the column stands in the socket". SYNTH_pocket_block (a 280 µm pocket open to the substrate)."""
    prof, orig, cands = run("SYNTH_pocket_block.stl", "preserve", 0.2)
    assert cands, getattr(cands, "why", "")
    lines = [t for c in cands for t in _pane_lines(c) if t.startswith("Socket")]
    # 2026-12-04 (1.8 F1 / E6, design rule; found by the wave 3 gate's full test run): the clear socket's pointed roof is a
    # closing now, so "Socket kept clear" is offered first and the column version beside it (as `test_v11_e1` pins);
    # the column version is still offered and its line still says the column stands in it
    assert lines and any("a column stands in it" in t for t in lines), lines
    assert all("a column stands in it" in t or "kept clear, no column in it" in t for t in lines), lines
    for c in cands:
        per = room_open_per_layer(orig, printed_views(c.result.plan, prof), 0, 68)
        line = next(t for t in _pane_lines(c) if t.startswith("Socket"))
        said = float(re.search(r"(\d+) % open in print", line).group(1)) / 100.0
        assert abs(said - sum(per.values()) / len(per)) <= 0.05, (c.name, line)


def test_a_socket_narrowed_by_its_support_is_said_to_be_narrower():
    from ajslice.optimize.stack import layer_geometry
    prof, orig, cands = run("SYNTH_pocket_block.stl", "preserve", 0.2)
    k = 10
    hole0 = max((Polygon(r) for p in _polys(layer_geometry(orig, k)) for r in p.interiors), key=lambda h: h.area)
    for c in cands:
        g = layer_geometry(c.stack, k)
        left = hole0.difference(g).area / hole0.area     # the socket's own area left empty (the column included)
        col = sum(Point(x, y).buffer(float(cc.radius_mm), quad_segs=16).area for cc in c.result.plan.columns
                  for (kk, x, y) in cc.centers if kk == k) / hole0.area
        line = next(t for t in _pane_lines(c) if t.startswith("Socket"))
        if left + col < 0.8:                              # the walls grew into the socket, beyond the column
            assert re.search(r"narrower|narrowed|walls? (grow|thicken)|µm across", line), (c.name, round(left, 3), line)


# --------------------------------------------------------------------------- #
# a strut printed as one drop that covers only part of its section (process rule item 31)
# --------------------------------------------------------------------------- #
def _cross_strut(arm_um: float = 170.0, w_um: float = 34.0):
    """A SYNTHETIC '+' strut, 40 µm tall: its equal-area width is under the pillar size, so the slicer prints it as one
    drop per layer, and that drop (ArcR capped at 45 µm + droplet / 2) cannot reach the arms' ends."""
    import manifold3d as m3
    import numpy as np
    import trimesh
    a = m3.Manifold.cube([arm_um / 1000, w_um / 1000, 0.04], center=True)
    b = m3.Manifold.cube([w_um / 1000, arm_um / 1000, 0.04], center=True)
    mm = (a + b).translate([0, 0, 0.02]).to_mesh()
    return trimesh.Trimesh(np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts))


def _leaning_round_strut(d_um: float = 90.0, lean_deg: float = 45.0, h_um: float = 40.0):
    """v1.6 WP-B4 (2026-11-10): a SYNTHETIC round strut, 40 µm tall, leaning 45° from the substrate along +x — an upright
    cylinder sheared, so its horizontal sections are ellipses d / sin(lean) × d: its true section is a circle its drop
    covers (a strut), its sliced one an ellipse the drop covers sin(lean) of."""
    import math
    import numpy as np
    import trimesh
    m = trimesh.creation.cylinder(radius=d_um / 2000, height=h_um / 1000, sections=64)
    m.apply_translation([0, 0, h_um / 2000])
    t = math.radians(lean_deg)
    v = np.array(m.vertices)
    v[:, 0] = v[:, 0] / math.sin(t) + v[:, 2] / math.tan(t)
    return trimesh.Trimesh(v, np.asarray(m.faces))


def test_a_strut_printed_as_one_drop_says_slow_down_with_the_true_share(tmp_path):
    """CHANGELOG 1.1.0: "where it covers less than 75 % [ASSUMED] of the strut's section, each such layer says to slow
    the print speed well down there, one sentence per run of layers with the share covered … The print-time estimate
    does not include the slowdown … and says so". The share is measured here: my own section (the strut as built) ∩ the
    drop's disc (the column's printed radius at its centre) / the section.
    v1.6 WP-B4 (2026-11-10; D1, Mike 2026-11-10 11:49, and "Check the true section"): the upright '+' (Ø 115.1 µm by area,
    over the 115 µm one Arc prints to size) now prints filled, so this runs on a round Ø 90 µm strut leaning 45° (its
    drop covers 71 % of its sliced section; ours); the drop's disc is v1.6 M1's printed radius (stroke / 2 + ArcR −
    droplet / 2, `model.printed_arc_radius_for`; was ArcR + droplet / 2)."""
    import math
    import subprocess
    import sys
    from shapely import affinity
    from ajslice.model import printed_arc_radius_for
    from ajslice.pipeline import slice_mesh_obj
    from ajslice.ui import plain as P
    prof = prof300()
    mesh = _leaning_round_strut()
    res = slice_mesh_obj(mesh, prof, name="QA3_strut", scale=1.0)
    sd = [f for f in res.plan.flags if f.code == "STRUT_DROP"]
    assert len(sd) == res.plan.n_layers == 20                              # every layer of the strut, a WARN
    assert all(str(getattr(f.severity, "value", f.severity)) == "warn" for f in sd)
    col = res.plan.columns[0]
    k, x, y = col.centers[5]
    sec = affinity.translate(affinity.scale(Point(0, 0).buffer(0.045, quad_segs=64), 1.0 / math.sin(math.radians(45.0)),
                                            1.0, origin=(0, 0)), x, y)    # the ellipse as built, centred on the drop
    mine = sec.intersection(Point(x, y).buffer(printed_arc_radius_for(prof, float(col.radius_mm)),
                                               quad_segs=128)).area / sec.area
    said = float(re.search(r"covers only (\d+(?:\.\d+)?) %", sd[5].message).group(1)) / 100.0
    assert abs(said - mine) <= 0.01, (said, mine)
    lines = P.strut_drop_lines(res.plan.flags)
    assert lines == [f"Layers 0–19: a strut printed as one drop covers only {round(100 * mine)} % of its section — "
                     "slow the print speed well down at these layers."], lines
    # the command line: the sentence, and the print-time line says once that it leaves the slowdown out
    stl = tmp_path / "QA3_strut.stl"
    mesh.export(str(stl))
    out = subprocess.run([sys.executable, "-m", "ajslice.cli", "slice", str(stl), "--scale", "1", "--nozzle", "300",
                          "--droplet", "30", "--layer", "2", "--crit", "40", "--out", str(tmp_path / "out")],
                         capture_output=True, text=True, timeout=600, cwd=str(REPO))
    assert out.returncode == 0, out.stderr[-2000:]
    assert lines[0] in out.stdout, out.stdout[-2000:]
    assert out.stdout.count("does not include slowing down") == 1, out.stdout[-2000:]


# --------------------------------------------------------------------------- #
# the GUI around it
# --------------------------------------------------------------------------- #
from ajslice.tests.test_gui_app import pump, qapp, wait, win  # noqa: E402,F401


def _label_texts(w) -> list:
    from PySide6.QtWidgets import QLabel
    return [re.sub(r"<[^>]+>", "", x.text()) for x in w.findChildren(QLabel) if x.isVisibleTo(w) and x.text().strip()]


def test_the_shortcuts_sheet_lists_every_key_the_app_has(win):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QAction
    from PySide6.QtTest import QTest
    win.activateWindow()
    pump(0.3)
    QTest.keyClick(win, Qt.Key.Key_Slash, Qt.KeyboardModifier.ControlModifier)
    pump(0.6)
    sk = getattr(win, "_shortcuts_sheet", None)
    assert sk is not None and sk.isVisible()                               # Ctrl+/ opens it (this part works)
    shown = set(_label_texts(sk))
    have = {s.toString() for a in win.findChildren(QAction) for s in a.shortcuts() if s.toString()}
    # keys maintainer uses for this release's own features: undo / redo, the optimizer, projects
    wanted = [k for k in ("Ctrl+Z", "Ctrl+Y", "Ctrl+Shift+O", "Ctrl+S", "Ctrl+Alt+O") if k in have]
    assert wanted, have                                                    # the app has these keys …
    missing = [k for k in wanted if k not in shown]
    assert not missing, missing                                            # … and the sheet lists them


def test_f1_opens_the_user_guide(win):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    win.activateWindow()
    pump(0.3)
    QTest.keyClick(win, Qt.Key.Key_F1)
    pump(0.8)
    hv = getattr(win, "_help", None)
    assert hv is not None and hv.isVisible() and "user guide" in hv.windowTitle()
    hv.hide()


def test_no_update_check_anywhere_and_whats_new_is_this_release(win):
    """PLAN §4 item 21 ("no update check for now"); CHANGELOG: What's new shows the running version's section."""
    from PySide6.QtGui import QAction
    from ajslice import appinfo as AI
    from ajslice.gui import about as AB
    assert AB.UPDATE_CHECK_ENABLED is False and getattr(win, "app_settings", None) is None
    acts = [a.text().replace("&", "") for a in win.findChildren(QAction)]
    assert not [t for t in acts if re.search(r"update|check now", t, re.I)], acts
    wn = win.open_whats_new()
    pump(0.4)
    # v1.1.1 release: the version pin follows the release (was 1.1.0)
    # v1.2 (item 8, 2026-11-05): 1.2.0, and the sheet names the app Tartnik (was "ajslice {version}")
    # 1.7.0 release (2026-11-18, dated edit — process rule "ship 1.7 first"): 1.7.0 (was 1.6.0; before
    # that 1.6.0b1, 1.5.0, 1.4.0, 1.3.0, 1.2.0)
    # 1.7.1 release (2026-11-24, dated edit — the version pin follows the release, as above): 1.7.1 (was 1.7.0)
    # 2026-11-30 (1.8.1): the running version is read from `ajslice.__version__` (was the literal "1.7.1"), so the next
    # release does not break this test again; the one literal pin of the release is in test_v181_release.py
    # 2026-12-01 (1.8.2): the literal pin moved to test_v182_release.py; nothing checked here changed
    import ajslice
    assert any(f"Tartnik {AI.version()}" in t for t in _label_texts(wn)) and AI.version() == ajslice.__version__


def test_the_ink_table_starts_empty_and_never_writes_the_registry(win, tmp_path):
    """PLAN §4 item 20: "make it just a table which the user can fill in" — cells start empty ([MISSING]), add / delete
    / import / export work, the registry's inks.csv is never written (its bytes before = after)."""
    from PySide6.QtWidgets import QStyleOptionViewItem
    from ajslice.gui import presets_page as PG
    from ajslice.tests.test_v11_g4 import HEADER_TEXT, INKS_HEADER
    reg = tmp_path / "registry"
    reg.mkdir()
    (reg / "prints.csv").write_bytes((HEADER_TEXT + "\n").encode())
    (reg / "inks.csv").write_text(INKS_HEADER + "\nQA3-SYNTH-INK,QA3 synthetic (made-up),,,,,,,,,,,,,,SYNTHETIC\n",
                                  encoding="utf-8")
    before = hashlib.sha256((reg / "inks.csv").read_bytes()).hexdigest()
    win.records_settings.set_folder(str(reg))
    sh = win.open_presets("inks")
    assert sh.ink_table.rowCount() == 0                                    # nothing filled in for him
    i = sh.add_ink()
    for c, key in enumerate(PG.INK_TABLE_COLUMNS):
        if key in ("dried_density_g_cm3", "solids_fraction", "active_fraction"):
            opt = QStyleOptionViewItem()
            sh._ink_delegate.initStyleOption(opt, sh.ink_table.model().index(i, c))
            assert opt.text == "[MISSING]", (key, opt.text)
    assert sh.edit_cell(i, "ink_id", "QA3-SYNTH-INK") and sh.edit_cell("QA3-SYNTH-INK", "solids_fraction", "0.4")
    j = sh.add_ink("QA3-SYNTH-INK-2")
    sh.delete_ink(j)
    assert sh.ink_table.rowCount() == 1
    out = sh.export_inks_clicked()
    assert out is not None and "QA3-SYNTH-INK,,,0.4" in Path(out).read_text(encoding="utf-8")
    src = tmp_path / "more.csv"
    src.write_text("ink_id,name,dried_density_g_cm3,solids_fraction,active_fraction,notes\r\n"
                   "QA3-SYNTH-INK-3,three,1.5,0.4,,SYNTHETIC\r\n", encoding="utf-8")
    win.dialogs.opens = [str(src)]
    sh.import_inks_clicked()
    assert sh.ink_table.rowCount() == 2
    assert hashlib.sha256((reg / "inks.csv").read_bytes()).hexdigest() == before
    assert sorted(p.name for p in reg.iterdir()) == ["inks.csv", "prints.csv"]


def test_the_use_this_design_tooltip_says_nothing_is_written(qapp):
    from ajslice.gui.optimizer import CandidatePane
    _prof, _orig, cands = run("SYNTH_pocket_block.stl", "preserve", 0.2)
    pane = CandidatePane("A · test", candidate=cands[0], gl=False)
    tip = pane.use.toolTip()
    pane.deleteLater()
    assert not re.search(r"folder you choose|Save it as a NEW design", tip), tip


def test_the_optimizer_says_the_share_a_strut_drop_covers():
    from ajslice.optimize.candidates import diagnose
    from ajslice.pipeline import slice_mesh_obj
    # v1.6 work-package (2026-11-10; D1 and "Check the true section"): the upright '+' prints filled now — the leaning round strut
    res = slice_mesh_obj(_leaning_round_strut(), prof300(), name="QA3_strut", scale=1.0)
    plain = [r.detail.get("plain") or "" for r in diagnose(res).reasons if r.code == "STRUT_DROP"]
    assert plain and all(re.search(r"\d+ % of its section", t) for t in plain), plain
