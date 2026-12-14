"""1.8 E2 (2026-12-01): the multi-material sheet works on the optimized design in the window.

The part split is the same body groups in multi-material, and the run has no errors — optimize first, then give inks to the parts of that design, at the design's size.

- When the window holds an optimized design, the sheet reads the design's own per-body STL (the bytes Export writes,
  `export.design_stl`) at ×1 and says so in one line; without one it reads the file as opened and says that.
- The files the sheet writes equal `ajslice multi` on the design's STL (one code path).
- An empty shell (no volume) is not a body: not offered, counted in one line, never sliced; the default ink's file is
  the same as without the shells.
- An ink given to a body that prints nothing is refused before slicing, naming the body — by the sheet and, with a
  non-zero exit and the same sentence, by the command line.
- A failed run says what kind of failure is most common and, on the file as opened, offers Optimize for AJ.
Synthetic meshes built here (SYNTH_ names); presets 300 and 300-LFP in every slice, 300 with the sheet's tick box
(it has no critical angle in the preset table).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from ajslice import cli
from ajslice import multimat_bodies as MB
from ajslice.services import multimat as MM_SVC

DESIGN = "SYNTH_design_two"
FLAG_RE = re.compile(r"(?<![\w-])--[a-z]")


# --------------------------------------------------------------------------------------------- synthetic meshes
def _box(ex_um, centre_um):
    import trimesh
    b = trimesh.creation.box(extents=[v / 1000.0 for v in ex_um])
    b.apply_translation([v / 1000.0 for v in centre_um])
    return b


def _flake(at_um, z_um=0.0):
    """Two triangles back to back: a closed shell with no volume (the debris of a mesh export)."""
    import trimesh
    x, y = at_um
    v = np.array([[x, y, z_um], [x + 1.1, y, z_um], [x, y + 2.4, z_um + (0.8 if z_um else 0.0)]]) / 1000.0
    return trimesh.Trimesh(v, np.array([[0, 1, 2], [0, 2, 1]]), process=False)


def _two_parts():
    """Two separate boxes 100 µm apart (mm): 200 × 100 × 40 µm and 100 × 100 × 60 µm, on the plate."""
    import trimesh
    return trimesh.util.concatenate([_box((200, 100, 40), (-150, 0, 20)), _box((100, 100, 60), (100, 0, 30))])


def _mushroom():
    """A post and a wider cap set on it (two bodies touching at 20 µm): the cap juts out with nothing under it."""
    import trimesh
    return trimesh.util.concatenate([_box((60, 60, 20), (0, 0, 10)), _box((200, 200, 10), (0, 0, 25))])


def _design(mesh, name=DESIGN):
    """An in-memory optimized design as the window holds one: its mesh in the current per-body form, a stack, and a
    plan name (the stem of every file Export writes)."""
    from ajslice.optimize.stack import MESH_FORMAT
    mesh.metadata.update({"ajslice_mesh": MESH_FORMAT, "per_body": True})
    return SimpleNamespace(name=name, mesh=mesh, stack=SimpleNamespace(sections=[1], n_layers=1, layer_height_mm=0.002),
                           result=SimpleNamespace(plan=SimpleNamespace(name=name)), metrics=None, ops=[])


def _write(mesh, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(path))
    return path


def _flaky(tmp: Path, name="SYNTH_flaky", *, flakes=True, slab=False) -> Path:
    import trimesh
    parts = [_box((200, 100, 40), (-150, 0, 20)), _box((100, 100, 60), (100, 0, 30))]
    if slab:
        parts.append(_box((80, 80, 0.8), (0, 150, 0.4)))            # has volume, under one 2 µm layer
    if flakes:
        parts += [_flake((-300, -100)), _flake((250, 80)), _flake((0, -120)), _flake((120, 120), z_um=33.2)]
    return _write(trimesh.util.concatenate(parts), tmp / name / f"{name}.stl")


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _app(model, calls=None):
    calls = calls if calls is not None else []
    return SimpleNamespace(model=model, settings=None, dialogs=None, toast=lambda *_a, **_k: None,
                           open_help=lambda *_a: None, open_optimizer=lambda: calls.append("optimize"))


def _sheet(app):
    from PySide6.QtWidgets import QWidget
    from ajslice.gui.multimat_sheet import MultiMaterialSheet
    host = QWidget()
    host.resize(1100, 820)
    host.show()
    return host, MultiMaterialSheet(host, app=app)


def A_esc(t: str) -> str:
    from ajslice.gui import adapters as A
    return A.esc(A.ui_marks(t))


def _visible_text(sheet) -> list[str]:
    from PySide6.QtWidgets import QAbstractButton, QLabel
    out = []
    for w in sheet.findChildren(QLabel) + sheet.findChildren(QAbstractButton):
        if w.isVisibleTo(sheet) and w.text():
            out.append(w.text())
    return out


def _slice(sheet, qapp):
    sheet.start_slice()
    assert sheet.wait_idle(timeout_s=240.0)
    qapp.processEvents()


# --------------------------------------------------------------------------------------------- the design is read
def test_the_sheet_reads_the_design_in_the_window_at_its_size(qapp, tmp_path):
    raw = _write(_two_parts(), tmp_path / "SYNTH_raw.stl")
    app = _app(SimpleNamespace(path=raw))
    host, sheet = _sheet(app)
    try:
        sheet.set_mode("body")
        sheet.open_sheet()
        qapp.processEvents()
        assert not sheet.reading_design()
        assert sheet.source_lbl.text() == "Reading the original file as opened (the window holds no optimized design)."
        # Use this design: the window's model becomes the design held in memory (its path a name only, not a file)
        cand = _design(_two_parts())
        app.model = SimpleNamespace(path=Path(f"{DESIGN} (optimized)"), candidate=cand)
        sheet.close_sheet()
        sheet.open_sheet()                                   # re-opening reads what the window holds now
        assert sheet.wait_idle(timeout_s=60.0)               # the design's STL is prepared in the background
        qapp.processEvents()
        assert sheet.reading_design()
        assert Path(sheet.stl_edit.text()).name == f"{DESIGN}.stl"
        assert sheet.height_field.value() is None and sheet.scale_field.value() is None      # ×1
        assert sheet.source_lbl.text() == f"Reading the optimized design {DESIGN} (400 × 100 × 60 µm)."
        assert sheet.bodies_table.rowCount() == 2
        sizes = {sheet.bodies_table.item(r, 2).text() for r in range(2)}
        assert sizes == {"200 × 100 × 40", "100 × 100 × 60"}
        assert f" {DESIGN}.stl " in f" {sheet.cli_edit.text()} " and str(tmp_path) not in sheet.cli_edit.text()
        assert not sheet.cli_edit.isVisibleTo(sheet)        # rule U-1: the command line only behind Copy CLI
        # a discarded design is not read: the file as opened again
        app.model = SimpleNamespace(path=raw)
        sheet.use_loaded_btn.click()
        assert not sheet.reading_design() and Path(sheet.stl_edit.text()) == raw
    finally:
        sheet.close()
        host.close()
    assert sheet._design_dir is None                       # the temporary STL is gone with the sheet


@pytest.mark.parametrize("inks", [("300-LFP", "300"), ("300", "300-LFP")])
def test_the_sheets_files_equal_ajslice_multi_on_the_designs_stl(qapp, tmp_path, monkeypatch, inks):
    from ajslice.gui.export import design_stl
    cand = _design(_two_parts())
    app = _app(SimpleNamespace(path=Path(f"{DESIGN} (optimized)"), candidate=cand))
    host, sheet = _sheet(app)
    try:
        sheet.set_mode("body")
        assert sheet.wait_idle(timeout_s=60.0)
        qapp.processEvents()
        assert sheet.reading_design() and sheet.bodies_table.rowCount() == 2
        sheet.set_body_profile(1, inks[0])
        sheet.set_body_profile(2, inks[1])
        sheet._refresh_values()
        assert not sheet.assume_chk.isHidden()             # preset 300 has no critical angle: the user's yes
        sheet.assume_chk.setChecked(True)
        _slice(sheet, qapp)
        assert sheet._outcome is not None, sheet.run_banner._text.text()
        sheet.export_folder(tmp_path / "sheet")
        cmd = sheet.cli_edit.text()
    finally:
        sheet.close()
        host.close()
    # the command line on the file Export writes for the design (`<name>.stl`, the same bytes)
    data, _note = design_stl(cand)
    stl = tmp_path / "export" / f"{DESIGN}.stl"
    stl.parent.mkdir()
    stl.write_bytes(data)
    monkeypatch.chdir(tmp_path)
    rc = cli.main(["multi", str(stl), "--bodies", f"1:{inks[0]},2:{inks[1]}", "--out", str(tmp_path / "cli"),
                   "--workers", "1"])
    assert rc in (0, 1)
    assert f"multi {DESIGN}.stl --bodies 1:{inks[0]},2:{inks[1]}" in cmd
    got = sorted(p.name for p in (tmp_path / "sheet").iterdir())
    want = sorted(p.name for p in (tmp_path / "cli").iterdir() if "provenance" not in p.name)
    assert got == want and any(n.endswith(".lsp") for n in got)
    for n in got:
        assert (tmp_path / "sheet" / n).read_bytes() == (tmp_path / "cli" / n).read_bytes(), n


# --------------------------------------------------------------------------------------------- empty shells
def test_empty_shells_are_counted_not_offered(qapp, tmp_path):
    stl = _flaky(tmp_path)
    (_p, _n), bodies = MB.load_bodies(stl)
    empty = [b.number for b in bodies if MB.is_empty(b)]
    assert len(bodies) == 6 and len(empty) == 4
    insp = MM_SVC.inspect_bodies(stl)
    assert [b.number for b in insp.bodies if b.empty] == empty
    host, sheet = _sheet(_app(SimpleNamespace(path=stl)))
    try:
        sheet.set_mode("body")
        qapp.processEvents()
        assert sheet.bodies_table.rowCount() == 2
        shown = {int(sheet.bodies_table.item(r, 0).text()) for r in range(2)}
        assert shown.isdisjoint(empty)
        assert sheet.left_out_lbl.isVisibleTo(sheet)
        assert sheet.left_out_lbl.text() == "4 empty shells left out (no volume): they print nothing and take no ink."
        assert sheet.left_out_lbl.toolTip() == (f"4 empty shells left out (no volume): bodies "
                                                f"{MB._numbers_text(empty)} print nothing, take no ink and are not "
                                                "sliced.")
        assert "2 body(ies) detected" in sheet.model_banner._text.text()
        # no default ink: the empty shells need none
        sheet.default_profile_combo.setCurrentIndex(0)
        sheet._update_body_validation()
        assert sheet.body_status_banner.property("status") == "ok", sheet.body_status_banner._text.text()
        assert not [t for t in _visible_text(sheet) if FLAG_RE.search(t)]
    finally:
        sheet.close()
        host.close()


@pytest.mark.parametrize("ink", ["300-LFP", "300"])
def test_empty_shells_are_not_sliced_and_the_default_inks_file_is_unchanged(tmp_path, monkeypatch, ink):
    monkeypatch.chdir(tmp_path)
    flaky = _flaky(tmp_path / "a", "SYNTH_parts")
    clean = _flaky(tmp_path / "b", "SYNTH_parts", flakes=False)
    for stl, out in ((flaky, "fa"), (clean, "cl")):              # not re-centred: the shells widen the model's box
        rc = cli.main(["multi", str(stl), "--default", ink, "--no-center", "--out", str(tmp_path / out),
                       "--workers", "1"])
        assert rc in (0, 1)
    sa = json.loads((tmp_path / "fa" / "multimat_summary.json").read_text(encoding="utf-8"))
    sc = json.loads((tmp_path / "cl" / "multimat_summary.json").read_text(encoding="utf-8"))
    assert [d["why"] for d in sa["left_out"]] == ["empty shell (no volume)"] * 4
    assert "left_out" not in sc                              # a model without debris: the record is as before
    assert len(sa["bodies"]) == 2 and sa["fail"] == sc["fail"]
    assert sa["notes"][0].startswith("4 empty shells left out (no volume)")
    # the default ink's run file draws what the same bodies draw without the shells; only the line that gives the
    # source's extents (the shells widen them) differs
    fa, cl = ((tmp_path / d / "SYNTH_parts_R1.lsp").read_text(encoding="utf-8").splitlines() for d in ("fa", "cl"))
    diff = [(a, b) for a, b in zip(fa, cl) if a != b]
    assert len(fa) == len(cl) and len(diff) == 1 and "source extents" in diff[0][0], diff[:3]


# --------------------------------------------------------------------------------------------- no silent drop
def test_an_ink_on_a_body_that_prints_nothing_is_refused_by_the_sheet_and_the_command_line(qapp, tmp_path, capsys,
                                                                                          monkeypatch):
    stl = _flaky(tmp_path, "SYNTH_slab", slab=True)
    (_p, _n), bodies = MB.load_bodies(stl)
    slab = next(b for b in bodies if not MB.is_empty(b) and b.bounds_um[1][2] < 1.0)
    empty = next(b for b in bodies if MB.is_empty(b))
    want = (f"Body {slab.number} is 0.8 µm tall, less than one layer of 300-LFP (2 µm): the ink 300-LFP given to it "
            "would print nothing. Refused, nothing was sliced or written: give inks only to bodies that print.")
    assert MB.layerless_refusal(slab, "300-LFP", MB.MM.resolve_profile("300-LFP")[0]) == want
    host, sheet = _sheet(_app(SimpleNamespace(path=stl)))
    try:
        sheet.set_mode("body")
        qapp.processEvents()
        assert sheet.bodies_table.rowCount() == 3              # the slab has volume: it is offered
        others = [b.number for b in bodies if not MB.is_empty(b) and b.number != slab.number]
        sheet.set_body_profile(others[0], "300-LFP")
        sheet.set_body_profile(others[1], "300")
        sheet.set_body_profile(slab.number, "300-LFP")
        assert sheet.body_status_banner.property("status") == "fail"
        assert sheet.body_status_banner._text.text() == want
        sheet.start_slice()
        qapp.processEvents()
        assert not sheet._running and sheet._outcome is None
        assert sheet.run_banner._text.text() == want and not sheet.optimize_btn.isVisibleTo(sheet)
    finally:
        sheet.close()
        host.close()
    monkeypatch.chdir(tmp_path)
    for bodies_arg in (f"{slab.number}:300-LFP", f"{empty.number}:300"):
        out = tmp_path / f"cli_{bodies_arg[0]}"
        rc = cli.main(["multi", str(stl), "--bodies", bodies_arg, "--default", "300", "--out", str(out)])
        err = capsys.readouterr().err
        assert rc == 2 and not out.exists()
        if bodies_arg.startswith(str(slab.number)):
            assert f"error: {want}" in err
        else:
            assert (f"error: Body {empty.number} is an empty shell with no volume: the ink 300 given to it would print "
                    "nothing.") in err
    # with the default ink only, the slab is left out with a note (it is not sliced), the rest prints
    rc = cli.main(["multi", str(stl), "--default", "300-LFP", "--out", str(tmp_path / "ok"), "--workers", "1"])
    assert rc in (0, 1)
    s = json.loads((tmp_path / "ok" / "multimat_summary.json").read_text(encoding="utf-8"))
    assert {"body": slab.number, "why": "no layer at 300-LFP's layer height of 2 µm"} in s["left_out"]
    assert slab.number not in [d["number"] for d in s["bodies"]]


# --------------------------------------------------------------------------------------------- a failed run says why
def test_failure_reason_names_the_largest_group():
    from ajslice.model import Flag, Severity
    f = lambda c: Flag(Severity.FAIL, c, "x")
    res = SimpleNamespace(plan=SimpleNamespace(flags=[f("SUPPORT"), f("SUPPORT"), f("ANGLE"),
                                                      Flag(Severity.WARN, "ANGLE", "w")]))
    itf = SimpleNamespace(findings=[f("INTERFACE")])
    o = MM_SVC.HeightSliceOutcome("height", "n", Path("n.stl"), "n.stl", 0.0, [], [res], [itf], [], "", {}, [], [],
                                  4, 1, "")
    assert MM_SVC.failure_reason(o) == ("The largest group of the 4 failures (2): part of the shape sticks out with "
                                        "nothing under it.")
    o.results, o.interfaces = [], [itf]
    assert MM_SVC.failure_reason(o) == ("The one failure: where one ink is printed on another, a layer has too little "
                                        "under it.")
    o.interfaces = []
    assert MM_SVC.failure_reason(o) is None


def test_a_failed_run_says_why_and_offers_optimize_on_the_file_as_opened(qapp, tmp_path):
    stl = _write(_mushroom(), tmp_path / "SYNTH_mushroom.stl")
    calls: list[str] = []
    app = _app(SimpleNamespace(path=stl), calls)
    host, sheet = _sheet(app)
    try:
        sheet.set_mode("body")
        qapp.processEvents()
        assert sheet.bodies_table.rowCount() == 2
        sheet.set_body_profile(1, "300-LFP")
        sheet.set_body_profile(2, "300")
        sheet._refresh_values()
        sheet.assume_chk.setChecked(True)
        _slice(sheet, qapp)
        o = sheet._outcome
        assert o is not None and o.fails > 0
        text = sheet.run_banner._text.text()
        why = MM_SVC.failure_reason(o)
        assert why and text.startswith(f"Completed with {o.fails} failure(s) and {o.warns} warning(s). ")
        assert A_esc(why) in text
        assert text.endswith("This is the file as opened: Optimize for AJ redesigns it so that it prints; then "
                             "give inks to the parts of that design.")
        assert sheet.optimize_btn.isVisibleTo(sheet)
        assert not [t for t in _visible_text(sheet) if FLAG_RE.search(t)]
        assert "--bodies" in sheet.cli_edit.text() and not sheet.cli_edit.isVisibleTo(sheet)
        sheet.optimize_btn.click()
        assert calls == ["optimize"] and not sheet.isVisible()
    finally:
        sheet.close()
        host.close()
    # the same shape as the window's optimized design: the reason, and no offer to optimize
    app2 = _app(SimpleNamespace(path=Path("SYNTH_mushroom (optimized)"), candidate=_design(_mushroom(), "SYNTH_mush")))
    host, sheet = _sheet(app2)
    try:
        sheet.set_mode("body")
        assert sheet.wait_idle(timeout_s=60.0)
        qapp.processEvents()
        assert sheet.reading_design()
        sheet.set_body_profile(1, "300-LFP")
        sheet.set_body_profile(2, "300")
        sheet._refresh_values()
        sheet.assume_chk.setChecked(True)
        _slice(sheet, qapp)
        assert sheet._outcome is not None and sheet._outcome.fails > 0
        text = sheet.run_banner._text.text()
        why = MM_SVC.failure_reason(sheet._outcome)
        assert why and A_esc(why) in text
        assert "Optimize for AJ" not in text and not sheet.optimize_btn.isVisibleTo(sheet)
    finally:
        sheet.close()
        host.close()


# --------------------------------------------------------------------------------------------- plain words
def test_the_command_lines_refusals_are_said_without_flags():
    msgs = [
        "--bodies names body 9, but the model has 3 bodies (1–3); see --list-bodies",
        "no ink for body 2: name it in --bodies or give --default <profile> (see --list-bodies for the numbers)",
        "body 3 would hang in the air: its first layer is above the plate and rests on no other body (set it down "
        "with --move n:0,0,dz, or move it onto another body)",
        "bodies 1 (300) and 2 (300-LFP) pass through each other … Refused, nothing written: give them one ink, or "
        "move them apart (--move)",
        "--move 2: dz is only for setting a body down on the plate",
        "--bodies '1-x': expected <body number>:<profile> (e.g. 1:300-LFP)",
        "--segments: no segments given (e.g. 300-NMC:20,300-LFP:top)",
        "generated by ajslice multi --bodies | 2 bodies",
    ]
    for m in msgs:
        t = MM_SVC.plain_flags(m)
        assert not FLAG_RE.search(t), t
    assert MM_SVC.plain_flags(msgs[1]) == "no ink for body 2: give it an ink in the table, or choose a default profile"
    # the Export sheet's multi-material note: no command line in it
    src = (Path(__file__).resolve().parents[1] / "gui" / "export.py").read_text(encoding="utf-8")
    assert "or via CLI" not in src and "CLI: ajslice multi" not in src


# --------------------------------------------------------------------------------------------- E2b (2026-12-01)
def test_empty_shells_are_numbered_after_every_real_body_the_same_way_each_time(tmp_path):
    import trimesh
    stl = _flaky(tmp_path, "SYNTH_order")
    (_p, _n), bodies = MB.load_bodies(stl)
    assert [MB.is_empty(b) for b in bodies] == [False, False, True, True, True, True]
    real = {b.number: round(b.volume_um3) for b in bodies if not MB.is_empty(b)}
    # the floating shell is numbered by its surface centre (never a centre of mass of a noise volume)
    floating = [b for b in bodies if MB.is_empty(b) and b.bounds_um[0][2] > 1.0]
    assert len(floating) == 1 and floating[0].number == 6 and floating[0].centre_mm[2] * 1000.0 > 33.0
    ref = [(b.number, tuple(np.round(b.centre_mm, 6))) for b in bodies]
    # the same mesh, its triangles in another (seeded) order
    m = trimesh.load(str(stl), process=False)
    perm = np.random.default_rng(7).permutation(len(m.faces))
    shuffled = _write(trimesh.Trimesh(m.vertices, m.faces[perm], process=False), tmp_path / "perm" / "SYNTH_order.stl")
    (_p, _n), b2 = MB.load_bodies(shuffled)
    assert [(b.number, tuple(np.round(b.centre_mm, 6))) for b in b2] == ref
    # the same mesh 1e-4 larger (relative): the same numbers, body for body
    (_p, _n), b3 = MB.load_bodies(stl, scale=1.0001)
    assert [b.number for b in b3] == [b.number for b in bodies]
    assert [(MB.is_empty(b), round(b.volume_um3 or 0) if not MB.is_empty(b) else 0) for b in b3] == \
        [(MB.is_empty(b), round(b.volume_um3 * 1.0001 ** 3) if not MB.is_empty(b) else 0) for b in bodies]
    for x, y in zip(bodies, b3):
        assert np.allclose(np.asarray(y.centre_mm), np.asarray(x.centre_mm) * 1.0001, atol=1e-6)
    assert real == {1: 800000, 2: 600000}


def test_files_without_empty_shells_keep_every_body_number():
    """Every synthetic multi-body fixture of the tree (none has an empty shell): the numbers of the rule before E2b."""
    def base_numbers(bodies):
        def centre(b):
            m = b.mesh
            if b.closed and abs(float(m.volume)) > 0:
                return tuple(float(v) for v in m.center_mass)
            a = m.area_faces
            return tuple(float(v) for v in (m.triangles_center * a[:, None]).sum(axis=0) / a.sum())

        def key(b):
            c = [round(v * 1000.0 / MB.ORDER_ROUND_UM) for v in centre(b)]
            lo, hi = b.bounds_um
            return (c[2], c[1], c[0], -(b.volume_um3 or 0.0), tuple(np.round(np.r_[lo, hi] / MB.ORDER_ROUND_UM)))
        return [b.number for b in sorted(bodies, key=key)]
    root = Path(__file__).resolve().parents[2] / "fixtures"
    n = 0
    for f in sorted(root.rglob("SYNTH_*.stl")):
        (_p, _n), bodies = MB.load_bodies(f)
        if len(bodies) < 2:
            continue
        n += 1
        assert not any(MB.is_empty(b) for b in bodies), f.name
        assert base_numbers(bodies) == list(range(1, len(bodies) + 1)), f.name
    assert n == 55                                        # every multi-body fixture of the tree (2026-12-01)


def test_list_bodies_states_the_order(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    stl = _flaky(tmp_path, "SYNTH_listed")
    assert cli.main(["multi", str(stl), "--list-bodies", "--out", str(tmp_path / "l")]) == 0
    md = (tmp_path / "l" / "SYNTH_listed_bodies.md").read_text(encoding="utf-8")
    assert MB.ORDER_TEXT + "; sizes and volumes (ours) from the mesh." in md
    assert "4 empty shells left out (no volume): bodies 3–6 print nothing" in md
    clean = _flaky(tmp_path, "SYNTH_clean", flakes=False)
    assert cli.main(["multi", str(clean), "--list-bodies", "--out", str(tmp_path / "c")]) == 0
    md = (tmp_path / "c" / "SYNTH_clean_bodies.md").read_text(encoding="utf-8")
    assert "\nNumbered by the centre of each body (z, then y, then x); sizes and volumes (ours) from the mesh.\n" in md
    assert "empty shell" not in md                       # a file without shells: the text as before


def test_one_refusal_names_every_body_that_prints_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    stl = _flaky(tmp_path, "SYNTH_slab2", slab=True)
    (_p, _n), bodies = MB.load_bodies(stl)
    slab = next(b for b in bodies if not MB.is_empty(b) and b.bounds_um[1][2] < 1.0)
    empties = [b.number for b in bodies if MB.is_empty(b)][:2]
    bmap = f"{empties[0]}:300,{slab.number}:300-LFP,{empties[1]}:300-LFP"
    want = (f"Bodies {slab.number}, {empties[0]} and {empties[1]} print nothing — "
            f"body {slab.number} is 0.8 µm tall, less than one layer of 300-LFP (2 µm) (ink 300-LFP), "
            f"body {empties[0]} is an empty shell with no volume (ink 300) and "
            f"body {empties[1]} is an empty shell with no volume (ink 300-LFP) — so the inks given to them would print "
            "nothing. Refused, nothing was sliced or written: give inks only to bodies that print.")
    _r, _m, _n2, err = MM_SVC.validate_body_plan(bodies, body_map_text=bmap, default_profile="300")
    assert err == want                                    # what the sheet shows (no flag in it)
    rc = cli.main(["multi", str(stl), "--bodies", bmap, "--default", "300", "--out", str(tmp_path / "x")])
    assert rc == 2 and f"error: {want}" in capsys.readouterr().err


def test_no_temporary_folder_is_left_behind(qapp, tmp_path, monkeypatch):
    import ajslice.gui.multimat_sheet as MS
    made: list[Path] = []
    real = MS.tempfile.mkdtemp

    def mk(*a, **k):
        p = real(*a, dir=str(tmp_path), **{x: v for x, v in k.items() if x != "dir"})
        made.append(Path(p))
        return p
    monkeypatch.setattr(MS.tempfile, "mkdtemp", mk)
    cand = _design(_two_parts())
    host, sheet = _sheet(_app(SimpleNamespace(path=Path(f"{DESIGN} (optimized)"), candidate=cand)))
    try:
        sheet._refresh_from_app(only_if_empty=False)      # two more preparations; the first ones are superseded
        sheet._refresh_from_app(only_if_empty=False)
        assert sheet.wait_idle(timeout_s=60.0)
        qapp.processEvents()
        assert len(made) == 3 and sheet.reading_design()
        assert [p for p in made if p.exists()] == [Path(sheet.stl_edit.text()).parent]
    finally:
        sheet.close()
        host.close()
    assert not [p for p in made if p.exists()]


def test_multis_notice_names_no_option_it_lacks(tmp_path, monkeypatch, capsys):
    from ajslice.cli import MULTI_VALUE_HINT, preset_notices
    from ajslice import multimat as MM
    prof = MM.resolve_profile("300")[0]                   # no critical angle in the preset table
    multi = preset_notices(prof, "multi")
    # 2026-12-12 (1.9): `multi` takes --crit, --arc-diameter and --layer for every ink now, so its notice names the
    # flag (was: no flag, as `multi` had none); every flag it names is one `multi` accepts
    assert multi and all(ln.endswith(MULTI_VALUE_HINT) and "; pass --" in ln for ln in multi)
    flags = {ln.split("; pass ")[1].split()[0] for ln in multi}
    p = cli.build_parser()
    for flag in flags:
        assert hasattr(p.parse_args(["multi", "m.stl", "--segments", "300:top", flag, "1"]), flag.lstrip("-")
                       .replace("arc-diameter", "droplet"))
    # 2026-12-11 (1.9): the droplet is called the arc diameter wherever the user meets it (its flag --arc-diameter)
    assert all(ln.endswith(("pass --crit", "pass --arc-diameter", "pass --layer")) for ln in preset_notices(prof))
    monkeypatch.chdir(tmp_path)
    stl = _write(_box((100, 100, 40), (0, 0, 20)), tmp_path / "SYNTH_one.stl")
    rc = cli.main(["multi", str(stl), "--segments", "300:10,300-LFP:top", "--out", str(tmp_path / "o"),
                   "--workers", "1"])
    err = capsys.readouterr().err
    assert rc in (0, 1) and f"300: critical angle 40° (default) — [ASSUMED]; pass --crit {MULTI_VALUE_HINT}" in err
    # 2026-12-12 (1.9): given --crit, the angle is the user's and no notice is printed for it
    rc = cli.main(["multi", str(stl), "--segments", "300:10,300-LFP:top", "--crit", "45", "--out",
                   str(tmp_path / "o2"), "--workers", "1"])
    err = capsys.readouterr().err
    assert rc in (0, 1) and "300: critical angle" not in err and "pass --crit" not in err
