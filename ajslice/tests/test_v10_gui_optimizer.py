"""
v1.0 (builder B1): "Optimize for AJ…" — the sheet, the run (background, progress, Cancel), the candidates side by side
(before / after 3D, the deviation heatmap, the scores in plain labels, What changed) and *Use this design*
(docs/PLAN_v1.0.md §3 E, H).  `ajslice.optimize.candidates` is builder B3's; these tests install the contract stub
`ajslice/tests/_v10_stub_optimizer.py` (contract `Candidate`s from real geometry) so they test the app against the
contract, fast and in little memory — the real optimizer through the app is `tests/blind/test_v10_gui.py`'s.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from ajslice.gui import optimizer as OPT  # noqa: E402
from ajslice.gui import tokens as T  # noqa: E402
from ajslice.optimize.contracts import (DEFAULT_MAX_WIDTH_MM, DEFAULT_PRESET, DEFAULT_TARGET_HEIGHT_MM,  # noqa: E402
                                        INTENT_LABELS, Metrics, OpReport)
from ajslice.tests import _v10_stub_optimizer as STUB  # noqa: E402

from .test_gui_app import load, pump, qapp, settle, slice_and_wait, wait, win  # noqa: E402,F401

MUSHROOM = Path(__file__).resolve().parents[2] / "fixtures" / "optimizer" / "synthetic" / "SYNTH_mushroom.stl"


def real_optimizer() -> bool:
    try:
        m = importlib.import_module("ajslice.optimize.candidates")
        return callable(getattr(m, "optimize", None)) and not getattr(m, "__stub__", False)
    except ImportError:
        return False


@pytest.fixture
def stub(monkeypatch):
    from ajslice.gui import window as W
    monkeypatch.setattr(W, "_OPT_MISSING", {}, raising=False)
    return STUB.install(monkeypatch)


def sliced_mushroom(win, height_um: float = 100.0) -> None:
    load(win, MUSHROOM)
    win.model_card.height.setValue(height_um)
    win.model_card._typed("height")
    settle(win)
    slice_and_wait(win)


def run_sheet(win, height_um: float = 60.0):
    win.open_optimizer()
    sh = win._opt_sheet
    assert sh is not None and sh.isVisible()
    sh.height.setValue(height_um)
    sh.start()
    assert sh.job is not None and sh.cancel.isVisible() and not sh.run.isVisible()
    assert wait(lambda: sh.job is None, 240), sh.progress.text()
    pump(0.1)
    return sh


# --------------------------------------------------------------------------- #
# the heatmap and the scores (Qt-free parts)
# --------------------------------------------------------------------------- #
def test_heatmap_added_warm_removed_cool():
    for theme in ("dark", "light"):
        pal = T.palette(theme)
        c = OPT.heat_vertex_rgba(np.array([10.0, 0.0, -10.0]), theme, hmax=10.0)
        assert np.allclose(c[0], T.rgbaf(pal["axis_x"], 1.0), atol=1e-6)      # added → warm
        assert np.allclose(c[1], T.rgbaf(pal["mesh"], 1.0), atol=1e-6)        # unchanged → the mesh colour
        assert np.allclose(c[2], T.rgbaf(pal["axis_z"], 1.0), atol=1e-6)      # removed → cool
    assert OPT.heat_scale_um(np.array([0.1, -0.2])) == 1.0


def test_score_labels_are_plain():
    m = Metrics(volume_iou=0.962, silhouette_iou={"top": 0.98, "front": 0.95, "side": 0.91}, mean_dist_um=12.0,
                max_dist_um=60.0, volume_ratio=1.1, added_mm3=0.01, removed_mm3=0.0, fail_layers=0, print_time_s=2460.0)
    lines = [t for _, t in OPT.score_lines(m)]
    assert lines[0] == "Printable: 0 failing layers"
    assert "Volume match 96%" in lines                     # the IoU, named a match (QA v1.0 M1)
    assert "Material ×1.10 · nothing removed" in lines     # the material ratio on its own line
    assert "Outline match (top / side) 98% / 91%" in lines
    assert any(t.startswith("Print time ~41 min") for t in lines)
    assert OPT.score_lines(m)[0][0] == "ok"
    basis = OPT.score_basis(m)
    assert any("IoU" in b and b.startswith("Volume match") for b in basis)
    assert any(b.startswith("Material") for b in basis) and any("silhouettes" in b for b in basis)
    r = OPT.changes_rationale(type("C", (), {"ops": [OpReport(op="contour_harmonics", summary="Rim: 48 scallops → 18 "
                                                              "larger ones", details=["amplitude 85 µm"],
                                                              elements_before={"lobes": 48},
                                                              elements_after={"lobes": 18})]})())
    assert r.rows[0] == ("Fewer, larger scallops (F1)", "Rim: 48 scallops → 18 larger ones")
    assert "amplitude 85 µm" in r.bullets and any("lobes 48 → 18" in b for b in r.bullets)


# --------------------------------------------------------------------------- #
# the window
# --------------------------------------------------------------------------- #
def test_without_the_optimizer_the_button_says_why(win, monkeypatch):
    import sys
    from ajslice.gui import window as W
    monkeypatch.setattr(W, "_OPT_MISSING", {}, raising=False)
    monkeypatch.setitem(sys.modules, "ajslice.optimize.candidates", None)     # a build without module's module
    sliced_mushroom(win)
    v = win.inspector.verdict
    assert v.prompt.isVisible() and not v.b_opt.isEnabled()
    assert "not in this build" in v.b_opt.toolTip()
    win.open_optimizer()
    assert getattr(win, "_opt_sheet", None) is None
    assert any("not in this build" in t.text.text() for t in win.toasts.toasts())
    assert not win.a_optimize.isEnabled() and "not in this build" in win.a_optimize.toolTip()


def test_optimizer_sheet_defaults(win, stub):
    sliced_mushroom(win)
    v = win.inspector.verdict
    assert v.prompt.isVisible() and v.b_opt.isEnabled()
    v.b_opt.click()
    sh = win._opt_sheet
    assert sh.isVisible()
    assert [sh.intent.button(k).text() for k in sh.intent.keys()] == [INTENT_LABELS["solid"],
                                                                     INTENT_LABELS["preserve"]]
    # v1.3 (item 6, 2026-11-06): the sheet opens with the Size step's request (the mushroom was sized 100 µm tall),
    # no longer the 500 µm default — "these settings should carry over"
    # v1.3 fix round (2026-11-07), pinned wording changed: "(from the Size step)". Was: .endswith("from Size")
    assert sh.height.value() == pytest.approx(100.0) and sh.size_from.text().endswith("(from the Size step)")
    # v1.4 (item 5 / R12, 2026-11-08): no width limit from nowhere — blank (no limit) unless typed; the Size step never
    # asks for a width. Was: assert sh.width.value() == pytest.approx(DEFAULT_MAX_WIDTH_MM * 1000.0)   # 8,000 µm
    assert sh.width.value() is None and sh.params()["max_width_mm"] is None
    # v1.1 A2 (one active profile): the sheet's preset is the HEADER's — v1.0's own default (DEFAULT_PRESET, 300-LFP)
    # is gone; with 300-LFP set on the header explicitly the sheet follows it
    assert str(sh.preset.currentData()) == str(win.settings.nozzle())
    win.settings.set_nozzle(DEFAULT_PRESET)
    pump(0.05)
    assert str(sh.preset.currentData()) == DEFAULT_PRESET                             # 300-LFP, from the header
    assert not sh.allow.isChecked()                                                   # maintainer: no detail removal
    assert "fail" in sh.source.text() and sh.reason.text()
    sh.height.setText("0")
    sh.height.textEdited.emit("0")
    assert not sh.run.isEnabled() and sh.run.toolTip()                                # an invalid envelope blocks
    sh.close_sheet()


def test_candidates_side_by_side(win, stub):
    sliced_mushroom(win)
    sh = run_sheet(win)
    assert sh.pages.currentIndex() == 1
    cands = sh.candidates
    assert 2 <= len(cands) <= 4
    panes = sh.panes
    assert panes[0].candidate is None and panes[0].title.text().startswith("Before")
    assert len(panes) == 1 + len(cands)
    for pane, c in zip(panes[1:], cands):
        texts = [w.text() for w in pane.findChildren(OPT.StatusLine)]
        assert any(t.startswith("Printable:") for t in texts)
        assert any(t.startswith("Volume match") for t in texts)
        assert any(t.startswith("Material ×") for t in texts)
        assert any(t.startswith("Outline match (top / side)") for t in texts)
        assert pane.changes is not None and not pane.changes.expanded()
        pane.changes.toggle()
        rows = [pane.changes.rows.itemAt(i).widget().text() for i in range(1, pane.changes.rows.count(), 2)]
        assert rows == [r.summary for r in c.ops]                                     # each OpReport.summary
        assert pane.use is not None and pane.use.isEnabled()
        if c.heat is not None and np.nanmax(np.abs(c.heat)) > 0:
            assert pane.md_heat.face_rgba is not None and pane.heat_btn is not None
            legend = [e[2] for e in pane.md_heat.legend]
            assert legend[0].startswith("added material") and legend[2].startswith("removed")
    assert panes[1].property("best") == "true"
    assert "best first" in sh.summary.text()


def test_lattice_variants_are_separate_candidates(win, stub, monkeypatch):
    """Coasters: both lattice variants (Mike: "fewer unit cells … higher thickness" and "smaller unit cells, and a
    greater number") reach the compare as separate candidates."""
    sliced_mushroom(win)
    base = stub.optimize

    def three(source, profile, **kw):
        cs = base(source, profile, **kw)
        a = dataclasses.replace(cs[0], name="Lattice — high utilization",
                                ops=[OpReport(op="lattice_coarsen", params={"variant": "utilization"},
                                              summary="120 holes → 19 larger cells, struts 2 traces")])
        b = dataclasses.replace(cs[0], name="Lattice — fine at scale",
                                ops=[OpReport(op="lattice_coarsen", params={"variant": "fine"},
                                              summary="120 holes → 64 cells, struts 1 trace")])
        return [a, b, cs[-1]]
    monkeypatch.setattr(stub, "optimize", three)
    sh = run_sheet(win)
    names = [p.title.text() for p in sh.panes[1:]]
    assert names[0].endswith("Lattice — high utilization") and names[1].endswith("Lattice — fine at scale")
    assert len(sh.panes) == 4


def export_all(win):
    """v1.1 A1: Export… → Save all to folder (the stub dialogs' folder) once the files and the design STL are ready."""
    win.open_export()
    sheet = win._export_sheet
    assert sheet is not None and sheet.isVisible()
    assert wait(lambda: sheet.bundle is not None and (sheet.r_stl is None or sheet.stl is not None), 120)
    sheet.b_all.click()
    pump(0.2)
    return sheet


def test_use_this_design_saves_a_new_design_and_opens_it(win, stub, tmp_path):
    """v1.1 A1 (Mike: "I shouldnt have to save a permanent file until I do the last export"): Use opens the design IN
    MEMORY (no folder asked, nothing written); Export then saves it as a NEW design — its .lsp, summary, plan.json
    and STL — and the original is never changed.  (v1.0 saved a folder at Use; that behaviour was told to change.)"""
    sliced_mushroom(win)
    src = Path(win.model.path)
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    sh = run_sheet(win)
    cand = sh.candidates[0]
    before = sorted(p for p in tmp_path.rglob("*") if p.is_file() and p.suffix != ".ini")
    sh.panes[1].use.click()
    pump(0.3)
    settle(win)
    ps = win.ps
    assert ps is not None and ps.optimized and ps.optimized["name"] == cand.name and ps.optimized["unsaved"]
    assert ps.plan is cand.result.plan and ps.kind == "stl"
    assert sorted(p for p in tmp_path.rglob("*") if p.is_file() and p.suffix != ".ini") == before   # nothing written
    assert not win.dialogs.folder_path.exists()                                    # no folder asked
    assert win.model is not None and win.model.unsaved and win.model.mesh is cand.mesh
    assert hashlib.sha256(src.read_bytes()).hexdigest() == sha                      # the original is never changed
    assert not sh.isVisible()
    assert win.opt_banner.isVisible() and "not saved" in win.opt_banner._title.text()
    assert "not saved" in win.windowTitle() and "not saved" in win.statusbar_w.model.text()
    # v1.6 work-package (review G11, 2026-11-10): "not saved" is said once — the banner, title and status bar above; the
    # toast names the design
    assert any("is the current design" in t.text.text() for t in win.toasts.toasts())
    sheet = export_all(win)
    names = sorted(p.name for p in win.dialogs.folder_path.iterdir())
    stem = cand.result.plan.name
    assert f"{stem}.stl" in names and f"{stem}.lsp" in names and any(n.endswith("_summary.json") for n in names)
    import json as _json
    summ = _json.loads(next(p for p in win.dialogs.folder_path.iterdir() if p.name.endswith("_summary.json"))
                       .read_text(encoding="utf-8"))
    assert summ.get("optimized", {}).get("name") == cand.name
    assert not win.ps.optimized["unsaved"] and "not saved" not in win.windowTitle()
    sheet.close_sheet()
    # a second Use opens the same design again, in memory (never a folder)
    win.install_candidate(cand, {}, folder=None)
    # the library saves it like any plan
    win.save_to_library("optimized", "Mushroom_opt", "test")
    settle(win)
    assert any("v01" in t.text.text() for t in win.toasts.toasts())


def test_cancel_the_optimizer(win, stub, monkeypatch):
    sliced_mushroom(win)
    from ajslice.progress import Cancelled, ProgressEvent

    def slow(source, profile, *, progress=None, cancel=None, **kw):
        for i in range(400):
            if cancel is not None and cancel():
                raise Cancelled("optimizer cancelled")
            if progress is not None:
                progress(ProgressEvent(stage="slice", message=f"step {i}", fraction=i / 400))
            time.sleep(0.01)
        raise AssertionError("never cancelled")
    monkeypatch.setattr(stub, "optimize", slow)
    win.open_optimizer()
    sh = win._opt_sheet
    sh.start()
    assert wait(lambda: sh.job is not None and sh.job.n_events > 2, 20)
    pump(0.2)
    assert sh.bar.isVisible() and "step" in sh.progress.text()
    sh.cancel.click()
    assert wait(lambda: sh.job is None, 30)
    assert sh.error.isVisible() and "cancelled" in sh.error._text.text().lower()
    assert sh.run.isVisible() and not sh.cancel.isVisible()


# --------------------------------------------------------------------------- #
# v1.0 fix round (blind QA M5, m6, m7, p3, p9)
# --------------------------------------------------------------------------- #
def test_the_design_is_named_after_the_model(win, stub):
    """QA m6: the app passes the model's stem as `name=` → <model>_opt1 (the CLI's names), never a generic one —
    v1.1 A1: the files appear when the design is exported (Use writes nothing)."""
    sliced_mushroom(win)
    sh = run_sheet(win)
    names = [c.result.plan.name for c in sh.candidates]
    assert all(n.startswith("SYNTH_mushroom_opt") for n in names), names
    sh.panes[1].use.click()
    pump(0.3)
    settle(win)
    assert not list(win.dialogs.tmp.rglob("*.lsp"))
    export_all(win)
    lsp = sorted(p.name for p in win.dialogs.folder_path.rglob("*.lsp"))
    assert lsp and all(n.startswith("SYNTH_mushroom_opt") for n in lsp), lsp


def test_after_use_this_design_export_is_next_not_a_reslice(win, stub):
    """QA m7: the optimizer's slice IS the result — the primary button is Export… (no re-slice of the layer-prism
    STL) until a size or a setting is edited.  v1.1 A1: then the app never silently re-slices — it offers "Re-run the
    optimizer with the new settings" or "Slice the optimized shape as is" (v1.0 brought Slice back with a warning)."""
    sliced_mushroom(win)
    sh = run_sheet(win)
    sh.panes[1].use.click()
    pump(0.3)
    settle(win)
    pump(0.2)
    bar = win.inspector.action
    g = win.slice_gate()
    assert g["enabled"] and g["text"] == "Export…" and g.get("action") == "export"
    assert bar.primary.text().startswith("Export") and bar.primary.isEnabled()
    # v1.3 (item 3, 2026-11-07), pinned wording changed: the banner says one line ("… is held in memory — Export
    # writes it."); "already sliced …" is its tooltip. Was: assert "already sliced" in win.opt_banner._text.text()
    assert "held in memory" in win.opt_banner._text.text() and "already sliced" in win.opt_banner.toolTip()
    assert win._stepper_states().get("Review") == "cur"                             # sliced: review / export next
    plan = win.ps.plan
    win.primary()
    pump(0.3)
    assert win.job is None or not win.job.running                                   # nothing re-sliced
    assert win.ps.plan is plan and win._export_sheet is not None and win._export_sheet.isVisible()
    win._export_sheet.close_sheet()
    win.model_card.height.setValue(140.0)                                           # the user edits the size
    win.model_card._typed("height")
    settle(win)
    g = win.slice_gate()
    # v1.2 (item 8, 2026-11-05): the button reads "Slice as is" (buttons ≤ 3 words); same action
    assert g["text"] == "Slice as is" and g.get("action") == "opt_slice"
    assert "re-run the optimizer" in (g.get("note") or "").lower()
    assert win.opt_banner.isVisible() and win.b_opt_rerun.isVisible() and win.b_opt_asis.isVisible()
    assert "changed" in win.opt_banner._title.text()


def test_no_candidate_says_why_at_this_size_and_offers_a_height(win, stub, monkeypatch):
    """QA M5: no candidate → the reason at the envelope (the original's own diagnosis there) and the height that
    keeps the detail — never a dead end."""
    from ajslice.optimize.contracts import Diagnosis, Reason
    sliced_mushroom(win)
    monkeypatch.setattr(stub, "optimize", lambda source, profile, **kw: [])
    det = {"plain": "At this size the scalloped edge (90 scallops, 17 µm apart) is finer than one printed line, so it "
                    "prints as a smooth outline. Keeping 8 scallops needs the part ≈ 0.64 mm tall; all 90 need "
                    "≈ 7.2 mm.",
           "N": 90, "count_min": 8, "height_for_min_mm": 0.64, "height_for_all_mm": 7.2}
    monkeypatch.setattr(stub, "diagnose", lambda res: Diagnosis(
        reasons=[Reason(code="DETAIL", k0=0, k1=max(0, res.plan.n_layers - 1), severity="warn", detail=det)],
        printable=True))
    win.open_optimizer()
    sh = win._opt_sheet
    sh.height.setValue(500.0)
    sh.start()
    assert wait(lambda: sh.job is None, 240)
    pump(0.1)
    assert sh.empty.isVisible()
    from PySide6.QtWidgets import QLabel
    txt = " ".join(w.text() for w in sh.empty.findChildren(QLabel) if w.isVisibleTo(sh.empty))
    assert "At 500 µm tall the scalloped edge" in txt and "no operator" not in txt.lower()
    # v1.3 (item 8, 2026-11-06): an untested height is an estimate, said so, with "Test it" (was "Try 640 µm tall")
    assert sh.empty_try.isVisible() and sh.empty_try.text() == "Test it"
    assert sh.empty_est.text() == "About 640 µm tall may print: estimate — not tested"


def test_the_sheet_says_the_size_its_reason_is_for(win, stub):
    """QA p9 / p3: the header names the sliced size its reason is for; the preset box shows a short label."""
    sliced_mushroom(win)
    win.open_optimizer()
    sh = win._opt_sheet
    # v1.3 (item 3, 2026-11-07), pinned wording changed: the title is ≤ 6 words ("<file> · 100 µm · N of M layers
    # fail"), the full sentence is its tooltip. Was: assert "sliced at 100 µm" in sh.source.text()
    assert "· 100 µm ·" in sh.source.text() and "sliced at 100 µm" in sh.source.toolTip()
    assert sh.reason.text().startswith("At that size")
    # v1.3 fix round (2026-11-07): the note is the size line's tooltip (no line of its own), and the preset's
    # tooltip says "µm" too. Was: assert "this size" in sh.env_note.text(); tip.startswith(… .replace(" µm ", " um "))
    assert "this size" in sh.size_from.toolTip() and not sh.env_note.isVisible()
    lab = sh.preset.currentText()
    tip = sh.preset.itemData(sh.preset.currentIndex(), OPT.Qt.ItemDataRole.ToolTipRole)
    assert "(" not in lab and tip and tip.startswith(lab.split(" · ", 1)[-1])
    assert sh.preset.width() >= sh.preset.minimumSizeHint().width()
