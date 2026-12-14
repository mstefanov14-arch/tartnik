"""
Blind QA (v1.0) — the desktop app's v1.0 promises (docs/PLAN_v1.0.md §3 A, B, C, D, E, G6):

* the default inspector is critical-only (≈ 60 words or fewer, numbers excluded), every rationale one click away,
  the dropdowns formatted for reading (no paragraph over 40 words), Engineering detail opens them all;
* the print playback runs at ONE constant on-screen speed in the real print order (the emitted .lsp), and its
  coverage chip agrees with our own bead geometry;
* the parametric additions (pad pitch, wavy trim, coupon pitch row, joint coupon) reach the generators, and every
  new control does something.

Driven through the real MainWindow / Workspace (test_v08_gui_common): offscreen by default, real GL under xvfb.
"""
from __future__ import annotations

import csv
import io
import json
import re

import numpy as np
import pytest

from ajslice.tests.blind.test_v08_gui_common import (TILT30, click_slice, close_window, load, make_window,  # noqa
                                                    pump, settle, wait)
from ajslice.tests.blind.test_v10_common import bead_union, coverage_of, lsp_layer_entities, preset

from PySide6.QtCore import SIGNAL  # noqa: E402
from PySide6.QtWidgets import QAbstractButton, QLabel  # noqa: E402


@pytest.fixture
def win(tmp_path):
    w = make_window(tmp_path, size=(1920, 1080))
    yield w
    close_window(w)


def _in_whatif(w) -> bool:
    """v1.6.0 (dated edit by the orchestrator, 2026-11-12): the what-if line under a verdict at an assumed layer height
    or angle (v1.6 WP-P, Mike Q6 "yes") is counted on its own (≤ 12 words), not in the 60 — WP-P specified it after
    this budget was set and it alone takes 8–11 words (open for Mike: docs/qa/FOLLOWUPS_v1.6.1.md)."""
    from ajslice.gui.inspector import SensitivityLine
    while w is not None:
        if isinstance(w, SensitivityLine):
            return True
        w = w.parentWidget()
    return False


def _visible_words(widget) -> tuple[int, list[str]]:
    from ajslice.ui.plain import word_count
    texts, whatif = [], []
    for lbl in widget.findChildren(QLabel):
        if lbl.isVisibleTo(widget) and lbl.text().strip() and lbl.width() > 0:
            (whatif if _in_whatif(lbl) else texts).append(re.sub(r"<[^>]+>", " ", lbl.text()).replace("&nbsp;", " "))
    assert word_count(" ".join(whatif)) <= 12, whatif
    return word_count(" ".join(texts)), texts


def _whys(win):
    from ajslice.gui.widgets import WhyDropdown
    return [w for w in win.inspector.findChildren(WhyDropdown) if not w.isHidden()]


def _fail_result(win):
    load(win, TILT30)
    click_slice(win)
    first = win.ps.ranges[0].k0 if win.ps.ranges else 0
    win.go_layer(int(first))
    settle(win)


# --------------------------------------------------------------------------- #
# A. progressive disclosure
# --------------------------------------------------------------------------- #
def test_default_inspector_is_critical_only(win):
    _fail_result(win)
    n, texts = _visible_words(win.inspector)
    assert n <= 60, (n, texts)
    assert all(not w.expanded() for w in _whys(win)), "a Why dropdown is open by default"


def test_every_rationale_is_one_click_away(win):
    _fail_result(win)
    whys = _whys(win)
    assert whys, "no Why dropdown on a FAIL result"
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    for w in whys:
        win.inspector.verdict.ensureWidgetVisible(w) if hasattr(win.inspector.verdict, "ensureWidgetVisible") else None
        QTest.mouseClick(w.head, Qt.MouseButton.LeftButton)          # ONE click on the header
        pump(0.05)
        assert w.expanded() and w.body_frame.isVisibleTo(w), "one click did not open the rationale"
        QTest.mouseClick(w.head, Qt.MouseButton.LeftButton)
        pump(0.05)
        assert not w.expanded()


def test_fail_sentence_names_only_failing_layers(win):
    """The verdict says "199 of 200 layers fail"; a FAIL sentence "Layers a–b: …" must not claim more layers than
    fail (SYNTH tilt30: layer 0 is WARN · OVERHANG only)."""
    _fail_result(win)
    st = {s.k: s.severity for s in win.ps.statuses}
    for lv in win.inspector.verdict.line_views:
        if getattr(lv, "line", None) is None or lv.line.severity != "fail":
            continue
        txt = re.sub(r"<[^>]+>", "", " ".join(l.text() for l in lv.findChildren(QLabel)))
        for a, b in re.findall(r"Layers? (\d+)(?:[–-](\d+))?", txt):
            k0, k1 = int(a), int(b or a)
            not_fail = [k for k in range(k0, k1 + 1) if st.get(k) != "fail"]
            assert not not_fail, f"'{txt.strip()[:80]}' includes non-FAIL layers {not_fail[:5]}"


def test_dropdown_paragraphs_are_short(win):
    from ajslice.ui.plain import word_count
    _fail_result(win)
    win.set_engineering(True, save=False)
    pump(0.2)
    long = []
    for w in _whys(win):
        for lbl in w.body_frame.findChildren(QLabel):
            t = None
            shown = lbl.paragraphs() if hasattr(lbl, "paragraphs") else re.split(r"\n\s*\n|</p>", lbl.text())
            for para in shown:
                para = re.sub(r"<[^>]+>", " ", para)
                if word_count(para, numbers=True) > 40:
                    long.append((word_count(para, numbers=True), type(lbl).__name__, para.strip()))
            del t
    assert not long, long[:3]


def test_engineering_detail_opens_every_dropdown_and_closes_them_again(win):
    _fail_result(win)
    win.set_engineering(True, save=False)
    pump(0.2)
    assert all(w.expanded() for w in _whys(win))
    win.set_engineering(False, save=False)
    pump(0.2)
    assert not any(w.expanded() for w in _whys(win))


def test_slice_as_is_and_optimize_buttons_are_real(win):
    _fail_result(win)
    v = win.inspector.verdict
    assert v.prompt.isVisible(), "no Slice as is / Optimize prompt after a FAIL slice"
    if v.b_opt.isEnabled():
        v.b_opt.click()
        pump(0.3)
        sh = getattr(win, "_opt_sheet", None)
        assert sh is not None and sh.isVisible(), "Optimize for AJ… opened nothing"
        sh.close_sheet()
        pump(0.1)
    v.b_as_is.click()
    pump(0.2)
    assert not v.prompt.isVisible()


# --------------------------------------------------------------------------- #
# B. print playback + coverage
# --------------------------------------------------------------------------- #
def _pad(win, pitch="group", d=1.0):
    win.set_source("param")
    pump(0.1)
    sc = win.struct_card
    sc.kind.set_current("pad", emit=True)
    sc.pad_d.setValue(d)
    sc.pitch_mode.set_current(pitch, emit=True)
    sc._edited()
    win.generate()
    settle(win)
    win.ws.set_mode("layer")
    win.ws.set_print_mode(True)
    pump(0.3)


def test_playback_moves_the_same_distance_every_tick(win):
    _pad(win)
    ws = win.ws
    ws.print_seek(0.0)
    ws.tick_log.clear()
    for _ in range(40):
        ws._pplaying = True
        ws._print_tick()
    s = [t[0] for t in ws.tick_log]
    ds = np.diff(s)
    assert len(ds) >= 30
    assert np.allclose(ds, ds[0], rtol=1e-9), ds[:5]


def test_playback_on_screen_speed_does_not_change_with_zoom(win):
    _pad(win)
    ws = win.ws
    from ajslice.gui import playback as PB
    a = PB.step_um(ws.um_per_px(), 1.0) / ws.um_per_px()
    ws.layer_view.vb.scaleBy((0.5, 0.5))
    pump(0.1)
    b = PB.step_um(ws.um_per_px(), 1.0) / ws.um_per_px()
    assert a == pytest.approx(b)


def test_playback_order_is_the_lsp_order(win, tmp_path):
    """The strokes play in the order the emitted .lsp prints them (coupon layer 1: many features, nearest order)."""
    win.set_source("param")
    win.struct_card.kind.set_current("coupon", emit=True)
    pump(0.1)
    win.generate()
    settle(win)
    from ajslice.lisp import emit_lisp
    plan = win.ps.plan
    res = emit_lisp(plan, tmp_path)
    ents = lsp_layer_entities(res.text, 1)
    win.ws.set_mode("layer")
    win.ws.set_print_mode(True)
    win.go_layer(1)
    settle(win)
    pump(0.3)
    from ajslice.gui import playback as PB
    strokes, _src, _err = PB.sequence(plan, 1)
    played = [(s.kind, tuple(np.round(s.pts[0] / 1000.0, 4))) for s in strokes if s.kind in ("path", "drop")]
    assert len(played) == len(ents), (len(played), len(ents))
    for i, ((k1, p1), (k2, p2)) in enumerate(zip(played, ents)):
        assert k1 == k2, (i, k1, k2)
        if k1 == "path":
            # a path may be printed from either end; the .lsp lists it in print direction
            assert np.hypot(p1[0] - p2[0], p1[1] - p2[1]) < 2e-4, (i, p1, p2)


@pytest.mark.parametrize("pitch", ["group", "auto"])
def test_coverage_chip_agrees_with_our_own_beads(win, pitch):
    from shapely.geometry import Point
    _pad(win, pitch)
    st = win.ws.print_state()
    if st["coverage"] is None:
        win.ws.coverage_now()
        st = win.ws.print_state()
    cv = st["coverage"]
    assert cv and cv["available"], st
    plan = win.ps.plan
    ours, gap = coverage_of(Point(0, 0).buffer(0.5, quad_segs=256), bead_union(plan, 0), plan.profile.line_width_mm)
    assert cv["coverage"] == pytest.approx(ours, abs=0.005), (cv, ours)
    assert cv["largest_gap_um"] == pytest.approx(gap, abs=3.0), (cv, gap)


def test_coverage_chip_on_a_coupon_layer_agrees_with_our_own_beads(win):
    win.set_source("param")
    win.struct_card.kind.set_current("coupon", emit=True)
    pump(0.1)
    win.generate()
    settle(win)
    win.ws.set_mode("layer")
    win.ws.set_print_mode(True)
    win.go_layer(1)
    settle(win)
    win.ws.coverage_now()
    cv = win.ws.print_state()["coverage"]
    plan = win.ps.plan
    design = plan.design[1]
    ours, gap = coverage_of(design, bead_union(plan, 1), plan.profile.line_width_mm)
    assert cv["coverage"] == pytest.approx(ours, abs=0.01), (cv, ours)


# --------------------------------------------------------------------------- #
# C / D / G6 in the app
# --------------------------------------------------------------------------- #
def test_pad_pitch_modes_reach_the_generator(win):
    sc = win.struct_card
    _pad(win, "auto")
    a = win.ps.plan
    info = getattr(a, "pad_pitch_info", None)
    assert info and info.get("dense"), info
    _pad(win, "group")
    assert "100 um/rev" in win.ps.plan.scale_note
    win.ws.set_print_mode(False)
    sc.pitch_mode.set_current("value", emit=True)
    sc.pad_pitch.setValue(70.0)
    sc._edited()
    win.generate()
    settle(win)
    assert "70 um/rev" in win.ps.plan.scale_note, win.ps.plan.scale_note


def test_wavy_trim_box_reaches_the_generator(win):
    win.set_source("param")
    sc = win.struct_card
    sc.kind.set_current("wavy", emit=True)
    sc.wavy_d.setValue(2.0)
    sc._edited()
    win.generate()
    settle(win)
    assert "trimmed" in win.ps.plan.scale_note
    sc.wavy_trim.setChecked(False)
    pump(0.1)
    win.generate()
    settle(win)
    assert "trimmed" not in win.ps.plan.scale_note


def test_coupon_pitch_row_field_reaches_the_coupon(win):
    win.set_source("param")
    sc = win.struct_card
    sc.kind.set_current("coupon", emit=True)
    assert sc.cp_pitches is not None, "no pad pitch row field"
    sc.cp_pitches.setText("45, 90")
    sc._edited()
    win.generate()
    settle(win)
    ids = {pf.layer_name for pf in win.ps.plan.paths}
    assert "CAL_Q" in ids
    rows = list(csv.DictReader(io.StringIO(win.struct_card.coupon["csv"])))
    q = sorted({r["feature_id"] for r in rows if r["group"] == "pitch"})
    assert q == sorted(["Q45x1", "Q45x4", "Q90x1", "Q90x4"]), q


def test_joint_coupon_in_the_app_uses_300_lfp_like_the_cli(win):
    """PLAN §2: "The optimizer and the joint coupon use it [300-LFP] by default" — the CLI does; the app's
    Parametric → Joint coupon with default settings must produce the same coupon.
    v1.1 A2 (one active profile): the app builds it on the HEADER's preset, so 300-LFP is set there explicitly."""
    win.set_source("param")
    win.settings.set_nozzle("300-LFP")
    win.struct_card.kind.set_current("joint", emit=True)
    pump(0.1)
    win.generate()
    settle(win)
    assert win.ps is not None and win.ps.plan.name == "Joint_Coupon"
    assert str(win.ps.plan.profile.nozzle_um) == "300-LFP", win.ps.plan.profile.nozzle_um


def test_joint_coupon_in_the_app_sheet_map_fit_round_trip(win, tmp_path):
    win.set_source("param")
    sc = win.struct_card
    sc.kind.set_current("joint", emit=True)
    pump(0.1)
    win.generate()
    settle(win)
    assert sc.b_sheet.isEnabled() and sc.b_map.isEnabled()
    sc.b_sheet.click()
    sc.b_map.click()
    pump(0.2)
    saved = {p.name: p for p in win.dialogs.saved}
    sheet = next(p for n, p in saved.items() if n.endswith(".csv"))
    assert next(p for n, p in saved.items() if n.endswith(".png")).read_bytes()[:4] == b"\x89PNG"
    rows = list(csv.DictReader(io.StringIO(sheet.read_text("utf-8"))))
    for r in rows:
        g = float(r["gap_um"])
        r["measured"] = {"gap_open": "yes" if g >= 80 else "no", "released": "yes",
                         "arch_stood": "yes"}.get(r["measure"], "")
    filled = tmp_path / "filled.csv"
    with filled.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    win.dialogs.opens.append(str(filled))
    sc.b_load.click()
    pump(0.2)
    assert sc.b_fit.isEnabled()
    sc.b_fit.click()
    pump(0.3)
    assert sc.fit_result() is not None, "the joint fit produced nothing"
    sc.b_preset.click()
    pump(0.2)
    table = json.loads(win.dialogs.saved[-1].read_text("utf-8"))
    entry = table["presets"][sc.pid.text().strip() or "300-measured"]
    assert entry["joint_min_gap_um"] == pytest.approx(80.0)
    # the table loads as a preset table (AJSLICE_NOZZLES) and the profile carries the fitted gap
    from ajslice.tests.blind.test_v10_common import cli
    p = tmp_path / "t.json"
    p.write_text(json.dumps(table), encoding="utf-8")
    r = cli("params", "--nozzle", sc.pid.text().strip() or "300-measured", env={"AJSLICE_NOZZLES": str(p)})
    assert r.returncode == 0, r.stderr[-400:]


# --------------------------------------------------------------------------- #
# no fake controls in what v1.0 added
# --------------------------------------------------------------------------- #
_SIGS = ("clicked()", "clicked(bool)", "toggled(bool)", "pressed()", "released()")


def _connected(obj) -> bool:
    return any(obj.receivers(SIGNAL(s)) > 0 for s in _SIGS)


def test_every_new_control_does_something(win):
    _fail_result(win)
    win.open_optimizer()
    pump(0.3)
    sh = win._opt_sheet
    roots = [sh, win.inspector.verdict]
    win.ws.set_mode("layer")
    win.ws.set_print_mode(True)
    pump(0.2)
    roots.append(win.ws.printbar)
    dead, silent = [], []
    for root in roots:
        for b in root.findChildren(QAbstractButton):
            if not b.isVisibleTo(root):
                continue
            if b.isEnabled() and not _connected(b) and not b.isCheckable() and not getattr(b, "menu", lambda: None)() and b.group() is None:
                dead.append((type(root).__name__, b.text() or b.toolTip() or b.objectName()))
            if not b.isEnabled() and not b.toolTip():
                silent.append((type(root).__name__, b.text() or b.objectName()))
    assert not dead, dead
    assert not silent, silent


# --------------------------------------------------------------------------- #
# E. the optimizer sheet: scores in plain words, Use this design
# --------------------------------------------------------------------------- #
def test_volume_score_does_not_call_added_material_a_loss():
    """Mike: "more material and thicker walls is fine" and "the overall volume is key". A candidate that only ADDS
    material (nothing removed, volume IoU 0.56 because the original is 56 % of the new part) must not read
    "Volume kept 56%" — every bit of the original volume is still there."""
    from ajslice.gui.optimizer import score_lines
    from ajslice.optimize.contracts import Metrics
    m = Metrics(volume_iou=0.56, silhouette_iou={"top": 1.0, "front": 0.66, "side": 0.66}, mean_dist_um=27.0,
                max_dist_um=150.0, volume_ratio=1.78, added_mm3=0.0015, removed_mm3=0.0, fail_layers=0)
    text = " | ".join(t for _, t in score_lines(m))
    assert not re.search(r"Volume kept 56\s*%", text), text


def test_use_this_design_names_the_files_after_the_model(win):
    """The CLI names a candidate <model>_opt1; the app's Use this design must not write a generic command name that
    collides between models (AutoCAD runs the .lsp by its command name)."""
    from ajslice.tests.blind.test_v10_common import OPT_FIX
    load(win, OPT_FIX / "SYNTH_mushroom.stl")
    win.model_card.height.setValue(100.0)
    win.model_card._typed("height")
    settle(win)
    click_slice(win)
    win.open_optimizer()
    pump(0.3)
    sh = win._opt_sheet
    sh.height.setValue(120.0)
    sh.start()
    assert wait(lambda: sh.job is None, 900)
    pump(0.5)
    pane = next(p for p in sh.panes if p.candidate is not None)
    pane.use.click()
    pump(0.5)
    settle(win)
    assert getattr(win.ps, "optimized", None), "the design is not the current result"
    # v1.1 A1 (maintainer: "I shouldnt have to save a permanent file until I do the last export"): Use writes nothing —
    # the files appear on Export (v1.0 wrote them at Use; that behaviour was told to change)
    assert not list(win.dialogs.tmp.rglob("*.lsp"))
    win.open_export()
    xs = win._export_sheet
    assert wait(lambda: xs.bundle is not None and (getattr(xs, "r_stl", None) is None or xs.stl is not None), 120)
    xs.b_all.click()
    pump(0.3)
    lsp = sorted(p.name for p in (win.dialogs.folder_path).rglob("*.lsp"))
    assert lsp and all(n.startswith("SYNTH_mushroom") for n in lsp), lsp
