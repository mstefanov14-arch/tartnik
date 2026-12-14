"""
v1.0 (builder B1): progressive disclosure in the desktop inspector (docs/PLAN_v1.0.md §3 A, E).

* the word budget: the default inspector — the verdict (chip, plain headline, FAIL / WARN chips, one plain sentence per
  range, the prompt, the tiles), the layer panel and the action bar — ≤ 60 words, numbers excluded, on the SYNTH tilt30
  result and on the calibration coupon (the tab bar, the workflow stepper and the setup card — the input form — are not
  the result and are not counted);
* every rationale in at most one click: each range's "Why" dropdown has a heading, key–value rows and a muted Basis
  block, and no paragraph over ~40 words; Engineering detail opens them all and is remembered;
* "Slice as is / Optimize for AJ…" after a slice with FAIL layers, not after an OK slice, not for a structure;
* the v0.8 detail stays reachable (inside the collapsed Details).
"""
from __future__ import annotations

import html
import re

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QAbstractButton, QLabel  # noqa: E402

from ajslice.gui.widgets import DETAIL, ParaLabel, StatusLine, WhyDropdown  # noqa: E402
from ajslice.ui import plain as P  # noqa: E402

from .test_gui_app import FIX, TILT30, load, pump, qapp, settle, slice_and_wait, wait, win  # noqa: E402,F401

#: work-package (2026-11-14; brief work-package, T-d, maintainer "Keep the plan" recorded date): one window for this module, reset
#: between tests, and the app's slices shared (test_gui_app.win, ajslice/tests/test_v17_t4.py)
SHARED_WINDOW = True

OK_MODEL = FIX / "SYNTH_bowl60_w50_h100.stl"
BUDGET = 60


def _in_whatif(w) -> bool:
    from ajslice.gui.inspector import SensitivityLine
    while w is not None:
        if isinstance(w, SensitivityLine):
            return True
        w = w.parentWidget()
    return False


def shown_texts(root, rel, *, whatif: bool = False) -> list[str]:
    """Every text on screen under `root`: labels (a ParaLabel by what it shows) and button captions — without the
    v1.6 what-if line (`whatif=False`) or only it (`whatif=True`)."""
    out = []
    for lbl in root.findChildren(QLabel):
        if lbl.isVisible() and lbl.isVisibleTo(rel) and lbl.text() and _in_whatif(lbl) == whatif:
            t = " ".join(lbl.paragraphs()) if isinstance(lbl, ParaLabel) else lbl.text()
            out.append(html.unescape(re.sub(r"<[^>]+>", " ", t)))
    for b in root.findChildren(QAbstractButton):
        if b.isVisible() and b.text() and _in_whatif(b) == whatif:
            out.append(b.text())
    return out


#: v1.6.0 (dated test edit, 2026-11-12): the what-if line under a verdict at an assumed layer height or angle (work-package,
#: maintainer Q6 "yes": "If the layer is 1.7–2.3 µm and the angle 35–45°: …") is counted on its own, not in the 60 — work-package
#: specified it after this budget was set and it alone takes 8–11 of the 60 (open for maintainer: docs/qa/FOLLOWUPS_v1.6.1.md)
WHATIF_BUDGET = 12


def default_words(win) -> tuple[int, list[str]]:
    ins = win.inspector
    texts = (shown_texts(ins.verdict, ins) + shown_texts(ins.layer, ins) + shown_texts(ins.action, ins)
             + (shown_texts(ins.stale, ins) if ins.stale.isVisible() else []))
    whatif = shown_texts(ins.verdict, ins, whatif=True)
    assert sum(P.word_count(t) for t in whatif) <= WHATIF_BUDGET, whatif
    return sum(P.word_count(t) for t in texts), texts


def generate(win, kind: str) -> None:
    win.set_source("param")
    win.struct_card.kind.set_current(kind, emit=True)
    pump(0.02)
    win.generate()
    settle(win)


# --------------------------------------------------------------------------- #
# the word budget
# --------------------------------------------------------------------------- #
def test_default_inspector_is_60_words_or_fewer_on_tilt30(win):
    load(win, TILT30)
    slice_and_wait(win)
    pump(0.1)
    n, texts = default_words(win)
    assert n <= BUDGET, (n, texts)
    v = win.inspector.verdict
    assert v.chip._word.text() == "FAIL" and "layers fail" in v.headline.text()
    assert v.layer_chips["fail"].isVisible() and v.layer_chips["fail"].text().endswith("fail")
    assert v.line_views and v.line_views[0].sentence.isVisible()
    assert v.line_views[0].sentence.text().count(".") >= 1          # one plain sentence
    assert not v.details.expanded() and not v.line_views[0].why.expanded()


def test_default_inspector_is_60_words_or_fewer_on_the_coupon(win):
    generate(win, "coupon")
    pump(0.1)
    n, texts = default_words(win)
    assert n <= BUDGET, (n, texts)
    assert win.inspector.verdict.info_banner.isVisible()             # "The coupon is meant to fail in places."
    assert "fail in places" in win.inspector.verdict.info_banner._text.text()
    assert "Expected on the coupon" in win.inspector.verdict.info_banner.toolTip()


# --------------------------------------------------------------------------- #
# the dropdowns
# --------------------------------------------------------------------------- #
def _paragraphs(d: WhyDropdown) -> list[str]:
    out = []
    for lbl in d.body_frame.findChildren(QLabel):
        if not lbl.text():
            continue
        if isinstance(lbl, ParaLabel):
            out += lbl.paragraphs()
        else:
            out.append(html.unescape(re.sub(r"<[^>]+>", " ", lbl.text())))
    return out


def test_every_range_dropdown_has_heading_rows_and_basis(win):
    load(win, TILT30)
    slice_and_wait(win)
    v = win.inspector.verdict
    assert v.line_views
    if v.more.isVisible():
        v.more.set_expanded(True)                    # the WARN lines wait under "N more" beside FAIL lines
    for lv in v.line_views:
        d = lv.why
        assert not d.expanded()
        d.toggle()                                                  # one click
        assert d.expanded() and d.body_frame.isVisible()
        assert d.heading.text().startswith("Why layer")
        assert d.rows.count() >= 6                                  # ≥ 3 key–value rows (key + value labels)
        keys = [d.rows.itemAt(i).widget().text() for i in range(0, d.rows.count(), 2)]
        assert {"Where", "Layers", "Checks", "Limit"} <= set(keys)
        vals = [d.rows.itemAt(i).widget() for i in range(1, d.rows.count(), 2)]
        assert all(w.property("role") == "kv-val" for w in vals)    # numbers in mono
        assert d.basis_frame.isVisible() and d.basis.count() >= 1   # the muted Basis block, last
        body = d.body_frame.layout()
        assert body.indexOf(d.basis_frame) == body.count() - 1
        paras = _paragraphs(d)
        assert all(P.word_count(p, numbers=True) <= P.MAX_PARA_WORDS for p in paras), paras


def test_layer_dropdown_holds_the_explanation_formatted(win):
    load(win, TILT30)
    slice_and_wait(win)
    k = win.ps.ranges[0].k0 + 5
    win.go_layer(k)
    assert wait(lambda: win.inspector.layer.title.text() == f"Layer {k:,}", 5)
    lp = win.inspector.layer
    assert lp.sentence.isVisible() and lp.sentence.text().endswith(".")
    assert "Why does layer" in lp.question.text() and lp.question.isVisible()
    assert not lp.text.isVisibleTo(lp)                               # the v0.8 text: one click away
    lp.why.toggle()
    assert lp.text.isVisible()
    assert all(P.word_count(p, numbers=True) <= P.MAX_PARA_WORDS for p in lp.text.paragraphs())
    # the open state follows the layer (you scrub with the explanation open)
    win.go_layer(k + 1)
    assert wait(lambda: lp.title.text() == f"Layer {k + 1:,}", 5)
    assert lp.why.expanded()


def test_engineering_detail_opens_everything_and_is_remembered(win):
    load(win, TILT30)
    slice_and_wait(win)
    ins = win.inspector
    try:
        win.a_detail.trigger()
        assert DETAIL["on"] and win.a_detail.isChecked()
        assert ins.verdict.details.expanded() and all(lv.why.expanded() for lv in ins.verdict.line_views)
        assert ins.layer.ranges_sec.expanded()
        assert str(win.prefs.get("ui/engineering")) == "1"
        n, _ = default_words(win)
        assert n > BUDGET                                           # the full rationale is there
        # v1.3 (item 3, 2026-11-07), pinned wording changed: the app's own counts say so ("counted by Tartnik"), never
        # "(ours)". Was: assert "ours" in ins.verdict.counts.text()
        assert "counted by Tartnik" in ins.verdict.counts.text() and "(ours)" not in ins.verdict.counts.text()
        assert ins.verdict.counts.isVisible()
        win.a_detail.trigger()
        assert not DETAIL["on"] and not ins.verdict.details.expanded()
        assert str(win.prefs.get("ui/engineering")) == "0"
    finally:
        win.set_engineering(False)


def test_v08_detail_stays_reachable_in_the_details(win):
    generate(win, "pad")
    v = win.inspector.verdict
    lines = [w.text() for w in v.details.findChildren(StatusLine)]
    assert any("not confirmed by you" in t for t in lines)          # the v0.8 check line, collapsed
    # v1.3 (item 3, 2026-11-07), pinned wording changed: the time basis says "Est." / "(est.)", never "(ours)".
    # Was: assert "(ours)" in v.time_line.text()
    assert v.time_line.text().startswith("Est. ") and "(ours)" not in v.time_line.text()
    assert not v.details.expanded()
    v.details.set_expanded(True)                                    # one click
    assert v.time_line.isVisible() and v.counts.isVisible()


# --------------------------------------------------------------------------- #
# Slice as is / Optimize for AJ…
# --------------------------------------------------------------------------- #
def test_optimize_prompt_after_a_fail_slice_not_after_an_ok_one(win):
    load(win, TILT30)
    slice_and_wait(win)
    v = win.inspector.verdict
    assert v.prompt.isVisible()
    assert v.prompt_text.text() == P.optimize_reason("ANGLE")
    assert v.b_as_is.isVisible() and v.b_opt.isVisible()
    from ajslice.gui.window import optimizer_available
    ok, why = optimizer_available()
    assert v.b_opt.isEnabled() == ok
    if not ok:
        assert "not in this build" in v.b_opt.toolTip()             # disabled with its reason, never a fake control
    win.slice_as_is()
    assert not v.prompt.isVisible() and win.ps.prompt_hidden
    assert any("Kept as sliced" in t.text.text() for t in win.toasts.toasts())
    win.reset()
    load(win, OK_MODEL)
    slice_and_wait(win)
    assert not any(str(getattr(s.severity, "value", s.severity)).lower() == "fail" for s in win.ps.statuses)
    assert not win.inspector.verdict.prompt.isVisible()


def test_no_optimize_prompt_for_a_structure(win):
    generate(win, "coupon")                                         # FAILs by design: a structure is not redesigned
    assert not win.inspector.verdict.prompt.isVisible()


def test_layer_chips_and_range_links_go_to_layers(win):
    load(win, TILT30)
    slice_and_wait(win)
    v = win.inspector.verdict
    win.go_layer(150)
    assert wait(lambda: win.ws.layer() == 150, 5)
    v.layer_chips["fail"].click()
    from ajslice.gui import adapters as A
    assert wait(lambda: win.ws.layer() == A.first_layer_of(win.ps.statuses, "fail"), 5)
    win.go_layer(150)
    assert wait(lambda: win.ws.layer() == 150, 5)
    v.line_views[0].sentence.linkActivated.emit(f"k:{v.line_views[0].line.k0}")
    assert wait(lambda: win.ws.layer() == v.line_views[0].line.k0, 5)


# --------------------------------------------------------------------------- #
# v1.0 fix round (blind QA M5, p7)
# --------------------------------------------------------------------------- #
CUP_DETAIL = {"plain": "At this size the scalloped edge (24 scallops, 66 µm apart) is finer than one printed line, so "
                       "it prints as a smooth outline. Optimizing keeps 6 larger scallops; all 24 need the part ≈ 1.9 "
                       "mm tall.", "N": 24, "period_um": 65.6, "depth_um": 47.68, "p_min_um": 245.6,
              "printable_count": 6, "count_min": 6, "height_for_min_mm": 0.468, "height_for_all_mm": 1.873,
              "height_mm": 0.5}


def test_a_lost_detail_is_a_warning_with_its_numbers_and_the_optimize_offer(win):
    """QA M5: an OK slice whose design detail (a scalloped edge) is finer than one printed line says so — one WARN
    sentence in the verdict, the numbers one click away, Optimize offered (`candidates.diagnose(result).reasons`,
    code DETAIL)."""
    from ajslice.optimize.contracts import Reason
    load(win, OK_MODEL)
    slice_and_wait(win)
    ps = win.ps
    assert not win.inspector.verdict.prompt.isVisible()
    n = ps.plan.n_layers
    ps.reasons = [Reason(code="DETAIL", k0=0, k1=n - 1, severity="warn", detail=dict(CUP_DETAIL),
                         suggested_ops=("contour_harmonics",))]
    win._show_verdict()
    pump(0.05)
    v = win.inspector.verdict
    assert v.chip._word.text() == "WARN" and "loses a detail" in v.headline.text()
    lv = [x for x in v.line_views if x.line.code == "DETAIL"]
    assert len(lv) == 1 and lv[0].sentence.isVisible()
    assert "scalloped edge" in lv[0].sentence.text() and "smooth outline" in lv[0].sentence.text()
    assert v.prompt.isVisible() and v.prompt_text.text() == P.optimize_reason("DETAIL")
    n_words, texts = default_words(win)
    assert n_words <= BUDGET, (n_words, texts)
    d = lv[0].why
    assert not d.expanded()
    d.toggle()
    keys = [d.rows.itemAt(i).widget().text() for i in range(0, d.rows.count(), 2)]
    assert {"Where", "Scallops", "Apart", "Keep all 24"} <= set(keys)


def test_the_diagnosis_runs_in_the_background_after_an_stl_slice(win, monkeypatch):
    from ajslice.optimize.contracts import Diagnosis, Reason
    from ajslice.tests import _v10_stub_optimizer as STUB
    from ajslice.gui import window as W
    monkeypatch.setattr(W, "_OPT_MISSING", {}, raising=False)
    mod = STUB.install(monkeypatch)
    seen = []

    def diagnose(res):
        seen.append(res)
        return Diagnosis(reasons=[Reason(code="DETAIL", k0=0, k1=res.plan.n_layers - 1, severity="warn",
                                         detail=dict(CUP_DETAIL))], printable=True)
    monkeypatch.setattr(mod, "diagnose", diagnose)
    load(win, OK_MODEL)
    slice_and_wait(win)
    assert wait(lambda: win.ps.reasons is not None, 30)
    pump(0.1)
    assert seen and seen[0] is win.ps.result
    assert any(x.line.code == "DETAIL" for x in win.inspector.verdict.line_views)


def test_before_a_slice_the_setup_card_is_short(win):
    """QA p7: model loaded → the size card shows the values and the actions; the suggestion's method, "in use", why
    and print time sit behind ⓘ."""
    load(win, TILT30)
    pump(0.2)
    mc = win.model_card
    assert mc.sugg.isVisible() and P.word_count(re.sub(r"<[^>]+>", " ", mc.sugg.text())) <= 6
    assert not mc.in_use.isVisible() and not mc.why.isVisible()
    title, paras = mc.sugg_info.content()
    assert mc.sugg_info.isVisible() and paras and any("print time" in p.lower() for p in paras)
    texts = shown_texts(win.inspector, win.inspector)
    assert sum(P.word_count(t) for t in texts) <= BUDGET, texts
