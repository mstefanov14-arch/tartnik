"""
ajslice.gui.inspector — the right panel (v0.8; docs/GUI.md §2).

Tabs *Inspect · Flags · Lean · Notes* over a fixed **action bar** (estimate + the primary Slice / Generate; the
progress card while slicing; the inline large-slice confirmation).  *Inspect* is a vertical split: the summary
(workflow stepper, the setup card the window puts in `setup_stack`, the verdict, tiles and checks) above the layer
inspector (layer k, why it is flagged, spots, other flags, the failure ranges), so the explanation stays on screen
while the layer moves.

The inspector draws what it is given (adapters.Verdict, adapters.LayerView, H tables); the window owns the state.
"""
from __future__ import annotations

import json
from typing import Any, Optional, Sequence

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QCheckBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QMenu, QPlainTextEdit, QProgressBar,
                               QScrollArea, QSizePolicy, QSplitter, QTabWidget, QToolButton,
                               QVBoxLayout, QWidget)

from ..progress import STAGES
from ..services import helpers as H
from ..services import jobs as J
from ..services.plain import split_para
from . import adapters as A
from . import style as S
from . import tokens as T
from .widgets import ProgressBar
from .widgets import (DETAIL, Banner, Button, Card, CollapsibleSection, CurrentStack, DataTable, IconButton,
                      LayerChip, MetricTile, ParaLabel, RowsModel, StatusChip, StatusLine, Stepper, WhyDropdown,
                      clear_layout, label, overline, set_prop, split_line)

SP = T.SPACE


def _scroll(widget: QWidget) -> QScrollArea:
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.setFrameShape(QFrame.Shape.NoFrame)
    sa.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    sa.setWidget(widget)
    return sa


def sev_colours() -> dict[str, str]:
    p = S.pal()
    return {s: p[f"{s}_text"] for s in ("ok", "warn", "fail", "info")}


# --------------------------------------------------------------------------- #
# the empty state of the STL source
# --------------------------------------------------------------------------- #
class OpenCard(Card):
    """The STL source without a model: what ajslice does, Open (secondary — the workspace's empty state carries the
    primary call to action), the recent files."""

    openRequested = Signal()
    recentRequested = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__("Model", parent=parent)
        # v1.4 (R22): one empty message per screen — the workspace's card says "Open a model" with its button and the
        # drop hint; this card only says the step is waiting, and lists the recent files
        intro = label("No model yet — open one to start.", "muted", wrap=True)
        intro.setToolTip("STL → layers → fabrication checks → AutoLISP (.lsp) for the AJ300 (AutoCAD + VMTools write "
                         "the .prg). File units are read as mm.")
        self.body.addWidget(intro)
        b = Button("Open model…", "secondary", icon_name="folder-open", tooltip="Open a mesh file (Ctrl+O)")
        b.clicked.connect(self.openRequested)
        self.open_button = b                            # (kept for callers; the workspace's card carries Open)
        b.hide()
        self._recent_head = overline("Recent")
        self.body.addWidget(self._recent_head)
        self._recent = QVBoxLayout()
        self._recent.setSpacing(2)
        self.body.addLayout(self._recent)

    def set_recent(self, paths: Sequence[str]) -> None:
        clear_layout(self._recent)
        from pathlib import Path
        shown = 0
        for p in paths:
            if not Path(p).is_file():
                continue
            b = QToolButton()
            b.setProperty("role", "link")
            b.setText(Path(p).name)
            b.setToolTip(p)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, p=p: self.recentRequested.emit(p))
            self._recent.addWidget(b, 0, Qt.AlignmentFlag.AlignLeft)
            shown += 1
            if shown >= 5:
                break
        self._recent_head.setVisible(shown > 0)


# --------------------------------------------------------------------------- #
# verdict (v1.0: critical information only by default — docs/PLAN_v1.0.md §3 A)
# --------------------------------------------------------------------------- #
#: range sentences shown before "N more"
MAX_LINES = 3

# --------------------------------------------------------------------------- #
# v1.6: under a verdict whose layer height or critical angle is not measured, what fails
# if they are off — "Layer 1.7–2.3 µm, angle 35–45° (est.): strict 0 fail · as set 0 · lenient 12" — from two
# background re-slices of the same mesh at the same size (cancellable; the app never waits for them; numbers ours)
# --------------------------------------------------------------------------- #
#: the layer height is tried this share lower and higher, the critical angle this many degrees (brief: ±15 %, ±5°)
SENS_LAYER_SHARE = 0.15
SENS_ANGLE_DEG = 5.0
#: the re-slices start this long after the verdict shows (ms): a verdict replaced at once never starts them
SENS_DELAY_MS = 1500


def sensitivity_needed(profile: Any) -> bool:
    """True when the profile's layer height or critical angle is not measured (the preset's note says "measured" and
    the value is the preset's own, confirmed or not — v1.6.0, UI review UI-02) — the same test the .lsp header uses
    (`lisp.emit._measured`)."""
    from ..lisp.emit import _measured
    return not (_measured(profile, "layer_height_um") and _measured(profile, "critical_angle_deg"))


def sensitivity_cases(profile: Any) -> list[tuple[float, float]]:
    """[(layer µm, angle °) strictest, (layer µm, angle °) most lenient]: ± SENS_LAYER_SHARE of the layer height and
    ± SENS_ANGLE_DEG of the critical angle (kept within 1–90°).

    v1.6.0 (UI review UI-01): the two corners that move the step a layer may pass the one below (layer ÷ tan angle) the
    most — the thinner layer with the steeper angle (−29 % at preset 300) and the thicker layer with the shallower one
    (+38 %); a column's lean (atan(layer ÷ its step)) is judged strictest and most leniently at the same two.  The
    first try (thin + shallow, thick + steep) moved that step only +2 % / −3.5 %, the corners where the two cancel."""
    h, c = float(profile.layer_height_um), float(profile.critical_angle_deg)
    return [(h * (1.0 - SENS_LAYER_SHARE), min(90.0, c + SENS_ANGLE_DEG)),
            (h * (1.0 + SENS_LAYER_SHARE), max(1.0, c - SENS_ANGLE_DEG))]


def _n(x: float) -> str:
    return f"{x:.1f}".rstrip("0").rstrip(".")


def _of(i: int, counts: Sequence[int], totals: Optional[Sequence[Optional[int]]]) -> str:
    n = totals[i] if totals is not None and i < len(totals) else None
    return f"{int(counts[i]):,}" + (f" of {int(n):,}" if n else "")


def sensitivity_text(profile: Any, counts: Optional[Sequence[int]] = None,
                     totals: Optional[Sequence[Optional[int]]] = None) -> str:
    """The line: "Layer 1.7–2.3 µm, angle 35–45° (est.): strict 234/235 fail · as set 199/200 · lenient 172/174" —
    each count out of that slice's own layers (v1.6.0, UI review UI-03: a thinner layer cuts more layers), the strict
    corner (the thinner layer, the steeper angle) first; the tooltip names each corner's values (`sensitivity_tip`).
    At most 100 characters for up to 999 layers (the app's caption rule, test_v13_ui_text).  "If the layer is … and
    the angle …: checking what fails…" while the re-slices run."""
    (h0, c0), (h1, c1) = sensitivity_cases(profile)
    lo, hi = sorted((h0, h1)), sorted((c0, c1))
    if counts is None:
        return f"If the layer is {_n(lo[0])}–{_n(lo[1])} µm and the angle {_n(hi[0])}–{_n(hi[1])}°: checking what fails… (est.)"

    def frac(i: int) -> str:
        n = totals[i] if totals is not None and i < len(totals) else None
        return f"{int(counts[i]):,}" + (f"/{int(n):,}" if n else "")
    return (f"Layer {_n(lo[0])}–{_n(lo[1])} µm, angle {_n(hi[0])}–{_n(hi[1])}° (est.): strict {frac(0)} fail · "
            f"as set {frac(1)} · lenient {frac(2)}")


def sensitivity_tip(profile: Any, counts: Optional[Sequence[int]] = None,
                    totals: Optional[Sequence[Optional[int]]] = None) -> str:
    (h0, c0), (h1, c1) = sensitivity_cases(profile)
    h, c = float(profile.layer_height_um), float(profile.critical_angle_deg)
    rows = [(h0, c0, "strict: the thinner layer, the steeper angle"), (h, c, "as set"),
            (h1, c1, "lenient: the thicker layer, the shallower angle")]
    lines = [f"layer {_n(a)} µm, angle {_n(b)}° ({w}): "
             + ("…" if counts is None else f"{_of(i, counts, totals)} layer(s) fail") for i, (a, b, w) in enumerate(rows)]
    return ("The layer height or the critical angle of this preset is not measured, so the same model at the same "
            "size was sliced again at the two corners that change the verdict most (est.):\n" + "\n".join(lines))


def sensitivity_results(mesh: Any, profile: Any, *, as_set: int, as_set_layers: Optional[int] = None,
                        opts: Optional[dict] = None, cancel: Any = None,
                        cancel_token: Any = None) -> list[tuple[int, Optional[int]]]:
    """[(FAIL layers, layers)] at the strictest values, as set (`as_set` of `as_set_layers`), at the most lenient:
    the mesh the slice cut (already scaled) sliced again with the layer height and the critical angle changed
    (`sensitivity_cases`), one worker, `cancel` checked between layers (`progress.CancelToken`). `cancel_token`
    (the background job's own token, `tasks.CancelToken`) is checked before each case, so a stopped or superseded
    job slices no further case; 1.9: it is checked between the layers of a case too (`tasks.SliceStop`), so a job
    stopped without the inspector's own token (a newer request, the window's close) ends within a layer.  None checks
    nothing."""
    import dataclasses
    from ..pipeline import slice_mesh_obj
    from .tasks import SliceStop
    stop = SliceStop(cancel, cancel_token) if cancel_token is not None else cancel
    out = []
    for h, c in sensitivity_cases(profile):
        if cancel_token is not None:
            cancel_token.check()
        p = dataclasses.replace(profile, layer_height_um=float(h), critical_angle_deg=float(c))
        res = slice_mesh_obj(mesh.copy(), p, scale=1.0, workers=1, cancel=stop, **(opts or {}))
        out.append((int(res.layer_status_counts().get("fail", 0)), int(res.plan.n_layers)))
    return [out[0], (int(as_set), None if as_set_layers is None else int(as_set_layers)), out[1]]


def sensitivity_counts(mesh: Any, profile: Any, *, as_set: int, opts: Optional[dict] = None,
                       cancel: Any = None) -> list[int]:
    """[FAIL layers at the strictest values, `as_set`, at the most lenient] (`sensitivity_results` without totals)."""
    return [n for n, _ in sensitivity_results(mesh, profile, as_set=as_set, opts=opts, cancel=cancel)]


def sensitivity_opts(result: Any) -> dict:
    """The slice options a SliceResult records (passes, the calibration box, the order, the growth and thin modes); the
    rest stay at the pipeline's defaults."""
    plan = getattr(result, "plan", None)
    if plan is None:
        return {}
    o: dict = {"passes": int(getattr(plan, "passes", 1) or 1), "cal_box_mm": getattr(plan, "cal_box_mm", None),
               "order": str(getattr(plan, "order", "nearest") or "nearest")}
    gm = str(getattr(plan, "growth_mode", "") or "")
    if gm in ("auto", "match", "off"):
        o["growth"] = gm
    thin = str((getattr(result, "widen", None) or {}).get("mode", "") or "")
    if thin in ("widen", "drop"):
        o["thin"] = thin
    return o


class JobStopped(Exception):
    """The user's *Stop* (or a new verdict) ended the re-slices."""


class SensitivityLine(QWidget):
    """The line under the verdict and its *Stop* (the re-slices run on a thread of their own)."""

    stopRequested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.line = StatusLine("info", "", small=True)
        lay.addWidget(self.line, 1)
        self.b_stop = Button("Stop", "secondary", tooltip="Stop the two re-slices (nothing else changes).")
        self.b_stop.clicked.connect(self.stopRequested)
        lay.addWidget(self.b_stop, 0, Qt.AlignmentFlag.AlignTop)

    def text(self) -> str:
        return plain_text(self.line.text())


class PlainLineView(QWidget):
    """One plain sentence (status icon · "Layers 9–60: …", the layers a link to the first one) and its "Why" dropdown
    (the formatted rationale)."""

    layerRequested = Signal(int)

    def __init__(self, line: A.PlainLine, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.line = line
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        full = A.ui_marks(line.sentence)
        shown, rest = split_line(full)                  # v1.3: one line ≤ 100 characters; the rest: tooltip
        html = A.esc(shown)
        if line.k0 is not None and ":" in shown:
            head, tail = shown.split(":", 1)
            html = f'<a href="k:{int(line.k0)}" style="text-decoration:none">{A.esc(head)}</a>:{A.esc(tail)}'
        self.sentence = StatusLine(line.severity, html)
        self.sentence._text.setProperty("role", "sentence")
        self.sentence.linkActivated.connect(self._link)
        tip = [full] if rest else []
        if line.k0 is not None:
            tip.append(f"Click the layers to go to layer {int(line.k0):,}")
        self.sentence.setToolTip("\n\n".join(tip))
        lay.addWidget(self.sentence)
        self.why = WhyDropdown("Why")
        self.why.setContentsMargins(22, 0, 0, 0)
        if line.rationale is not None:
            self.why.set_rationale(line.rationale)
        else:
            self.why.set_has_body(False)
            self.why.hide()
        lay.addWidget(self.why)

    def _link(self, href: str) -> None:
        if href.startswith("k:"):
            self.layerRequested.emit(int(href[2:]))


class VerdictView(QWidget):
    """The verdict card: the verdict (chip + one plain line), the FAIL / WARN layer chips, ONE plain sentence per range
    (each with its "Why" dropdown), the minimum-size offer, the "Slice as is / Optimize for AJ…" prompt, the tiles —
    and, collapsed, the v0.8 detail (every reason, the counts caption, the time basis, the checks)."""

    minSizeRequested = Signal(float)
    layerRequested = Signal(int)
    chipRequested = Signal(str)
    optimizeRequested = Signal()
    sliceAsIsRequested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(SP["md"])
        self.info_banner = Banner("info", "")
        self.info_banner.hide()
        lay.addWidget(self.info_banner)
        self.card = Card()
        self.card.setProperty("status", "info")
        hl = QHBoxLayout()
        hl.setSpacing(8)
        self.chip = StatusChip("info")
        hl.addWidget(self.chip, 0, Qt.AlignmentFlag.AlignTop)
        self.headline = label("", None, wrap=True, rich=True)
        f = T.qfont("title")
        f.setPixelSize(15)
        self.headline.setFont(f)
        self.headline.setStyleSheet(f"color: {S.pal()['text']};")
        self.headline.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        hl.addWidget(self.headline, 1)
        self.card.body.addLayout(hl)
        crow = QHBoxLayout()
        crow.setSpacing(6)
        self.layer_chips: dict[str, LayerChip] = {}
        for sev in ("fail", "warn"):
            c = LayerChip(sev)
            c.clicked.connect(lambda _=False, s=sev: self.chipRequested.emit(s))
            self.layer_chips[sev] = c
            crow.addWidget(c)
        crow.addStretch(1)
        self.chips_row = QWidget()
        self.chips_row.setLayout(crow)
        self.card.body.addWidget(self.chips_row)
        # v1.6: what fails if the layer height / critical angle are off (an unmeasured preset only)
        self.sens = SensitivityLine()
        self.sens.hide()
        self.sens.stopRequested.connect(self.stop_sensitivity)
        self.card.body.addWidget(self.sens)
        self.sens_counts: Optional[list] = None
        self.sens_totals: Optional[list] = None
        self._sens_layers: Optional[int] = None
        self._sens_key: Any = None
        self._sens_args: Optional[tuple] = None
        self._sens_bg = None
        self._sens_tokens: list = []                     # the running re-slices' cancel tokens (also on destroy)
        self._sens_timer = QTimer(self)
        self._sens_timer.setSingleShot(True)
        self._sens_timer.timeout.connect(self._sens_go)
        self.destroyed.connect(lambda _=None, toks=self._sens_tokens: [t.cancel() for t in toks])
        self.note = label("", "sentence", wrap=True)
        self.card.body.addWidget(self.note)
        self.lines_box = QVBoxLayout()
        self.lines_box.setSpacing(8)
        self.card.body.addLayout(self.lines_box)
        self.more = CollapsibleSection("More", expanded=False, key="more_lines")
        self.card.body.addWidget(self.more)
        self.min_text = label("", None, wrap=True, rich=True)
        self.card.body.addWidget(self.min_text)
        self.min_btn = Button("Slice at …", "primary", icon_name="ruler",
                              tooltip="Puts the minimum printable size in the target-height box and slices again (asks "
                                      "first above the layer / time limits).")
        self.min_btn.clicked.connect(lambda: self.minSizeRequested.emit(float(self._min_h or 0.0)))
        self.card.body.addWidget(self.min_btn, 0, Qt.AlignmentFlag.AlignLeft)
        # the "Slice as is / Optimize for AJ…" prompt (PLAN_v1.0 §3 E)
        self.prompt = QFrame()
        self.prompt.setProperty("role", "prompt")
        self.prompt.setProperty("status", "fail")
        pl = QVBoxLayout(self.prompt)
        pl.setContentsMargins(10, 8, 10, 10)
        pl.setSpacing(8)
        self.prompt_text = label("", "sentence", wrap=True)
        pl.addWidget(self.prompt_text)
        prow = QHBoxLayout()
        prow.setSpacing(8)
        self.b_as_is = Button("Slice as is", "secondary",
                              tooltip="Keep this slice as it is — Export saves it (Ctrl+E). Optimize for AJ… stays in "
                                      "the ⋯ menu.")
        self.b_as_is.clicked.connect(self.sliceAsIsRequested)
        self.b_opt = Button("Optimize for AJ…", "primary", icon_name="scaling",
                            tooltip="Redesign the shape so it prints: thicker, re-angled or coarser. Shows 2–3 "
                                    "candidates side by side; the original stays untouched.")
        self.b_opt.clicked.connect(self.optimizeRequested)
        prow.addWidget(self.b_as_is)
        prow.addWidget(self.b_opt)
        prow.addStretch(1)
        pl.addLayout(prow)
        self.prompt.hide()
        self.card.body.addWidget(self.prompt)
        lay.addWidget(self.card)
        grid = QGridLayout()
        grid.setSpacing(8)
        self.tiles = [MetricTile() for _ in range(4)]
        for i, t in enumerate(self.tiles):
            grid.addWidget(t, i // 2, i % 2)
        lay.addLayout(grid)
        # the v0.8 detail, collapsed (Engineering detail opens it)
        self.details = CollapsibleSection("Details", expanded=DETAIL["on"], key="details")
        self.details.content.setProperty("uiText", "detail")      # v1.3: the longer text lives here
        dl = self.details.body
        self.why = CollapsibleSection("Why", expanded=True)
        dl.addWidget(self.why)
        self.counts = label("", "caption", wrap=True, rich=True)
        dl.addWidget(self.counts)
        self.time_line = label("", "caption", wrap=True, rich=True)
        dl.addWidget(self.time_line)
        dl.addWidget(overline("Checks"))
        self.checks = QVBoxLayout()
        self.checks.setSpacing(6)
        dl.addLayout(self.checks)
        lay.addWidget(self.details)
        self._min_h: Optional[float] = None
        self._v: Optional[A.Verdict] = None
        self._prompt_hidden = False
        self.line_views: list[PlainLineView] = []

    def shown_lines(self) -> list:
        """v1.4 (R23): the verdict's lines a reader can see now (not folded under *More*) — a layer says "See layer k
        above." only for one of these; otherwise it says its own sentence."""
        return [w.line for w in self.line_views if w.isVisibleTo(self)]

    def dropdowns(self) -> list[WhyDropdown]:
        return [lv.why for lv in self.line_views if lv.why.isVisibleTo(self) or not lv.why.isHidden()]

    def set_prompt_hidden(self, on: bool) -> None:
        """Slice as is: the prompt folds away for this result."""
        self._prompt_hidden = bool(on)
        self.prompt.setVisible(bool(self._v and self._v.optimize) and not self._prompt_hidden)

    def set_optimizer_available(self, ok: bool, reason: str = "") -> None:
        self.b_opt.setEnabled(bool(ok))
        if not ok:
            self.b_opt.setToolTip(reason or "The optimizer is not in this build.")

    def show_verdict(self, v: A.Verdict, *, info: Optional[str] = None, info_detail: Optional[str] = None,
                     prompt_hidden: bool = False) -> None:
        self._v = v
        sev = {"empty": "fail"}.get(v.kind, v.kind)
        self.chip.set_status(sev, "")                    # the word only; the headline says the rest
        self.chip.setToolTip(v.chip_text or "")
        set_prop(self.card, "status", sev)
        self.headline.setStyleSheet(f"color: {S.pal()['text']};")
        head = v.plain_headline or v.headline
        if v.kind == "empty" and "Nothing to print" not in head:
            head = "Nothing to print at this size."
        self.headline.setText(A.esc(head) if v.plain_headline else head)
        self.headline.setToolTip(plain_text(v.headline))
        # the FAIL / WARN layer chips
        lc = v.layer_counts or {}
        for s_, c in self.layer_chips.items():
            n = int(lc.get(s_, 0))
            c.set_count(n, s_)
            c.setVisible(n > 0)
        self.chips_row.setVisible(any(int(lc.get(s_, 0)) for s_ in ("fail", "warn")))
        # nothing to print: the plain sentence (with the minimum-size offer when there is one)
        zero_layers = (v.kind == "empty" and bool(v.tiles) and v.tiles[0].label.lower() == "layers"
                       and v.tiles[0].value == "0")
        show_min = bool(v.min_size) and not zero_layers
        self.note.setText(v.plain_note or "")
        self.note.setVisible(bool(v.plain_note and show_min))
        # one plain sentence per range group (the first MAX_LINES; the rest under "N more")
        clear_layout(self.lines_box)
        clear_layout(self.more.body)
        self.line_views = []
        # critical first: with FAIL lines on screen, the WARN lines wait under "N more" (their chip stays visible)
        lines = list(v.lines or [])
        has_fail = any(ln.severity == "fail" for ln in lines)
        shown = 0
        for ln in sorted(lines, key=lambda ln: ln.severity != "fail"):
            w = PlainLineView(ln)
            w.layerRequested.connect(self.layerRequested)
            self.line_views.append(w)
            up = shown < MAX_LINES and (ln.severity == "fail" or not has_fail)
            (self.lines_box if up else self.more.body).addWidget(w)
            shown += int(up)
        extra = len(lines) - shown
        self.more.setVisible(extra > 0)
        if extra > 0:
            self.more.set_title(f"{extra} more")
            self.more.set_expanded(DETAIL["on"], emit=False)
        # minimum printable size (nothing to print at this size)
        self._min_h = v.min_size["height_um"] if show_min else None
        self.min_text.setVisible(bool(show_min or v.plain_note or zero_layers))
        if show_min:
            self.min_text.setText(v.min_size["text"])
        elif v.plain_note:
            self.min_text.setText(A.esc(v.plain_note))
        elif zero_layers:
            self.min_text.setText(A.esc("This mesh has zero height — nothing to slice."))
        else:
            self.min_text.setText("")
        self.min_btn.setVisible(show_min)
        if show_min:
            self.min_btn.setText(f"Slice at {v.min_size['height_um']:,.1f} µm")
        # Slice as is / Optimize for AJ…
        self._prompt_hidden = bool(prompt_hidden)
        if v.optimize:
            self.prompt_text.setText(v.optimize.get("reason") or "")
            self.b_opt.setToolTip((v.optimize.get("action") or "") + " Shows 2–3 candidates side by side; the "
                                  "original stays untouched." if self.b_opt.isEnabled() else self.b_opt.toolTip())
        self.prompt.setVisible(bool(v.optimize) and not self._prompt_hidden)
        for i, t in enumerate(self.tiles):
            if i < len(v.tiles):
                tl = v.tiles[i]
                t.set(tl.label, tl.value, tl.help, tl.status)
                t.show()
            else:
                t.hide()
        # detail (collapsed)
        clear_layout(self.why.body)
        for r in v.reasons:                            # v1.3: core lines say "(est.)", no decision IDs
            self.why.body.addWidget(StatusLine(sev if sev != "ok" else "info", A.ui_marks(r), small=True))
        if v.min_size_none:
            self.why.body.addWidget(StatusLine("info", A.esc(v.min_size_none), small=True))
        self.why.setVisible(bool(v.reasons) or bool(v.min_size_none))
        self.counts.setText(A.ui_marks(v.counts_line))
        self.time_line.setText(A.ui_marks(v.time_line or ""))
        self.time_line.setVisible(bool(v.time_line))
        clear_layout(self.checks)
        for sev_, html in v.checks:
            self.checks.addWidget(StatusLine(sev_, A.ui_marks(html)))
        self.info_banner.setVisible(bool(info))
        if info:
            self.info_banner.set("info", A.esc(info))
            self.info_banner.setToolTip(info_detail or "")
        self._auto_sensitivity(v)

    # ------------------------------------------------------------------ v1.6: the sensitivity line
    def _auto_sensitivity(self, v: A.Verdict) -> None:
        """The window's current STL slice (its `ps`: the mesh it cut, the plan's profile) → `start_sensitivity`; any
        other plan (a generated structure, nothing to print) hides the line."""
        ps = getattr(self.window(), "ps", None)
        res = getattr(ps, "result", None)
        plan = getattr(ps, "plan", None)
        mesh = getattr(res, "mesh", None) if res is not None else None
        if mesh is None:
            mesh = getattr(ps, "mesh", None)
        if ps is None or getattr(ps, "kind", None) != "stl" or plan is None or mesh is None \
                or not getattr(plan, "n_layers", 0) or v.kind == "empty":
            self.stop_sensitivity(hide=True)
            return
        self.start_sensitivity(mesh, plan.profile, int((v.layer_counts or {}).get("fail", 0) or 0),
                               opts=sensitivity_opts(res), key=(id(res), id(plan)), n_layers=int(plan.n_layers))

    def start_sensitivity(self, mesh: Any, profile: Any, fail_now: int, *, opts: Optional[dict] = None,
                          key: Any = None, delay_ms: Optional[int] = None, n_layers: Optional[int] = None) -> bool:
        """Show "If the layer is …: checking…" and re-slice `mesh` (scaled as sliced) at the lower and higher values in
        the background, after SENS_DELAY_MS; False (the line hidden) when the profile's layer height and critical angle
        are both measured.  The same `key` again (the same slice shown again) keeps what runs or was found."""
        if not sensitivity_needed(profile):
            self.stop_sensitivity(hide=True)
            return False
        if key is not None and key == self._sens_key and self.sens.isVisibleTo(self):
            return True
        self.stop_sensitivity()
        self._sens_key = key
        self._sens_args = (mesh, profile, int(fail_now), dict(opts or {}))
        self._sens_layers = None if n_layers is None else int(n_layers)
        self.sens_counts = None
        self.sens_totals = None
        self.sens.line.set("info", A.esc(sensitivity_text(profile)))
        self.sens.setToolTip(sensitivity_tip(profile))
        self.sens.b_stop.show()
        self.sens.show()
        self._sens_timer.start(SENS_DELAY_MS if delay_ms is None else int(delay_ms))
        return True

    def _sens_go(self) -> None:
        if self._sens_args is None:
            return
        from ..progress import CancelToken
        from .tasks import Background
        mesh, profile, fail_now, opts = self._sens_args
        if self._sens_bg is None:
            self._sens_bg = Background(self, max_workers=1)     # its own pool: the window's never waits for it
        tok = CancelToken()
        self._sens_tokens[:] = [tok]
        key = self._sens_key
        self._sens_bg.submit_job("sensitivity", sensitivity_results, mesh, profile, as_set=fail_now,
                                 as_set_layers=getattr(self, "_sens_layers", None), opts=opts,
                                 cancel=tok, on_done=lambda c, k=key: self._sens_done(k, c),
                                 on_error=lambda e, k=key: self._sens_failed(k, e))

    def sensitivity_running(self) -> bool:
        return self._sens_timer.isActive() or bool(self._sens_bg is not None and self._sens_bg.busy("sensitivity"))

    def _sens_done(self, key: Any, counts: Sequence[int]) -> None:
        if key != self._sens_key or self._sens_args is None:
            return
        profile, as_set = self._sens_args[1], self._sens_args[2]
        rows = [(c if isinstance(c, (tuple, list)) else (c, None)) for c in counts]
        self.sens_counts = [int(n) for n, _ in rows]
        self.sens_totals = [None if m is None else int(m) for _, m in rows]
        worse = any(int(c) > as_set for c in self.sens_counts)
        self.sens.line.set("warn" if worse else "info",
                           A.esc(sensitivity_text(profile, self.sens_counts, self.sens_totals)))
        self.sens.setToolTip(sensitivity_tip(profile, self.sens_counts, self.sens_totals))
        self.sens.b_stop.hide()

    def _sens_failed(self, key: Any, exc: BaseException) -> None:
        if key != self._sens_key or self._sens_args is None:
            return
        from ..progress import Cancelled
        profile = self._sens_args[1]
        head = sensitivity_text(profile).split(": ")[0]   # "If the layer is … and the angle …°"
        stopped = isinstance(exc, (Cancelled, JobStopped)) or exc.__class__.__name__ == "JobCancelled"
        self.sens.line.set("info", A.esc(f"{head}: not checked — stopped." if stopped else
                                         f"{head}: could not be checked ({exc.__class__.__name__})."))
        self.sens.b_stop.hide()

    def stop_sensitivity(self, hide: bool = False) -> None:
        """Stop the re-slices (the timer, the cancel token, the thread); `hide` also hides the line."""
        running = self.sensitivity_running()
        self._sens_timer.stop()
        for t in self._sens_tokens:
            t.cancel()
        if self._sens_bg is not None:
            self._sens_bg.cancel("sensitivity")
        if hide:
            self.sens.hide()
            self._sens_key = self._sens_args = None
        elif running and self._sens_args is not None and self.sens_counts is None:
            self._sens_failed(self._sens_key, JobStopped())


def plain_text(html_text: str) -> str:
    import html as _h
    import re as _re
    t = _re.sub(r"<br\s*/?>", " ", str(html_text or ""))
    return " ".join(_h.unescape(_re.sub(r"<[^>]+>", "", t)).split())


# --------------------------------------------------------------------------- #
# the layer inspector
# --------------------------------------------------------------------------- #
#: v1.6: the columns in words — "Layers", not "layers k"; the kinds in words, not code names
RANGE_COLUMNS = [("severity", "", "sev"), ("k", "Layers", "mono"), ("n", "How many", "int"), ("z", "Height (µm)", "mono"),
                 ("codes", "Kind", "text")]


class LayerPanel(QWidget):
    """Layer k: its status chip, ONE plain sentence, and its "Why" dropdown (the explanation, the spots table, the
    caption — formatted, collapsed by default; its open state stays while you move through the layers).  Every range,
    as a table, sits in a collapsed "All ranges" group."""

    layerRequested = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        head = QFrame(self)
        head.setProperty("role", "panel-head")
        hl = QHBoxLayout(head)
        hl.setContentsMargins(16, 8, 12, 8)
        hl.setSpacing(8)
        col = QVBoxLayout()
        col.setSpacing(0)
        self.title = label("Layer", "title")
        self.sub = label("", "value")
        col.addWidget(self.title)
        col.addWidget(self.sub)
        hl.addLayout(col, 1)
        self.chip = StatusChip("ok")
        hl.addWidget(self.chip, 0, Qt.AlignmentFlag.AlignVCenter)
        outer.addWidget(head)
        body = QWidget()
        self.body = QVBoxLayout(body)
        self.body.setContentsMargins(16, 10, 14, 16)
        self.body.setSpacing(8)
        self.sentence = label("", "sentence", wrap=True)
        self.body.addWidget(self.sentence)
        self.empty_note = StatusLine("info", "")
        self.body.addWidget(self.empty_note)
        # the Why dropdown: its header IS the question ("Why does layer k fail?")
        self.why = WhyDropdown("")
        self.question = self.why.title
        self._why_open = DETAIL["on"]
        self.why.toggled.connect(self._why_toggled)
        self.body.addWidget(self.why)
        self.codes = label("", "small", wrap=True)            # v0.8's "CODE · meaning" line (the bullets say it now)
        self.why.add_extra(self.codes)
        self.oh_note = label("", "basis", wrap=True)
        self.disagree = Banner("warn", "")
        self.why.add_extra(self.disagree)
        self.text = ParaLabel("")
        self.why.add_extra(self.text)
        self.other_w = QWidget()
        self.other = QVBoxLayout(self.other_w)
        self.other.setContentsMargins(0, 0, 0, 0)
        self.other.setSpacing(4)
        self.why.add_extra(self.other_w)
        self.spots_model = RowsModel()
        self.spots = DataTable(self.spots_model, sortable=False)
        self.why.add_extra(self.spots)
        self.caption = label("", "basis", wrap=True)
        self.note = label("", "basis", wrap=True)
        for w in (self.oh_note, self.caption, self.note):     # the muted Basis block, last
            self.why.add_basis(w)
        self.body.addSpacing(6)
        self.ranges_sec = CollapsibleSection("All ranges", expanded=DETAIL["on"], key="ranges")
        self.ranges_sec.content.setProperty("uiText", "detail")    # v1.3: a collapsed Details section
        rl = self.ranges_sec.body
        self.ranges_head = overline("Failure ranges")
        rl.addWidget(self.ranges_head)
        self.ranges_none = StatusLine("ok", "<b>No WARN / FAIL layers.</b>")
        rl.addWidget(self.ranges_none)
        self.ranges_model = RowsModel(RANGE_COLUMNS)
        self.ranges = DataTable(self.ranges_model, stretch_col=-1, sortable=False)
        self.ranges.setToolTip("Runs of WARN / FAIL layers — click a row to go to its first layer.")
        self.ranges.rowActivated.connect(lambda r: self.layerRequested.emit(int(r["k0"])))
        rl.addWidget(self.ranges)
        self.legend = label("", "caption", wrap=True)
        rl.addWidget(self.legend)
        self.body.addWidget(self.ranges_sec)
        self.body.addStretch(1)
        outer.addWidget(_scroll(body), 1)
        self.show_none()

    def _why_toggled(self, on: bool) -> None:
        self._why_open = bool(on)              # sticky while the layer moves

    def set_why_open(self, on: bool) -> None:
        self._why_open = bool(on)
        self.why.set_expanded(on, emit=False)

    def show_empty_plan(self) -> None:
        """A plan with no layers (a zero-height mesh): nothing to inspect, said once."""
        self.title.setText("No layers")
        self.empty_note.set("info", "This plan has no layers — nothing to print (a zero-height mesh has no cross "
                                    "sections). The notes say why.")
        self.empty_note.show()

    def show_none(self) -> None:
        self.title.setText("Layer")
        self.sub.setText("")
        self.chip.hide()
        self.why.hide()
        self.sentence.hide()
        for w in (self.codes, self.oh_note, self.empty_note, self.disagree, self.text, self.spots,
                  self.caption, self.note):
            w.hide()
        clear_layout(self.other)

    def show_layer(self, lv: A.LayerView) -> None:
        self.title.setText(f"Layer {lv.k:,}")
        self.sub.setText(lv.z_text or (lv.header.split("· ", 1)[-1] if "· " in lv.header else ""))
        self.title.setToolTip(lv.header)
        self.sub.setToolTip(lv.header)
        if lv.status:
            self.chip.set_status(lv.status)
            self.chip.show()
        else:
            self.chip.hide()
        # v1.6: one caption line (≤ 100 characters) — a layer with two reasons (a FAIL and a strut's one-drop
        # WARN) says its first here and the rest leads its Why dropdown; the whole sentence is the line's tooltip
        full = A.ui_marks(lv.sentence or "")
        head, rest = split_line(full)
        self.sentence.setText(head)
        self.sentence.setToolTip(getattr(lv, "sentence_tip", "") or (full if rest else ""))
        self.sentence.setVisible(bool(lv.sentence))
        self.codes.setText(lv.codes_text)
        self.codes.setVisible(False)                          # said by the Checks row and the bullets
        self.oh_note.setText(lv.overhang_note or "")
        self.oh_note.setVisible(bool(lv.overhang_note))
        self.empty_note.set("info", A.esc(lv.empty_note or ""))
        self.empty_note.setVisible(bool(lv.empty_note) and not lv.sentence)
        clear_layout(self.other)
        self.why.show()
        if lv.ok_title:
            self.question.setText(f"<b>{A.esc(lv.ok_title)}</b>")
            self.question.setStyleSheet(f"color: {S.pal()['text_2']};")
            self.text.setText(lv.ok_text or "")
            self.why.set_rationale(None)
            for w in (self.disagree, self.spots, self.caption, self.note, self.codes, self.oh_note):
                w.hide()
            self.text.setVisible(False)
            self.why.set_has_body(False)
            self.why.set_expanded(False, emit=False)
            return
        self.question.setStyleSheet("")
        self.why.set_has_body(True)
        self.question.setText(f"<b>{A.esc(lv.question or '')}</b>")
        self.question.setToolTip((lv.q_sev or "").upper() + (f" · {lv.q_codes}" if lv.q_codes else ""))
        rat = lv.rationale
        if rest and rat is not None:                  # v1.6: the caption's rest leads the Why
            import dataclasses
            rat = dataclasses.replace(rat, bullets=[rest] + list(getattr(rat, "bullets", None) or []))
        self.why.set_rationale(rat)
        self.disagree.set("warn", A.esc(lv.disagree or ""))
        self.disagree.setVisible(bool(lv.disagree))
        text = A.ui_marks(lv.text or "")              # v1.6: plain code names, no decision leftovers
        if rest and rat is None:
            text = f"{rest}\n\n{text}" if text else rest
        self.text.setText(text)
        self.text.setVisible(bool(text))
        for o in lv.other:
            m = __import__("re").match(r"[A-Z_]+ \((FAIL|WARN|INFO)\):", o)
            s = m.group(1).lower() if m else "info"
            # v1.6 (2026-11-11): one flag's line can run past 40 words (the mesh OVERHANG note): shown
            # as short paragraphs (`ui.plain.split_para`), as every other dropdown text is
            paras = split_para(A.ui_marks(o)) or [""]
            html = A.esc(paras[0]) if len(paras) == 1 else "".join(
                f"<p style='margin:0 0 4px 0'>{A.esc(t)}</p>" for t in paras)
            self.other.addWidget(StatusLine(s, html, small=True))
        self.other_w.setVisible(bool(lv.other))
        if lv.spots:
            hdr = A.spot_headers(lv.k)
            kinds = {"spot": "int", "note": "text"}
            self.spots_model.set_rows(lv.spots, [(c, hdr[c], kinds.get(c, "num")) for c in A.SPOT_COLUMNS])
            self.spots_model._dec = {"past_the_allowed_step_um": 2, "reaches_beyond_k-1_um": 2}
            self.spots.fit_height(8)
            self.spots.show()
        else:
            self.spots.hide()
        self.caption.setText(lv.caption or "")
        self.caption.setVisible(bool(lv.caption))
        self.note.setText(lv.note or "")
        self.note.setVisible(bool(lv.note))
        self.why._update_basis()
        self.why.set_expanded(self._why_open, emit=False)

    def show_ranges(self, ranges: Sequence, has_status: bool) -> None:
        rows = []
        for r in ranges or ():
            n = getattr(r, "n_layers", 0) or (r.k1 - r.k0 + 1)
            k = f"{r.k0:,}" if r.k0 == r.k1 else f"{r.k0:,}–{r.k1:,}"
            z = (f"{r.z0_mm * 1000:.1f}" if r.k0 == r.k1 else f"{r.z0_mm * 1000:.1f}–{r.z1_mm * 1000:.1f}")
            rows.append(dict(severity=A.sev_of(r.severity), k=k, n=int(n), z=z,
                             codes=", ".join(H.code_short(c) for c in r.codes) or "—", k0=int(r.k0)))
        self.ranges_model.set_rows(rows)
        self.ranges.fit_height(10)
        self.ranges_head.setText(f"FAILURE RANGES · {len(rows):,}" if rows else "FAILURE RANGES")
        self.ranges_sec.set_title(f"All ranges · {len(rows):,}" if rows else "All ranges")
        self.ranges.setVisible(bool(rows))
        self.ranges_none.setVisible(has_status and not rows)
        if not has_status:
            self.ranges_none.set("info", "no layer status for this plan")
            self.ranges_none.show()
        else:
            self.ranges_none.set("ok", "<b>No WARN / FAIL layers.</b>")
        legend = A.code_legend_words([c for r in ranges or () for c in (r.codes or ())])
        self.legend.setText("\n".join(legend))
        self.legend.setVisible(bool(legend))


# --------------------------------------------------------------------------- #
# Flags, Lean, Notes tabs
# --------------------------------------------------------------------------- #
#: v1.4 (R14): one row per run of layers (`adapters.group_flag_rows`), plain column names; the details before the
#: coordinates (what a narrow panel must show)
#: v1.6: "What" is the Inspect tab's plain sentence; "Details" the rule's own string
FLAG_COLUMNS = [("severity", "Severity", "sev"), ("sentence", "What", "text"), ("layers", "Layers", "mono"),
                ("message", "Details", "text"), ("x_um", "x (µm)", "num"), ("y_um", "y (µm)", "num"),
                ("features", "Part", "mono"), ("n", "Flags", "int"), ("lead", "Run", "text")]
#: the column always hidden: "Layers 1–199 · Column lean" — what leads the details in a narrow inspector
FLAG_LEAD_COL = 8
SEV_RANK = {"fail": 0, "warn": 1, "info": 2, "ok": 3}


def flag_rank(row: dict) -> float:
    """FAIL first, then WARN, INFO; within one severity whole-model flags (no k) first, then by k."""
    k = row.get("k")
    return SEV_RANK.get(str(row.get("severity") or "").lower(), 4) * 1e9 + (0 if k is None else float(k) + 1)


class FlagsTab(QWidget):
    layerRequested = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.sev_buttons: dict[str, QToolButton] = {}
        for sev in ("fail", "warn", "info"):
            b = IconButton(T.STATUS[sev][1], f"Show {sev.upper()} flags", role="chip", text=sev.upper(),
                           checkable=True, size=13)
            b.setMinimumWidth(64)
            b.setChecked(sev in ("fail", "warn"))
            b.setProperty("status", sev)
            b.toggled.connect(lambda _on: self._apply())
            self.sev_buttons[sev] = b
            row.addWidget(b)
        self.codes_btn = QToolButton()
        self.codes_btn.setProperty("role", "header")
        self.codes_btn.setText("Kinds: all")
        self.codes_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.codes_menu = QMenu(self.codes_btn)
        self.codes_btn.setMenu(self.codes_menu)
        self.codes_btn.setToolTip("Show only some kinds of flag")
        row.addWidget(self.codes_btn)
        row.addStretch(1)
        lay.addLayout(row)
        self.count = label("", "caption")
        lay.addWidget(self.count)
        self.legend = CollapsibleSection("What each kind means", expanded=False)
        self.legend.content.setProperty("uiText", "detail")       # v1.3: a collapsed Details section
        self.legend_text = label("", "caption", wrap=True)
        self.legend.body.addWidget(self.legend_text)
        lay.addWidget(self.legend)
        self.empty = Banner("ok", "No flags.")
        lay.addWidget(self.empty)
        self.model = RowsModel(FLAG_COLUMNS, sort_keys={"severity": flag_rank, "layers": lambda r: r.get("k0") or 0},
                               tooltips={"severity": "Severity — sorted FAIL first, then by layer",
                                         "layers": "The layers in a row with this flag",
                                         "features": "The part's name in the .lsp (P = pillar)",
                                         "n": "Flags in the row — one per layer"})
        # the message takes the remaining width (full text in its tooltip); in a narrow inspector (< 560 px) the code
        # joins the message ("CODE · message", two lines per row) and the coordinates give way — widen the inspector
        # to see them as columns (round 2).  v1.6 (G3): narrow, a row is "Layers 1–199 · <the plain
        # sentence>" alone (the rule's string: its tooltip, under "Details"), with no header row over it
        self.table = DataTable(self.model, stretch_col=3, initial_sort=(0, Qt.SortOrder.AscendingOrder),
                               narrow=(560, (1, 2, 4, 5, 6, 7)), two_line_col=3,
                               two_line_prefix_col=FLAG_LEAD_COL, prefix_only=True, narrow_header=False)
        self.table.setColumnHidden(FLAG_LEAD_COL, True)
        self.table.setToolTip("Click a row to go to its first layer.")
        self.table.rowActivated.connect(self._row)
        lay.addWidget(self.table, 1)
        self._flags: list = []
        self._codes: list[str] = []
        self._code_actions: dict[str, Any] = {}

    def set_flags(self, flags: Sequence) -> None:
        self._flags = list(flags or [])
        counts = H.flag_code_counts(self._flags)
        self._codes = sorted({c["code"] for c in counts})
        self.codes_menu.clear()
        self._code_actions = {}
        a_all = self.codes_menu.addAction("All kinds")
        a_all.triggered.connect(lambda: self._set_all(True))
        a_none = self.codes_menu.addAction("None")
        a_none.triggered.connect(lambda: self._set_all(False))
        self.codes_menu.addSeparator()
        for c in self._codes:
            a = self.codes_menu.addAction(H.code_short(c).capitalize())     # v1.4 (R14) / v1.6: words only
            a.setCheckable(True)
            a.setChecked(True)
            a.setToolTip(A.ui_marks(H.CODE_INFO.get(c, ("", ""))[1]))
            a.toggled.connect(lambda _on: self._apply())
            self._code_actions[c] = a
        legend = A.code_legend_words([c["code"] for c in counts if c["severity"] in ("fail", "warn")])
        self.legend_text.setText("\n".join(legend))
        self.legend.setVisible(bool(legend))
        self._apply()

    def _set_all(self, on: bool) -> None:
        for a in self._code_actions.values():
            a.blockSignals(True)
            a.setChecked(on)
            a.blockSignals(False)
        self._apply()

    def selected(self) -> tuple[set, set]:
        sev = {s for s, b in self.sev_buttons.items() if b.isChecked()}
        codes = {c for c, a in self._code_actions.items() if a.isChecked()}
        return sev, codes

    def _apply(self) -> None:
        sev, codes = self.selected()
        n_codes = len(codes)
        self.codes_btn.setText("Kinds: all" if n_codes == len(self._codes) else f"Kinds: {n_codes}/{len(self._codes)}")
        if not self._flags:
            self.empty.set("ok", "No flags.")
            self.empty.show()
            self.table.hide()
            self.count.setText("")
            return
        rows = H.flags_table(self._flags, sev, codes)
        for r in rows:                                  # v1.3 (H3): the app says "(est.)" where files say "(ours)"
            for key in ("message", "detail"):
                if isinstance(r.get(key), str):
                    r[key] = A.ui_marks(r[key])
        groups = A.group_flag_rows(rows)                # v1.4 (R14): one row per run of layers
        self.model.set_rows(groups)
        self.table.setColumnHidden(FLAG_LEAD_COL, True)
        # v1.6 (G3): one count — the rows, as the tab says (one row per run of layers)
        self.count.setText(f"{len(groups):,} row{'s' if len(groups) != 1 else ''}, one per run of layers — hover a "
                           "row for its details")
        self.empty.setVisible(not rows)
        if not rows:
            self.empty.set("info", "no flags at the selected severities / codes")
        self.table.setVisible(bool(rows))

    def _row(self, r: dict) -> None:
        if r.get("k") is not None:
            self.layerRequested.emit(int(r["k"]))


class LeanTab(QWidget):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)
        self.basis = label("", "caption", wrap=True)
        lay.addWidget(self.basis)
        # a fitted preset's growth range (or a growth margin): the growth the leans were judged at, in words
        self.growth = label("", "caption", wrap=True)
        self.growth.hide()
        lay.addWidget(self.growth)
        self.empty = Banner("info", "No pillar columns in this plan.")
        lay.addWidget(self.empty)
        self.model = RowsModel(row_fail_key="below_critical")
        self.table = DataTable(self.model)
        self.table.setToolTip("Rows in the fail colour lean below the critical angle.")
        lay.addWidget(self.table, 1)

    def set_lean(self, rows: list[dict], basis: str, growth: Optional[str] = None) -> None:
        # v1.4 (R14): one plain line; the basis and the formula are its tooltip; the columns in words
        self.basis.setText("How far each column leans from flat (90° = vertical). Red rows lean below the critical "
                           "angle.")
        self.basis.setToolTip(A.plain_marks(basis[:1].upper() + basis[1:]) + ". Lean = atan(layer height / the "
                              "column's sideways step per layer).")
        # `growth` (services.plain.growth_assumed): the leans were judged at a growth other than the layer height
        self.growth.setText(f"Judged at {growth}." if growth else "")
        self.growth.setToolTip(A.plain_marks(basis[:1].upper() + basis[1:]) + "." if growth else "")
        self.growth.setVisible(bool(growth))
        self.empty.setVisible(not rows)
        self.table.setVisible(bool(rows))
        if rows:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            # v1.4 (R14): what a reader looks for first — the part, its lean, its layers; the rest after
            first = [k for k in ("id", "min_lean_deg", "k_start", "k_end") if k in keys]
            keys = first + [k for k in keys if k not in first and k != "below_critical"] + (
                ["below_critical"] if "below_critical" in keys else [])
            cols = []
            for k in keys:
                v = next((r[k] for r in rows if r.get(k) is not None), None)
                kind = "num" if isinstance(v, float) else ("int" if isinstance(v, int) and not isinstance(v, bool)
                                                            else "text")
                cols.append((k, A.lean_column_name(k), kind))
            self.model.set_rows(rows, cols)


class NotesTab(QWidget):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        inner = QWidget()
        self.lay = QVBoxLayout(inner)
        self.lay.setContentsMargins(14, 10, 14, 16)
        self.lay.setSpacing(6)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(_scroll(inner))
        self.log_sec = CollapsibleSection("Slicer log", expanded=False)
        self.log = QPlainTextEdit()
        self.log.setProperty("role", "log")
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(180)
        self.log_sec.body.addWidget(self.log)
        self.lay.addWidget(self.log_sec)
        self.notes_sec = CollapsibleSection("Slicer notes", expanded=True)
        self.lay.addWidget(self.notes_sec)
        # v1.4 (R13): where each setting comes from — a Setting / Value / Source table with badges; the raw lines
        # (names, dates, file paths, field names) stay in the saved summary only
        self.prov_sec = CollapsibleSection("Where the values come from", expanded=True)
        self.prov_grid_w = QWidget()
        self.prov_grid = QGridLayout(self.prov_grid_w)
        self.prov_grid.setContentsMargins(0, 2, 0, 2)
        self.prov_grid.setHorizontalSpacing(14)
        self.prov_grid.setVerticalSpacing(5)
        self.prov_sec.body.addWidget(self.prov_grid_w)
        self.prov_more = label("Each source in full: the summary .json (Export).", "caption")
        self.prov_sec.body.addWidget(self.prov_more)
        self.prov = QPlainTextEdit()                    # (the raw lines, never shown — tests and the summary)
        self.prov.setReadOnly(True)
        self.prov.hide()
        self.lay.addWidget(self.prov_sec)
        self.source = label("", "caption", wrap=True)
        self.lay.addWidget(self.source)
        self.mesh_sec = CollapsibleSection("Mesh notes", expanded=False)
        self.lay.addWidget(self.mesh_sec)
        self.extra_sec = CollapsibleSection("More slicer reports", expanded=False)
        self.extra = QPlainTextEdit()
        self.extra.setProperty("role", "log")
        self.extra.setReadOnly(True)
        self.extra.setMinimumHeight(200)
        self.extra_keys = label("", "caption", wrap=True)
        self.extra_sec.body.addWidget(self.extra_keys)
        self.extra_sec.body.addWidget(self.extra)
        self.lay.addWidget(self.extra_sec)
        self.lay.addStretch(1)

    def set_profile(self, profile: Any) -> None:
        """v1.4 (R13): the Setting / Value / Source rows of `profile` (`adapters.provenance_rows`)."""
        from .widgets import TagLabel
        clear_layout(self.prov_grid)
        rows = A.provenance_rows(profile)
        for i, h in enumerate(("Setting", "Value", "Source")):
            self.prov_grid.addWidget(overline(h), 0, i)
        for i, r in enumerate(rows, 1):
            self.prov_grid.addWidget(label(r["label"], "label"), i, 0)
            self.prov_grid.addWidget(label(r["value"], "value"), i, 1)
            self.prov_grid.addWidget(TagLabel(r["tag"], r["style"], r["tip"]), i, 2, Qt.AlignmentFlag.AlignLeft)
        self.prov_grid.setColumnStretch(3, 1)
        self.prov_sec.setVisible(bool(rows))

    def set_log(self, last: Optional[dict]) -> None:
        self.log_sec.setVisible(bool(last))
        if last:
            self.log_sec.set_title(f"Slicer log ({last['status']}, {J.fmt_duration(last['elapsed'])}, "
                                   f"{len(last['log'])} lines)")
            self.log.setPlainText("\n".join(last["log"][-400:]))

    def set_notes(self, notes: Sequence[str], provenance: Sequence[str], source: str, status_note: Optional[str],
                  mesh_notes: Sequence[str], extra: dict, profile: Any = None) -> None:
        clear_layout(self.notes_sec.body)
        self.notes_sec.set_title(f"Slicer notes ({len(notes)})")
        for n in notes:
            self.notes_sec.body.addWidget(StatusLine("info", A.esc(A.plain_marks(n)), small=True))
        if not notes:
            self.notes_sec.body.addWidget(label("None.", "caption"))
        self.prov.setPlainText("\n".join(provenance))
        self.set_profile(profile)
        self.source.setText(A.status_source_text(source))
        self.source.setToolTip(A.plain_marks(status_note) if status_note else "")
        clear_layout(self.mesh_sec.body)
        for n in mesh_notes:
            self.mesh_sec.body.addWidget(StatusLine("info", A.esc(n), small=True))
        self.mesh_sec.setVisible(bool(mesh_notes))
        self.extra_sec.setVisible(bool(extra))
        if extra:
            self.extra_sec.set_title(f"More slicer reports ({len(extra)})")
            self.extra_keys.setText(", ".join(extra))
            self.extra.setPlainText(json.dumps(extra, indent=2, default=str, ensure_ascii=False))


# --------------------------------------------------------------------------- #
# action bar: idle / progress / confirmation
# --------------------------------------------------------------------------- #
class ProgressCard(QWidget):
    cancelRequested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        top = QHBoxLayout()
        top.setSpacing(10)
        self.thumb = QLabel()
        self.thumb.setProperty("role", "thumb")
        self.thumb.setFrameShape(QFrame.Shape.NoFrame)
        self.thumb.setFixedSize(72, 72)
        self.thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        top.addWidget(self.thumb, 0, Qt.AlignmentFlag.AlignTop)
        col = QVBoxLayout()
        col.setSpacing(4)
        self.head = label("", None, wrap=True, rich=True)
        col.addWidget(self.head)
        self.stages = label("", "caption", wrap=True, rich=True)
        col.addWidget(self.stages)
        top.addLayout(col, 1)
        lay.addLayout(top)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        lay.addWidget(self.bar)
        self.line = label("", "value", wrap=True)
        lay.addWidget(self.line)
        self.thumb_cap = label("", "caption", wrap=True)
        lay.addWidget(self.thumb_cap)
        row = QHBoxLayout()
        self.cancel = Button("Cancel slicing", "danger", icon_name="octagon-x",
                             tooltip="Stops at the next layer and writes nothing; the previous result stays (Esc).")
        self.cancel.clicked.connect(self.cancelRequested)
        row.addWidget(self.cancel, 1)
        self.log_btn = IconButton("chevron-down", "Show the live log", role="header", text="Log", checkable=True,
                                  size=12)
        self.log_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.log_btn.toggled.connect(self._toggle_log)
        row.addWidget(self.log_btn)
        lay.addLayout(row)
        self.log = QPlainTextEdit()
        self.log.setProperty("role", "log")
        self.log.setReadOnly(True)
        self.log.setFixedHeight(150)
        self.log.hide()
        lay.addWidget(self.log)
        self._thumb_seq = None

    def _toggle_log(self, on: bool) -> None:
        self.log.setVisible(on)
        self.log_btn.set_icon("chevron-up" if on else "chevron-down")

    def update_snapshot(self, snap: dict, thumb_png: Optional[bytes] = None) -> None:
        n = snap.get("n_layers")
        head = f"Slicing <b>{A.esc(snap['label'])}</b>" + (
            f" — {int(n):,} layer{'s' if int(n) != 1 else ''}" if n else "")
        if snap.get("est_seconds"):
            head += f", estimate {J.fmt_duration(snap['est_seconds'])}"
        if snap.get("cancelling"):
            head += f' — <span style="color:{S.pal()["warn_text"]}">cancelling…</span>'
        self.head.setText(head)
        frac = snap.get("fraction")
        self.bar.setRange(0, 1000 if frac is not None or not snap.get("supports_progress", True) else 0)
        if frac is not None:
            self.bar.setValue(int(round(1000 * min(1.0, max(0.0, float(frac))))))
        self.line.setText(J.progress_line(snap))
        if snap.get("supports_progress", True):
            p = S.pal()
            seen = list(snap.get("stages") or [])
            cur = snap.get("stage")
            running = snap.get("status") in ("pending", "running")
            out = []
            for s in STAGES:
                if s == cur and running:
                    out.append(f'<span style="color:{p["accent_text"]}"><b>{s} ▶</b></span>')
                elif s in seen:
                    out.append(f'<span style="color:{p["text_2"]}">{s} ✓</span>')
                else:
                    out.append(f'<span style="color:{p["text_disabled"]}">{s}</span>')
            out += [f"{s} ✓" for s in seen if s not in STAGES]
            self.stages.setText(" · ".join(out))
        else:
            self.stages.setText("This pipeline build reports no progress events: elapsed time only, "
                                "and Cancel takes effect when the slice ends (the result is then discarded).")
        lines = snap.get("log") or []
        self.log.setPlainText("\n".join(lines) if lines else "(waiting for the first message from the pipeline)")
        self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())
        self.cancel.setEnabled(not snap.get("cancelling"))
        self.cancel.setText("Cancelling…" if snap.get("cancelling") else "Cancel slicing")
        if thumb_png is not None:
            pm = QPixmap()
            pm.loadFromData(thumb_png)
            self.thumb.setPixmap(pm.scaled(70, 70, Qt.AspectRatioMode.KeepAspectRatio,
                                           Qt.TransformationMode.SmoothTransformation))
        seq = snap.get("preview_seq", 0)
        # v1.0: the caption is the layer only; what the thumbnail is (and which stage drew it) is the tooltip
        k = snap.get("preview_k")
        self.thumb_cap.setText((f"Layer {int(k)}" if k is not None else "Latest layer") if seq else "")
        self.thumb_cap.setVisible(bool(seq))
        tip = (J.thumb_caption(snap) if seq else
               "A thumbnail of the latest sliced layer appears here while the slicer runs.")
        self.thumb_cap.setToolTip(tip)
        self.thumb.setToolTip(tip)
        if not seq:
            self.thumb.clear()


class ConfirmCard(Banner):
    """The large-slice confirm: Continue / Cancel.  1.9 (B2): no *Suggested size* button — the confirm asks about
    the time, never for another height (`suggestedRequested` is kept for the window's connection; nothing emits it)."""
    continueRequested = Signal()
    suggestedRequested = Signal()
    cancelRequested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__("warn", "", title="Confirm a large slice", parent=parent)
        self.b_go = Button("Continue", "primary")
        self.b_go.clicked.connect(self.continueRequested)
        self.b_no = Button("Cancel", "ghost")
        self.b_no.clicked.connect(self.cancelRequested)
        self.add_action(self.b_go)
        self.add_action(self.b_no)
        self.finish_actions()
        for b in (self.b_go, self.b_no):
            b.setAutoDefault(True)              # Enter clicks the focused button (Continue has the focus)

    def keyPressEvent(self, ev) -> None:
        if ev.key() == Qt.Key.Key_Escape:
            self.cancelRequested.emit()
            return
        if ev.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.continueRequested.emit()
            return
        super().keyPressEvent(ev)

    def set_body(self, html: str, suggested_enabled: bool = False, suggested_tip: str = "", method: str = "") -> None:
        """v1.3: the first line on the card; the caption ("Asked above … · Enter = Continue, Esc = Cancel")
        in its tooltip.  1.9 (B2): the suggestion arguments are ignored (no *Suggested size* button)."""
        lines = [x for x in str(html or "").split("<br>") if x.strip()]
        self.set("warn", lines[0] if lines else "")
        rest = [plain_text(x) for x in lines[1:]]
        self.setToolTip("\n".join(rest))


class ActionBar(QFrame):
    """The foot of the inspector: what the primary action will do, why it waits, the button."""

    primaryClicked = Signal()
    reviewValues = Signal()
    cancelRequested = Signal()            # v1.1 (G2): the idle page's Cancel (a lattice Generate)
    confirmToggled = Signal(bool)         # v1.4 (R06): "These are my values", ticked beside Slice
    secondaryClicked = Signal()           # 1.9 (B7): the button beside the primary one (Regenerate beside Export…)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "actionbar")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 12)
        lay.setSpacing(8)
        self.stack = CurrentStack(self)
        # idle page
        idle = QWidget()
        il = QVBoxLayout(idle)
        il.setContentsMargins(0, 0, 0, 0)
        il.setSpacing(6)
        self.estimate = label("", "value", wrap=True, rich=True)
        il.addWidget(self.estimate)
        self.gate = StatusLine("warn", "", small=True)
        il.addWidget(self.gate)
        # v1.4 (R06: options are enabled only after the steps they need): the step Slice waits
        # for sits right above it — a check box whose label IS the three values ("Droplet 30 µm · layer 2 µm · angle
        # 40°"): ticking it ticks *These are my values* (Settings › Process); *Change…* opens them there
        self.mine_w = QWidget()
        mrow = QHBoxLayout(self.mine_w)
        mrow.setContentsMargins(0, 0, 0, 0)
        mrow.setSpacing(8)
        self.mine = QCheckBox("")
        self.mine.setToolTip("These are my values: records arc diameter, layer height and critical angle as yours (the "
                             "same "
                             "box as Settings › Process). Slice waits for it — the values are never assumed.")
        self.mine.toggled.connect(self.confirmToggled)
        mrow.addWidget(self.mine, 0)
        mrow.addStretch(1)
        self.gate_link = Button("Change…", "link", tooltip="Settings › Process: arc diameter, layer height and "
                                                           "critical angle")
        self.gate_link.clicked.connect(self.reviewValues)
        mrow.addWidget(self.gate_link, 0)
        il.addWidget(self.mine_w)
        self.mine_w.hide()
        self.note = StatusLine("info", "", small=True)
        il.addWidget(self.note)
        self.est_bar = ProgressBar()                   # v1.3: the estimate's progress (hidden otherwise)
        il.addWidget(self.est_bar)
        brow = QHBoxLayout()
        brow.setSpacing(8)
        self.primary = Button("Slice", "primary", icon_name="play", large=True)
        self.primary.clicked.connect(self.primaryClicked)
        self.primary.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        brow.addWidget(self.primary, 1)
        # 1.9 (B7): a second action beside the primary one, shown only when a page asks for it (Regenerate)
        self.second = Button("Regenerate", "secondary", icon_name="refresh-cw", large=True)
        self.second.clicked.connect(self.secondaryClicked)
        self.second.hide()
        brow.addWidget(self.second, 0)
        self.cancel = Button("Cancel", "danger", icon_name="octagon-x", large=True,
                             tooltip="Stops the work in the background — nothing is made (Esc).")
        self.cancel.clicked.connect(self.cancelRequested)
        self.cancel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.cancel.hide()
        brow.addWidget(self.cancel, 1)
        self.kbd = label("Ctrl+Enter", "kbd")
        brow.addWidget(self.kbd)
        il.addLayout(brow)
        self.stack.addWidget(idle)
        self.progress = ProgressCard()
        self.stack.addWidget(self.progress)
        self.confirm = ConfirmCard()
        self.stack.addWidget(self.confirm)
        lay.addWidget(self.stack)
        self.set_idle("Slice", enabled=False, estimate="", gate=("info", "Open a model first."))

    def _fit(self) -> None:
        """The bar takes its current page's height (CurrentStack + the layout's height-for-width of wrapped text)."""
        self.updateGeometry()

    def set_idle(self, text: str, *, enabled: bool, estimate: str = "", gate: Optional[tuple[str, str]] = None,
                 review_link: bool = False, note: Optional[str] = None, icon_name: str = "play",
                 tooltip: str = "", cancel: Optional[str] = None, estimate_tip: str = "",
                 confirm_values: str = "", role: str = "primary", second: Optional[str] = None,
                 second_tip: str = "") -> None:
        self.stack.setCurrentIndex(0)
        self.primary.setText(text)
        self.second.setVisible(bool(second) and not cancel)    # 1.9 (B7): e.g. Regenerate beside Export…
        if second:
            self.second.setText(second)
            self.second.setToolTip(second_tip)
        if self.primary.property("role") != role:       # v1.4 (R24): Export… after a failing slice is secondary —
            self.primary.set_role(role)                 # Optimize for AJ… above is the main way on
        self.primary.set_icon_name(icon_name)
        self.primary.setEnabled(enabled)
        self.primary.setToolTip(tooltip)
        self.kbd.setVisible(enabled)
        self.cancel.setVisible(bool(cancel))             # v1.1 (G2): work that can be stopped from here
        if cancel:
            self.cancel.setText(cancel)
            self.primary.setVisible(False)
        else:
            self.primary.setVisible(True)
        self.estimate.setText(estimate)
        self.estimate.setToolTip(estimate_tip)          # v1.3 fix round (2026-11-07): the line's every number
        self.estimate.setVisible(bool(estimate))
        self.gate.setVisible(bool(gate))
        if gate:
            self.gate.set(gate[0], gate[1])
        self.gate.setToolTip(tooltip if gate else "")     # v1.3: the gate's longer story
        self.gate_link.setVisible(review_link)
        self.mine_w.setVisible(review_link)              # v1.4 (R06): the box beside Slice while it waits for it
        self.mine.setText(confirm_values or "These are my values")
        if review_link and self.mine.isChecked():
            self.mine.blockSignals(True)
            self.mine.setChecked(False)
            self.mine.blockSignals(False)
        self.note.setVisible(bool(note))
        if note:
            self.note.set("info", note)
        self._fit()

    def show_progress(self) -> None:
        self.stack.setCurrentIndex(1)
        self._fit()

    def show_confirm(self) -> None:
        self.stack.setCurrentIndex(2)
        self._fit()

    def page(self) -> str:
        return ("idle", "progress", "confirm")[self.stack.currentIndex()]


# --------------------------------------------------------------------------- #
# the inspector
# --------------------------------------------------------------------------- #
class Inspector(QFrame):
    layerRequested = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "panel")
        self.setObjectName("Inspector")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.tabs = QTabWidget(self)
        self.tabs.setObjectName("InspectorTabs")
        self.tabs.setDocumentMode(True)
        # Inspect
        self.split = QSplitter(Qt.Orientation.Vertical)
        self.split.setChildrenCollapsible(False)
        top = QWidget()
        self.top = QVBoxLayout(top)
        self.top.setContentsMargins(16, 12, 14, 16)
        self.top.setSpacing(SP["md"])
        self.stepper = Stepper()
        self.top.addWidget(self.stepper)
        self.setup_stack = CurrentStack()
        self.top.addWidget(self.setup_stack)
        self.stale = Banner("info", "")
        self.stale.hide()
        self.top.addWidget(self.stale)
        self.errors = Banner("fail", "")
        self.errors.hide()
        self.top.addWidget(self.errors)
        self.verdict = VerdictView()
        self.verdict.hide()
        self.verdict.layerRequested.connect(self.layerRequested)
        self.top.addWidget(self.verdict)
        # v1.1 Phase 2 (G2): the electrode numbers next to the geometry, for every parametric plan and sliced model
        from .electrode_card import ElectrodeCard
        self.electrode = ElectrodeCard()
        self.electrode.hide()
        self.top.addWidget(self.electrode)
        self.top.addStretch(1)
        self.summary_scroll = _scroll(top)
        self.split.addWidget(self.summary_scroll)
        self.layer = LayerPanel()
        self.layer.layerRequested.connect(self.layerRequested)
        # v1.0: every range, as a table, sits in the verdict's collapsed Details (the sentences above list them)
        self.verdict.details.body.addWidget(self.layer.ranges_sec)
        self.split.addWidget(self.layer)
        self.split.setStretchFactor(0, 5)
        self.split.setStretchFactor(1, 4)
        self.layer.hide()
        self.tabs.addTab(self.split, "Inspect")
        self.flags = FlagsTab()
        self.flags.layerRequested.connect(self.layerRequested)
        self.tabs.addTab(self.flags, "Flags")
        self.lean = LeanTab()
        self.tabs.addTab(self.lean, "Leaning parts")          # v1.4 (R14): the tab says what it lists
        self.notes = NotesTab()
        self.tabs.addTab(self.notes, "Notes")
        lay.addWidget(self.tabs, 1)
        self._split_set = False
        self.split_sizes: Optional[list] = None
        self.split_user = False                 # the user dragged the split: keep it (and remember it)
        self.split.splitterMoved.connect(lambda _p, _i: setattr(self, "split_user", True))
        from PySide6.QtCore import QTimer
        self._fit_timer = QTimer(self)
        self._fit_timer.setSingleShot(True)
        self._fit_timer.setInterval(30)
        self._fit_timer.timeout.connect(self._fit_split_now)
        top.installEventFilter(self)            # the summary's content changed size → the split follows it
        self.split.installEventFilter(self)     # …and so does a split that got taller / shorter (the action bar)
        self.action = ActionBar(self)
        lay.addWidget(self.action)
        self.set_has_plan(False)

    def set_has_plan(self, on: bool) -> None:
        for i in (1, 2, 3):
            self.tabs.setTabEnabled(i, on)
            self.tabs.setTabToolTip(i, "" if on else "Slice or generate a plan first.")
        if not on and self.tabs.currentIndex() != 0:
            self.tabs.setCurrentIndex(0)
        self.verdict.setVisible(on)
        if not on:
            self.verdict.stop_sensitivity(hide=True)          # v1.6: no plan, no re-slices
            self.electrode.hide()
        self.layer.setVisible(on)
        if on and not self._split_set:
            self._split_set = True
            if self.split_sizes:
                self.split_user = True
                self.split.setSizes(self.split_sizes)
        if on:
            self.fit_split()

    # ------------------------------------------------------------------ the summary / layer split (#24)
    LAYER_MIN = 150                     # v1.0: the decluttered layer panel (title, one sentence, its Why) needs less

    def fit_split(self) -> None:
        """Size the split from the content: the whole summary when it fits above a usable layer panel; otherwise the
        summary scrolls and its visible part ends BETWEEN two blocks (never through a heading or a line)."""
        if self.split_user or not self.layer.isVisibleTo(self):
            return
        self._fit_timer.start()

    def eventFilter(self, obj, ev) -> bool:
        from PySide6.QtCore import QEvent
        if (obj is self.summary_scroll.widget() and ev.type() in (QEvent.Type.LayoutRequest, QEvent.Type.Resize)) or \
                (obj is self.split and ev.type() == QEvent.Type.Resize):
            if not self.split_user and self.layer.isVisibleTo(self):
                self._fit_timer.start()
        return False

    def _fit_split_now(self) -> None:
        if self.split_user or not self.layer.isVisibleTo(self):
            return
        total = sum(self.split.sizes())
        if total <= 0:
            return
        top = self.summary_scroll.widget()
        lay = top.layout()
        lay.activate()
        vw = self.summary_scroll.viewport().width()
        need = lay.totalHeightForWidth(vw) if lay.hasHeightForWidth() else lay.totalSizeHint().height()
        need = self._content_bottom(top) or need
        if need + self.LAYER_MIN <= total:
            cut = need
        else:
            target = max(160, total - self.LAYER_MIN)
            off = self.summary_scroll.verticalScrollBar().value()      # the part on screen starts here
            cuts = [b - off for b in self._block_bottoms(top) if 120 <= b - off <= target]
            cut = max(cuts) if cuts else target
        self.split.setSizes([cut, max(self.LAYER_MIN // 2, total - cut)])

    def _blocks(self, top: QWidget) -> list:
        """The summary's indivisible pieces: every visible line of text, control, tile, status line and banner (a cut
        never runs through one of them, at any depth — the verdict, the setup card, a structure form)."""
        from PySide6.QtWidgets import QAbstractButton, QAbstractSpinBox, QComboBox, QLineEdit, QTableView
        leaves = (QLabel, QAbstractButton, QLineEdit, QComboBox, QAbstractSpinBox, QTableView, MetricTile, StatusLine,
                  Banner, Stepper)
        return [w for w in top.findChildren(QWidget) if isinstance(w, leaves) and w.isVisibleTo(top)
                and w.height() > 0]

    def _spans(self, top: QWidget) -> list[tuple[int, int, Any]]:
        out = []
        for w in self._blocks(top):
            y0 = w.mapTo(top, w.rect().topLeft()).y()
            out.append((y0, y0 + w.height(), w))
        return out

    def _block_bottoms(self, top: QWidget) -> list[int]:
        """Where a cut reads as intended: just below a piece (+ half the spacing), inside no other piece, and never
        right below a heading (an overline would sit alone above the cut)."""
        gap = SP["sm"] // 2
        spans = self._spans(top)
        out = set()
        for y0, y1, w in spans:
            c = y1 + gap
            if w.property("role") == "overline":
                continue
            if any(a < c < b for a, b, _ in spans):
                continue
            above = [(b, v) for a, b, v in spans if b <= c]
            if above and max(above, key=lambda t: t[0])[1].property("role") == "overline":
                continue
            out.add(c)
        return sorted(out)

    def _content_bottom(self, top: QWidget) -> int:
        spans = self._spans(top)
        return (max(b for _, b, _ in spans) + self.top.contentsMargins().bottom()) if spans else 0

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        if self.layer.isVisibleTo(self):
            self.fit_split()

    # ------------------------------------------------------------------ v1.0: Engineering detail
    def set_engineering(self, on: bool) -> None:
        """The ⋯ menu's Engineering detail switch: every Why dropdown and detail group opens (on) or folds (off)."""
        DETAIL["on"] = bool(on)
        for d in self.findChildren(WhyDropdown):
            d.show_engineering(bool(on))              # v1.3 fix round (2026-11-07): k, check codes, feature ids
            if d is self.layer.why and not self.layer.why._has_body:
                continue
            d.set_expanded(bool(on), emit=False)
        self.layer.set_why_open(bool(on))
        for sec in (self.verdict.details, self.verdict.more, self.layer.ranges_sec):
            sec.set_expanded(bool(on), emit=False)
        self.electrode.set_expanded(bool(on) or self.electrode.open_default)    # v1.1 (G2)
        self.fit_split()

    def engineering(self) -> bool:
        return bool(DETAIL["on"])

    def set_flag_count(self, n_fail_warn: int) -> None:
        """v1.6 (G3): `n_fail_warn` = the FAIL / WARN rows (runs of layers) the tab lists — the caption's count."""
        self.tabs.setTabText(1, f"Flags · {n_fail_warn:,}" if n_fail_warn else "Flags")
