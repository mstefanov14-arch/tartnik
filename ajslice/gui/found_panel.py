"""
ajslice.gui.found_panel — "What Tartnik found" (1.9, row D2): the list of `ajslice.found` in the inspector's model card
(after a model loads, at the size on the card; again after a slice of it) and at the top of the optimizer sheet (at
the envelope it will run at).

The list is read in the background (`tasks.Background.submit_job`, a cancel token checked between the finders; a newer
request cancels the older one; the window's close cancels and joins it — row F30).  One line per fact and per
adaptation, each a caption of one line (≤ 100 characters); the numbers, the limits and where a line comes from are its
tooltip.  The folded section shows one summary line.
"""
from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Any, Callable, Optional

from PySide6.QtCore import QObject
from PySide6.QtWidgets import QVBoxLayout, QWidget

from . import adapters as A
from . import tokens as T
from .widgets import DETAIL, CollapsibleSection, StatusLine, clear_layout, label, overline

log = logging.getLogger("ajslice.gui")
SP = T.SPACE

TITLE = "What Tartnik found"
#: the overline above the adaptation lines
ADAPT_HEAD = "What the optimizer tries"
BUSY_TEXT = "Reading the part…"


def too_large_text(n_layers: int) -> str:
    """The panel's line when the size is over the slice's confirmation limit (`progress.LAYER_CONFIRM`): the part is
    not cut into that many layers just to list what it holds."""
    return f"Not read at {int(n_layers):,} layers: it is read at a size that slices without asking."


def too_large(n_layers: Optional[float]) -> bool:
    from ..progress import LAYER_CONFIRM
    return n_layers is not None and float(n_layers) > LAYER_CONFIRM
#: how many lists (with their cut part) are kept for reuse between the inspector and the optimizer sheet (a memory
#: bound that decides no result) [ASSUMED]
MEMO_MAX = 3
_MEMO: "OrderedDict[tuple, tuple]" = OrderedDict()


def memo_get(key: tuple) -> Optional[tuple]:
    hit = _MEMO.get(key)
    if hit is not None:
        _MEMO.move_to_end(key)
    return hit


def memo_put(key: tuple, value: tuple) -> None:
    _MEMO[key] = value
    _MEMO.move_to_end(key)
    while len(_MEMO) > MEMO_MAX:
        _MEMO.popitem(last=False)


def clear_memo() -> None:
    _MEMO.clear()


def profile_key(prof: Any) -> tuple:
    from ..found import _profile_doc
    return tuple(sorted(_profile_doc(prof).items()))


def size_key(size_kw: dict) -> tuple:
    def r(v):
        if v is None:
            return None
        if isinstance(v, (tuple, list)):
            return tuple(r(x) for x in v)
        if isinstance(v, bool):
            return v
        return round(float(v), 9)
    return tuple(sorted((k, r(v)) for k, v in (size_kw or {}).items()))


def found_job(source: Any, profile: Any, size_kw: dict, *, result: Any = None, reasons: Any = None,
              base: Optional[tuple] = None, intent: str = "preserve", cancel_token: Any = None) -> tuple:
    """Background: the part cut at the size (`found.stack_for`, as the optimizer cuts it) — or `base` = (stack, scaled
    mesh, readings) of an earlier list at the same size — then `found.gather` (with the slice when it is of this part
    at this size).  Returns (Found, stack, scaled mesh)."""
    from .. import found as F
    if base is not None:
        st, m2, rd = base
    else:
        st, m2 = F.stack_for(source, profile, **dict(size_kw or {}))
        rd = None
    fd = F.gather(st, profile, mesh=m2, result=result, reasons=reasons, intent=intent, cancel=cancel_token,
                  readings=rd)
    return fd, st, m2


def _line_tip(ln: Any) -> str:
    tip = ln.detail or ""
    if DETAIL.get("on") and ln.source:                 # Engineering detail: where the line comes from
        tip = (tip + "\n" if tip else "") + f"From: {ln.source}"
    return tip


def _fact_sev(ln: Any) -> str:
    return {"ok": "ok", "warn": "warn"}.get(ln.status, "info")


def _adapt_sev(ln: Any) -> str:
    return "ok" if ln.applies else "info"


class FoundPanel(QWidget):
    """The list: a folding section titled "What Tartnik found", one summary line under its header, then one line per
    fact and one per adaptation (`set_found`)."""

    def __init__(self, *, expanded: bool = False, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("FoundPanel")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.section = CollapsibleSection(TITLE, expanded=expanded, key="found")
        self.section.content.setProperty("uiText", "detail")       # a Details body: the longer text lives here
        lay.addWidget(self.section)
        self.summary = label("", "caption", wrap=True)     # wrapped: a long line never widens the inspector
        self.summary.setObjectName("FoundSummary")
        self.section.layout().insertWidget(1, self.summary)
        self.status = StatusLine("info", "", small=True)
        self.status.hide()
        self.section.layout().insertWidget(2, self.status)
        b = self.section.body
        b.setSpacing(1)
        self.facts_head = overline("Found")
        b.addWidget(self.facts_head)
        self.facts_box = QVBoxLayout()
        self.facts_box.setSpacing(1)
        b.addLayout(self.facts_box)
        b.addSpacing(SP["xs"])
        self.adapt_head = overline(ADAPT_HEAD)
        b.addWidget(self.adapt_head)
        self.adapt_box = QVBoxLayout()
        self.adapt_box.setSpacing(1)
        b.addLayout(self.adapt_box)
        self.notes = label("", "caption", wrap=True)
        self.notes.hide()
        b.addWidget(self.notes)
        self.found: Any = None
        self.where = ""
        self.fact_lines: list[StatusLine] = []
        self.adapt_lines: list[StatusLine] = []
        self.clear()

    # ------------------------------------------------------------------ states
    def clear(self) -> None:
        self.found = None
        self.summary.setText("")
        self.summary.hide()
        self.status.hide()
        self._rows(None)
        self.hide()

    def set_busy(self, text: str = BUSY_TEXT) -> None:
        self.show()
        self.status.set("info", A.esc(text))
        self.status.setToolTip("")
        self.status.show()
        if self.found is None:
            self.summary.hide()
            self._rows(None)

    def set_note(self, text: str) -> None:
        """No list at this size, and why (one line): e.g. a size too large to read without asking."""
        self.show()
        self.found = None
        self._rows(None)
        self.summary.hide()
        self.status.set("info", A.esc(text))
        self.status.setToolTip("")
        self.status.show()

    def set_failed(self, exc: BaseException) -> None:
        self.show()
        self.found = None
        self._rows(None)
        self.summary.hide()
        self.status.set("warn", A.esc(f"Not read: {exc.__class__.__name__}"))
        self.status.setToolTip(str(exc))
        self.status.show()

    def set_found(self, found: Any, *, where: str = "") -> None:
        """Show `found` (an `ajslice.found.Found`); `where` = the size it was read at, said in the summary's tooltip."""
        self.found, self.where = found, where
        self.show()
        self.status.hide()
        s = found.summary()
        self.summary.setText(s if len(s) <= 100 else s[:99] + "…")
        tip = f"Read at {found.height_um:,.0f} µm tall, {found.n_layers:,} layers"
        tip += (", with the slice at this size." if found.sliced else
                "; the lines that need the slice's flags wait for a slice at this size.")
        if where:
            tip += f" {where}"
        self.summary.setToolTip(tip)
        self.summary.show()
        self._rows(found)

    def lines(self) -> list[str]:
        """The texts the panel shows (facts, then adaptations) — tests and the screenshot check."""
        return [w.text() for w in self.fact_lines + self.adapt_lines]

    # ------------------------------------------------------------------ rows
    def _rows(self, found: Any) -> None:
        clear_layout(self.facts_box)
        clear_layout(self.adapt_box)
        self.fact_lines, self.adapt_lines = [], []
        on = found is not None
        self.facts_head.setVisible(on)
        self.adapt_head.setVisible(on)
        self.notes.hide()
        if not on:
            return
        none = [ln for ln in found.facts if ln.count == 0 and ln.key not in ("bodies", "links", "overhangs")]
        for ln in found.facts:
            if ln in none:
                continue
            w = StatusLine(_fact_sev(ln), f"<b>{A.esc(ln.title)}</b> · {A.esc(ln.text)}", small=True)
            w.setToolTip(_line_tip(ln))
            self.facts_box.addWidget(w)
            self.fact_lines.append(w)
        if none:                                       # what was looked for and not found: one line
            w = StatusLine("info", A.esc("Not found: " + ", ".join(ln.title.lower() for ln in none)), small=True)
            w.setToolTip("\n".join(f"{ln.title}: {ln.detail}" for ln in none if ln.detail))
            self.facts_box.addWidget(w)
            self.fact_lines.append(w)
        for ln in found.adaptations:
            w = StatusLine(_adapt_sev(ln), A.esc(ln.text), small=True)
            w.setToolTip(_line_tip(ln))
            self.adapt_box.addWidget(w)
            self.adapt_lines.append(w)
        if found.notes:
            self.notes.setText(found.notes[0][:100])
            self.notes.setToolTip("\n".join(found.notes))
            self.notes.show()

    def plain_lines(self) -> list[str]:
        """The rows as plain text (no markup)."""
        import html
        import re
        return [html.unescape(re.sub(r"<[^>]+>", "", t)) for t in self.lines()]


class FoundRunner(QObject):
    """Reads the list for one panel in the background: `request(...)` with the part, the profile, the size and the
    slice on screen; a newer request cancels the older one; a list read before (here or by the other panel, at the
    same size) is shown at once (`_MEMO`)."""

    def __init__(self, panel: FoundPanel, parent: Optional[QObject] = None, *,
                 intent: Optional[Callable[[], str]] = None) -> None:
        super().__init__(parent)
        from .tasks import Background
        self.panel = panel
        self.bg = Background(self, max_workers=1)
        self.key: Optional[tuple] = None
        self._intent = intent
        self.last: Optional[tuple] = None                  # (key, Found) shown

    def intent(self) -> str:
        try:
            return str(self._intent()) if callable(self._intent) else "preserve"
        except Exception:
            return "preserve"

    def clear(self) -> None:
        self.key = None
        self.last = None
        self.bg.cancel("found")
        self.panel.clear()

    def hold(self, text: str) -> None:
        """No list now (the size is too large to read without asking): any read stops, the panel says why."""
        self.key = None
        self.last = None
        self.bg.cancel("found")
        self.panel.set_note(text)

    def busy(self) -> bool:
        return self.bg.busy("found")

    def wait(self, timeout_s: float = 120.0) -> bool:
        """Tests / screenshots: wait for the list to arrive."""
        return self.bg.wait_idle(timeout_s)

    def request(self, ident: Any, source: Any, profile: Any, size_kw: dict, *, result: Any = None,
                reasons: Any = None, where: str = "") -> None:
        """Read (or show from memory) the list of `source` (a mesh as loaded, or a slice result) cut at `size_kw`
        (`found.stack_for` keywords) with `profile`; `ident` names the model (its hash); `result` / `reasons` = the
        slice on screen (used only when it is of this part at this size)."""
        if source is None or profile is None:
            self.clear()
            return
        base_key = (ident, profile_key(profile), size_key(size_kw))
        key = base_key + (id(result) if result is not None else None,)
        if key == self.key and (self.busy() or self.last is not None and self.last[0] == key):
            return
        self.key = key
        hit = memo_get(key)
        if hit is not None:
            self._show(key, hit[0], where)
            return
        base = memo_get(base_key + (None,))
        base_t = (base[1], base[2], base[0].readings) if base is not None else None
        if base_t is not None and result is None:
            self._show(key, base[0], where)
            return
        self.panel.set_busy()
        src = source.copy() if hasattr(source, "copy") and hasattr(source, "faces") else source
        self.bg.submit_job("found", found_job, src, profile, dict(size_kw or {}), result=result, reasons=reasons,
                           base=base_t, intent=self.intent(),
                           on_done=lambda out, k=key, bk=base_key, w=where: self._done(k, bk, out, w),
                           on_error=lambda exc, k=key: self._failed(k, exc))

    def _done(self, key: tuple, base_key: tuple, out: tuple, where: str) -> None:
        fd, st, m2 = out
        memo_put(key, (fd, st, m2))
        if not fd.sliced:                               # read without a slice: the list at this size, for reuse
            memo_put(base_key + (None,), (fd, st, m2))
        if key != self.key:
            return
        self._show(key, fd, where)

    def _failed(self, key: tuple, exc: BaseException) -> None:
        if key != self.key:
            return
        from ..progress import Cancelled
        from .tasks import JobCancelled
        if isinstance(exc, (JobCancelled, Cancelled)):
            return
        log.warning("What Tartnik found: not read (%s)", exc)
        self.panel.set_failed(exc)

    def _show(self, key: tuple, fd: Any, where: str) -> None:
        from .. import found as F
        if fd.intent != self.intent():
            fd = F.compose(fd.readings, intent=self.intent())
        self.last = (key, fd)
        self.panel.set_found(fd, where=where)

    def set_intent(self, intent: str) -> None:
        """The optimizer's intent changed: the adaptation lines are recomposed (no finder runs)."""
        if self.last is None:
            return
        from .. import found as F
        key, fd = self.last
        fd = F.compose(fd.readings, intent=intent)
        self.last = (key, fd)
        self.panel.set_found(fd, where=self.panel.where)
