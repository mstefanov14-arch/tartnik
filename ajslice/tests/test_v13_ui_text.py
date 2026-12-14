"""
v1.3 — the text rules, checked on the LIVE window (not a source scan).

The real window is opened offscreen at 1600 × 1000 and driven through `gui/demo.py`'s demo states (`DEMOS`), in both
themes; every VISIBLE widget is walked and checked against the text rules (COMMON / PLAN_v1.3 §3):

* buttons (QPushButton, QToolButton, segmented items) — ≤ 3 words;
* labels and titles (field labels, check boxes, headings, section headers, tab texts, group titles, table headers,
  open menus' items, combo boxes, chart text) — ≤ 6 words;
* a caption (a wrapped or long QLabel, a view's painted caption line, a placeholder) — one line, ≤ 100 characters;
* no "(ours)" in visible text OR in tooltips (our estimates say "(est.)");
* no inline "[ASSUMED]" / "[VERIFY]" / "[MISSING]" in visible text (they show as badges);
* v1.3 fix round (2026-11-07), on what the screen shows (tooltips, table cells and read-only text areas exempt):
  (a) no sentence or caption of ≥ 4 words shown twice on one screen — numbers and whitespace normalised, a text
      inside a longer one counts; (b) no raw identifier — snake_case, camelCase / Hungarian (gDblRapidSpeed), a file
      name that is not the user's own; (c) no person's name and no ISO date (yyyy-mm-dd).

Words are counted as the screen shows them: a number with its unit is one word ("4 × 4 mm", "Ø1,200 µm", "40°",
"25 layers"), a file name is one word, and a lone symbol (·, —, →, ×, /, =) is none.

Exempt from the LENGTH rules (they are where longer text goes): an expanded *Why* / *Details* body (WhyDropdown, a
CollapsibleSection the app marks uiText=detail, an ⓘ popover), read-only text areas (logs, the user guide in the help
viewer, the run sheet) and table cells.  "(ours)" is checked there too.  The allow-list (`ALLOW`) holds only text the
user typed or loaded — one entry: a widget marked uiText=user (a user preset's own label).  Rule (b) and (c) also
leave out the user's own names (`user_names`): the files the demo opened or the window wrote (on disk under the test's
folder or the fixtures) and names made from them (the model's stem + "_B1.lsp"), and the ids of the user's own presets
and inks.

A failure names the demo, the theme, the widget's object path and its text.

Demos left out of the walk (`SKIP`, each well past "a few seconds" on the 2-CPU box) and where their pages are covered:
* jointed, jointed_use (≈ 65 s each, a real optimizer run on the link pair) → `test_optimize_sheet_with_a_fake_result`
  (the compare page with a jointed pin-hinge pane — its link line, Why and link map —, a solid body and a lattice infill
  design with its cut-away), and `optimized` (the banner and toast after *Use this design*);
* no_candidate (≈ 40 s) → `test_find_a_size_in_the_sheet` (the no-candidate banner, Find a size's caption, table and
  result line, the closest attempt under its warning);
* opt_running, opt_running_closed (≈ 30 s, a live worker process) → `optimizer`, `opt_cancelled`, `opt_crashed`;
* slicing (≈ 55 s, the Eiffel) → `result` (the busy line is built ≤ 100 characters).
The Echem tab (no demo state) → `test_the_echem_tab`; the help viewer's chrome → `test_the_help_window_chrome`.

The full walk (every other demo, both themes, ≈ 20 min) is marked `slow`; the unmarked part — the checker's own
tests, the display helpers, eight main pages in the dark theme and the direct constructions in the dark theme — runs
in ≈ 2–3 min.  AJSLICE_UI_TEXT_SHOTS=<folder> also saves one 1600 × 1000 PNG per state and theme.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

SIZE = (1600, 1000)
MAX_BUTTON_WORDS = 3
MAX_LABEL_WORDS = 6
MAX_CAPTION_CHARS = 100

OURS = re.compile(r"\(ours\)|\bours\)|\(ours\b", re.IGNORECASE)
MARKERS = re.compile(r"\[(ASSUMED|VERIFY|MISSING)\b")
TITLE_ROLES = {"title", "heading", "overline", "why-heading", "h1", "h2", "display", "disclosure", "sheet-title"}
#: a QLabel with one of these roles is a field's label (≤ 6 words), never a caption
LABEL_ROLES = {"label", "kv-key"}
DETAIL_ROLES = {"why-body", "popover", "basis"}

# --------------------------------------------------------------------------- #
# words as the screen shows them
# --------------------------------------------------------------------------- #
_FILE = re.compile(r"[\w\-.~/\\:]*[\w\-]\.(?:stl|lsp|ajslice|csv|png|jpe?g|tiff?|bmp|json|md|txt|3mf|obj|ply|off|zip|"
                   r"dxf|html?|pdf|ini|log|exe|py)\b", re.IGNORECASE)
_NUM = r"(?:[~≈<>≤≥±+\-−]\s?)?(?:[Øø⌀]\s?)?\d[\d,.  ']*"
_UNIT = (r"(?:µm|μm|um|nm|mm|cm|m|%|°C|°|ms|s|min|h|K|kg|mg|g|mAh|mA|V|Hz|px|mL|ml|µL|psi|sccm|C|kB|MB|GB|B|"
         r"layers?)(?:\s?/\s?(?:µm|μm|mm|cm²|cm³|cm|s|px|h|min|layer))?[²³]?")
_QUANT = re.compile(rf"(?<![\w.]){_NUM}(?:\s?[×x–\-]\s?{_NUM})*(?:\s?{_UNIT})?(?![\w])")


def words(text: str) -> int:
    """The number of words `text` shows: a quantity with its unit is one, a file name is one, a lone symbol none."""
    t = str(text or "").replace(" ", " ").replace(" ", " ").replace(" ", " ")
    t = _FILE.sub("F", t)
    t = _QUANT.sub("Q", t)
    return sum(1 for tok in t.split() if re.search(r"\w", tok))


def plain(w) -> str:
    """What a QLabel shows (rich text → its plain text; ParaLabel's paragraphs, not its source)."""
    from PySide6.QtGui import QTextDocument, Qt
    from PySide6.QtWidgets import QLabel
    raw = QLabel.text(w)
    fmt = w.textFormat()
    rich = fmt == Qt.TextFormat.RichText or (fmt == Qt.TextFormat.AutoText and Qt.mightBeRichText(raw))
    if fmt == Qt.TextFormat.MarkdownText:
        d = QTextDocument()
        d.setMarkdown(raw)
        raw = d.toPlainText()
    elif rich:
        d = QTextDocument()
        d.setHtml(raw)
        raw = d.toPlainText()
    return raw.replace(" ", "\n").replace(" ", "\n").replace("￼", "").strip()


def mnemonic(text: str) -> str:
    return re.sub(r"&(.)", r"\1", str(text or ""))


# --------------------------------------------------------------------------- #
# the walk
# --------------------------------------------------------------------------- #
@dataclass
class Item:
    path: str
    kind: str          # button | title | field | label | caption | menu | combo | placeholder | cell | text | graphic | tip
    text: str
    detail: bool       # inside a Why / Details body, a popover or a read-only text area: length rules off
    widget: object = None


def _name(w) -> str:
    from PySide6.QtWidgets import QWidget
    n = QWidget.objectName(w)
    cls = type(w).__name__
    if n and not n.startswith("qt_"):
        return f"{cls}#{n}"
    p = QWidget.parentWidget(w)
    if p is None:
        return cls
    sibs = [c for c in p.children() if type(c) is type(w)]
    return f"{cls}[{sibs.index(w)}]" if len(sibs) > 1 else cls


def obj_path(w) -> str:
    from PySide6.QtWidgets import QWidget
    parts = []
    while w is not None:
        parts.append(_name(w))
        w = QWidget.parentWidget(w)
    near = list(reversed(parts[:14]))                    # the widget and its 13 nearest ancestors
    return ("…/" if len(parts) > 14 else "") + "/".join(near)


def _in_detail(w) -> bool:
    from PySide6.QtWidgets import QPlainTextEdit, QTextEdit, QWidget
    x = w
    while x is not None:
        if QWidget.property(x, "role") in DETAIL_ROLES or isinstance(x, (QTextEdit, QPlainTextEdit)):
            return True
        if QWidget.property(x, "uiText") == "detail":     # a Details block the app marks as such
            return True
        x = QWidget.parentWidget(x)
    return False


def _in_data(w) -> bool:
    """v1.3 fix round (2026-11-07): inside a widget the app marks uiText=data — a list of data laid out as labels (the
    About sheet's packages and licences, the diagnostics zip's files): checked like table cells."""
    from PySide6.QtWidgets import QWidget
    x = w
    while x is not None:
        if QWidget.property(x, "uiText") == "data":
            return True
        x = QWidget.parentWidget(x)
    return False


def _visible(w) -> bool:
    from PySide6.QtWidgets import QWidget
    return QWidget.isVisible(w) and QWidget.width(w) > 0 and QWidget.height(w) > 0


def _tool_text_shown(b) -> bool:
    from PySide6.QtCore import Qt
    if not b.text():
        return False
    st = b.toolButtonStyle()
    if st == Qt.ToolButtonStyle.ToolButtonIconOnly:
        return False
    if st == Qt.ToolButtonStyle.ToolButtonFollowStyle and not b.icon().isNull():
        return False
    return True


def walk(root) -> Iterator[Item]:
    """Every visible text under `root` (a top-level widget), as the screen shows it, with its kind."""
    from PySide6.QtWidgets import (QAbstractButton, QAbstractItemView, QCheckBox, QComboBox, QGraphicsSimpleTextItem,
                                   QGraphicsTextItem, QGraphicsView, QGroupBox, QLabel, QLineEdit, QMenu,
                                   QPlainTextEdit, QPushButton, QRadioButton, QTabBar, QTextEdit, QToolButton,
                                   QWidget)
    from PySide6.QtCore import Qt
    todo = [root] + root.findChildren(QWidget)
    for w in todo:
        if not _visible(w):
            continue
        path = obj_path(w)
        det = _in_detail(w)
        tip = QWidget.toolTip(w)
        if tip:
            yield Item(path, "tip", tip, True, w)
        role = QWidget.property(w, "role")
        if isinstance(w, QLabel):
            t = plain(w)
            if not t:
                continue
            kind = QWidget.property(w, "uiText")         # a widget may say what it is ("label" / "caption")
            if _in_data(w):
                yield Item(path, "cell", t, True, w)
            elif kind == "caption":                       # a sentence styled large (a warning): caption rules
                yield Item(path, "caption", t, det, w)
            elif role in TITLE_ROLES:
                yield Item(path, "title", t, det, w)
            elif kind == "label" or role in LABEL_ROLES:
                yield Item(path, "field", t, det, w)
            elif w.wordWrap() or words(t) > MAX_LABEL_WORDS or "\n" in t:      # a caption: a wrapped or long label
                yield Item(path, "caption", t, det, w)
            else:
                yield Item(path, "label", t, det, w)
        elif isinstance(w, (QCheckBox, QRadioButton)):
            if w.text():
                yield Item(path, "field", mnemonic(w.text()), det, w)
        elif isinstance(w, QToolButton):
            if _tool_text_shown(w):
                yield Item(path, "title" if role in TITLE_ROLES else "button", mnemonic(w.text()), det, w)
        elif isinstance(w, (QPushButton, QAbstractButton)):
            if w.text():
                yield Item(path, "button", mnemonic(w.text()), det, w)
        elif isinstance(w, QTabBar):
            for i in range(w.count()):
                if w.isTabVisible(i) and w.tabText(i):
                    yield Item(f"{path}:tab[{i}]", "title", mnemonic(w.tabText(i)), det, w)
                if w.tabToolTip(i):
                    yield Item(f"{path}:tab[{i}]", "tip", w.tabToolTip(i), True, w)
        elif isinstance(w, QGroupBox):
            if w.title():
                yield Item(path, "title", mnemonic(w.title()), det, w)
        elif isinstance(w, QComboBox):
            if w.currentText():
                yield Item(path, "combo", w.currentText(), det, w)
        elif isinstance(w, QLineEdit):
            if not w.text() and w.placeholderText():
                yield Item(path, "placeholder", w.placeholderText(), det, w)
        elif isinstance(w, (QTextEdit, QPlainTextEdit)):
            t = w.toPlainText()
            if t.strip():
                yield Item(path, "text", t, True, w)
        elif isinstance(w, QMenu):
            for a in w.actions():
                if a.isVisible() and not a.isSeparator() and a.text():
                    yield Item(f"{path}:action", "menu", mnemonic(a.text()).split("\t")[0], det, w)
        if callable(getattr(w, "shown_lines", None)) and type(w).__name__ == "Caption":   # a view's painted caption
            for i, line in enumerate(w.shown_lines()):
                t = "".join(str(x[0]) for x in line).strip()
                if t:
                    yield Item(f"{path}:line[{i}]", "caption", t, det, w)
        if type(w).__name__ == "Legend" and not getattr(w, "collapsed", True):           # a view's painted legend
            for i, e in enumerate(getattr(w, "entries", None) or []):
                if len(e) >= 3 and str(e[2]).strip():
                    yield Item(f"{path}:entry[{i}]", "graphic", str(e[2]).strip(), det, w)
        if isinstance(w, QAbstractItemView) and w.model() is not None:
            yield from _view_items(w, path)
        if isinstance(w, QGraphicsView) and w.scene() is not None:
            for gi in w.scene().items():
                if not gi.isVisible():
                    continue
                if isinstance(gi, QGraphicsTextItem):
                    t = gi.toPlainText().strip()
                elif isinstance(gi, QGraphicsSimpleTextItem):
                    t = gi.text().strip()
                else:
                    continue
                if t:
                    yield Item(f"{path}:scene", "graphic", t, det, w)


def _view_items(v, path: str) -> Iterator[Item]:
    from PySide6.QtCore import QModelIndex, Qt
    m = v.model()
    root = v.rootIndex() if v.rootIndex().isValid() else QModelIndex()
    try:
        ncols = m.columnCount(root)
    except TypeError:                                    # (a list model: one column, its columnCount is private)
        ncols = 1
    rows, cols = min(m.rowCount(root), 200), min(max(ncols, 1), 30)
    for c in range(cols):
        h = m.headerData(c, Qt.Orientation.Horizontal, Qt.ItemDataRole.DisplayRole)
        if h and hasattr(v, "isColumnHidden") and not v.isColumnHidden(c):
            yield Item(f"{path}:header[{c}]", "title", str(h), False, v)
        ht = m.headerData(c, Qt.Orientation.Horizontal, Qt.ItemDataRole.ToolTipRole)
        if ht:
            yield Item(f"{path}:header[{c}]", "tip", str(ht), True, v)
    for r in range(rows):
        for c in range(cols):
            ix = m.index(r, c, root)
            d = m.data(ix, Qt.ItemDataRole.DisplayRole)
            if d not in (None, ""):
                yield Item(f"{path}:cell[{r},{c}]", "cell", str(d), True, v)
            t = m.data(ix, Qt.ItemDataRole.ToolTipRole)
            if t:
                yield Item(f"{path}:cell[{r},{c}]", "tip", str(t), True, v)


def top_levels(win) -> list:
    """The window + what a headless grab paints over it: open menus, message boxes, popovers, the help viewer."""
    from PySide6.QtWidgets import QApplication
    out = [win]
    for w in QApplication.topLevelWidgets():
        if w is not win and _visible(w):
            out.append(w)
    return out


# --------------------------------------------------------------------------- #
# the allow-list: text the user typed or loaded (never our own words)
# --------------------------------------------------------------------------- #
@dataclass
class Allow:
    match: Callable[[Item], bool]
    reason: str


def _endswith(*names):
    return lambda it: any(re.search(rf"(^|/){re.escape(n)}(\[\d+\])?(:|$|/)", it.path) for n in names)


def _user_text(it: Item) -> bool:
    from PySide6.QtWidgets import QWidget
    w = it.widget
    while w is not None:
        if QWidget.property(w, "uiText") == "user":
            return True
        w = QWidget.parentWidget(w)
    return False


#: each entry: what it matches and why it may be longer (text the user typed or loaded, never our own words)
ALLOW: list[Allow] = [
    Allow(_user_text, "typed or loaded by the user (a preset's or an ink's own label, a file name, notes) — the "
                      "widget marks it uiText=user"),
    # 2026-12-13 (1.9): the optimizer option's name as agreed for 1.9 has 8 words, over the 6-word label rule — this
    # one label, matched exactly (the sheet's box and the Settings navigator's row); any other long label still fails
    Allow(lambda it: it.text.strip() == "Allow elements that cannot print to be lost",
          "the optimizer option's agreed name (1.9), one exact label"),
]


def allowed(it: Item) -> Optional[str]:
    for a in ALLOW:
        try:
            if a.match(it):
                return a.reason
        except Exception:
            continue
    return None


# --------------------------------------------------------------------------- #
# the rules
# --------------------------------------------------------------------------- #
#: v1.3 fix round (2026-11-07) — three more rules, on what the screen shows (tooltips, table cells, read-only text
#: areas and the user's own text exempt):
#: (a) no sentence or caption of ≥ 4 words shown twice on one screen (numbers and whitespace normalised; a text
#:     inside a longer one counts);
#: (b) no raw identifier: snake_case, camelCase / Hungarian names (gDblRapidSpeed), a file name that is not the
#:     user's own;
#: (c) no person's name and no ISO date.
REPEAT_MIN_WORDS = 4
REPEAT_KINDS = {"label", "caption", "field", "title", "graphic", "placeholder"}
SNAKE = re.compile(r"(?<![\w\-.])[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]*[A-Za-z0-9](?![\w])")
CAMEL = re.compile(r"(?<![\w\-.])[a-z]+(?:[A-Z][a-z0-9]+)+(?![\w])")
#: units and product names that look like camelCase and are not identifiers
CAMEL_OK = {"mAh", "mAs", "kPa", "mPa", "kHz", "mHz", "mWh", "kWh", "iPad", "iPhone", "eV", "mV", "mL", "µL"}
PERSON = re.compile(r"\bMike(?:'s)?\b|\bBuilder [A-Z]\b")
ISO_DATE = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")


def _norm(t: str) -> str:
    """Numbers and whitespace written one way ("1,412" = "1412", "60.3 %" = "60.3%"), lower case."""
    t = str(t or "").replace(" ", " ").replace(" ", " ").replace(" ", " ").replace("\u2060", "")
    t = re.sub(r"(?<=\d)[, ](?=\d{3}(?!\d))", "", t)
    t = re.sub(r"(?<=\d)\s+(?=[%°])", "", t)
    return re.sub(r"\s+", " ", t).strip().strip(".:;,").strip().lower()


def _units(t: str) -> set[str]:
    """The whole text, each of its lines and each sentence — the ones of ≥ 4 words, normalised."""
    out = {t}
    for line in str(t).splitlines():
        out.add(line)
        out.update(re.split(r"(?<=[.!?])\s+(?=[A-Z0-9“\"(•])", line))
    return {_norm(u) for u in out if words(u) >= REPEAT_MIN_WORDS}


def _ancestor(w, test):
    from PySide6.QtWidgets import QWidget
    x = QWidget.parentWidget(w) if w is not None else None
    while x is not None:
        if test(x):
            return x
        x = QWidget.parentWidget(x)
    return None


def _surface(it: Item):
    """The surface an item is read on: the sheet over the window (its own screen), else the top-level window."""
    from PySide6.QtWidgets import QWidget
    sh = _ancestor(it.widget, lambda x: type(x).__name__.endswith("Sheet") or QWidget.isWindow(x))
    return sh


def _scope(it: Item):
    """A Why / Details body an item sits in (a repeat counts only inside the same one), else None."""
    from PySide6.QtWidgets import QWidget
    if not it.detail:
        return None
    return _ancestor(it.widget, lambda x: type(x).__name__ == "WhyDropdown" or QWidget.property(x, "uiText") == "detail"
                     or QWidget.property(x, "role") in DETAIL_ROLES)


def _pane(it: Item):
    """A side-by-side column (the compare page's CandidatePane): the same row in each is a table's rows."""
    return _ancestor(it.widget, lambda x: type(x).__name__.endswith("Pane"))


def _onscreen(it: Item) -> bool:
    """Not scrolled out of its scroll area (a part of it is in the window's visible region)."""
    from PySide6.QtWidgets import QWidget
    try:
        return not QWidget.visibleRegion(it.widget).isEmpty()
    except Exception:
        return True


def _gl_fallback(it: Item) -> bool:
    return _ancestor(it.widget, lambda x: type(x).__name__ == "GLFallback") is not None


#: (a)'s allow-list: repeats that are not the same thing said twice
REPEAT_OK: list[Allow] = [
    Allow(_gl_fallback, "the no-OpenGL fallback: the offscreen platform has no OpenGL, so each 3D view (the window's "
                        "and each compare pane's) shows its own — never on a machine with OpenGL"),
]


def repeats(items) -> list[tuple[str, Item]]:
    """(a): a text (or a sentence of it) of ≥ 4 words that another visible text on the same screen shows too — the same
    surface (a sheet is its own), both on screen (not scrolled away), outside a Why / Details body or inside the same
    one; the same row of two side-by-side compare panes is a table's row (not a repeat)."""
    cand = [it for it in items if it.kind in REPEAT_KINDS and not allowed(it)
            and not any(a.match(it) for a in REPEAT_OK) and _onscreen(it)]
    info = [(it, f" {_norm(it.text)} ", _surface(it), _scope(it), _pane(it)) for it in cand]
    out, seen = [], set()
    for it, _n, surf, scope, pane in info:
        for u in sorted(_units(it.text), key=len):
            if not u or u in seen:
                continue
            pat = re.compile(rf"(?<![\w#]){re.escape(u)}(?![\w#])")
            other = next((o for o, n, s2, sc2, p2 in info
                          if o.path != it.path and s2 is surf and sc2 is scope
                          and not (pane is not None and p2 is not None and p2 is not pane) and pat.search(n)), None)
            if other is not None:
                seen.add(u)
                out.append((f"shown twice on one screen (also {other.path})", it))
                break
    return out


#: an absolute path in a line (a toast's "Saved … to /tmp/…"): the user's own when its first folders are on disk
_ABS_PATH = re.compile(r"(?:(?<=\s)|^)(?:~|[A-Za-z]:)?[/\\][^\s'\"]+")


def _exists(path: str) -> bool:
    """The path's first two folders are on disk (a folder name elided in the middle, "ajslice_demo_l…s", matches by
    its two ends)."""
    parts = [x for x in re.split(r"[/\\]", path.replace("~", str(Path.home()), 1)) if x]
    if len(parts) < 2:
        return False
    cur = Path("/" if path.startswith(("/", "~")) else ".")
    for comp in parts[:2]:
        if "…" in comp:
            pre, suf = comp.split("…", 1)
            hit = next((c for c in cur.iterdir() if c.is_dir() and c.name.startswith(pre) and c.name.endswith(suf)),
                       None) if cur.is_dir() else None
            if hit is None:
                return False
            cur = hit
        else:
            cur = cur / comp
            if not cur.is_dir():
                return False
    return True


def raw_names(t: str, user_names=frozenset()) -> list[str]:
    """(b) + (c): the raw identifiers, file names, person names and ISO dates in `t` (the user's own names left out)."""
    own = {str(n).lower() for n in user_names}
    stems = tuple(n for n in own if len(n) >= 4 and "." not in n)
    t = _ABS_PATH.sub(lambda m: " " if _exists(m.group(0)) else m.group(0), str(t).replace("\u2060", ""))

    def mine(name: str) -> bool:                  # the user's file, or a file named after it ("<stem>_B1.lsp")
        nm = Path(name.replace("\\", "/")).name.lower()
        return nm in own or nm.startswith(stems)
    t2 = _FILE.sub(lambda m: " " if mine(m.group(0)) else m.group(0), str(t))
    low = t2.lower()
    for n in sorted((n for n in own if len(n) >= 4 and n in low), key=len, reverse=True):   # the user's own names
        t2 = re.sub(rf"(?<![\w]){re.escape(n)}(?![\w])", " ", t2, flags=re.IGNORECASE)
    got = []
    for m in _FILE.finditer(t2):
        got.append(f"file name {m.group(0)!r}")
    t3 = _FILE.sub(" ", t2)
    for m in SNAKE.finditer(t3):
        if m.group(0).lower() not in own:
            got.append(f"identifier {m.group(0)!r}")
    for m in CAMEL.finditer(t3):
        if m.group(0) not in CAMEL_OK and m.group(0).lower() not in own:
            got.append(f"identifier {m.group(0)!r}")
    got += [f"person {m.group(0)!r}" for m in PERSON.finditer(t3)]
    got += [f"ISO date {m.group(0)!r}" for m in ISO_DATE.finditer(t3)]
    return got


def violations(items, user_names=frozenset()) -> list[tuple[str, Item]]:
    items = list(items)
    out = []
    for it in items:
        t = it.text
        if OURS.search(t):
            out.append(("says (ours)", it))
        if it.kind == "tip":
            continue
        if not it.detail and MARKERS.search(t) and it.kind != "text":
            out.append(("inline [MARKER]", it))
        if it.kind not in ("cell", "text") and not allowed(it):
            for what in raw_names(t, user_names):
                out.append((f"shows {what}", it))
        if it.detail or it.kind in ("cell", "text"):
            continue
        if allowed(it):
            continue
        n = words(t)
        if it.kind == "button" and n > MAX_BUTTON_WORDS:
            out.append((f"button {n} words > {MAX_BUTTON_WORDS}", it))
        elif it.kind in ("title", "menu", "combo", "graphic", "field") and n > MAX_LABEL_WORDS:
            if it.kind == "graphic" and "\n" not in t and len(t) <= MAX_CAPTION_CHARS:
                continue
            out.append((f"{it.kind} {n} words > {MAX_LABEL_WORDS}", it))
        elif it.kind in ("caption", "placeholder"):
            if "\n" in t:
                out.append(("caption over one line", it))
            elif len(t) > MAX_CAPTION_CHARS:
                out.append((f"caption {len(t)} chars > {MAX_CAPTION_CHARS}", it))
    return out + repeats(items)


def describe(demo: str, theme: str, v: tuple[str, Item]) -> str:
    why, it = v
    t = it.text.replace("\n", " ⏎ ")
    return f"[{demo} · {theme}] {why}: {it.path}: {t[:240]!r}"


# --------------------------------------------------------------------------- #
# the window, a demo state, the walk
# --------------------------------------------------------------------------- #
THEMES = ("dark", "light")
#: the direct constructions: dark unmarked, light with the full walk (slow)
THEME_PARAMS = [pytest.param("dark", id="dark"), pytest.param("light", marks=pytest.mark.slow, id="light")]
#: demos left out of the walk — each runs longer than "a few seconds" (timed offscreen on the 2-CPU build box); their
#: pages are covered as the module doc says
SKIP = {"jointed": "a real optimizer run on the link pair (≈ 65 s); its panes: test_optimize_sheet_with_a_fake_result",
        "jointed_use": "the same run + Use this design (≈ 65 s); the jointed banner: optimized",
        "slicing": "slices the Eiffel fixture (≈ 55 s); the busy line is one line by construction",
        "no_candidate": "a real optimizer run forced empty (≈ 40 s); the empty banner: test_find_a_size_in_the_sheet",
        "opt_running": "a live worker process (≈ 30 s); the setup page's text: optimizer",
        "opt_running_closed": "a live worker process (≈ 30 s); the window around it: result"}
#: the unmarked subset (one theme): the main pages, < 3 min with the direct constructions below
FAST = ("empty", "flags", "optimizer", "parametric", "lattice_ps", "electrode_ink", "export", "presets_inks")
#: AJSLICE_UI_TEXT_SHOTS=<folder>: also save one 1600 × 1000 PNG per state and theme (<folder>/<theme>/<name>.png)
SHOTS = os.environ.get("AJSLICE_UI_TEXT_SHOTS", "")


def _qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    if app is None:
        QCoreApplication.setApplicationName("ajslice")
        app = QApplication(["ajslice"])
    from ajslice.gui import app as A
    A._brand(app)
    A._SHOW_BOXES = False
    return app


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    return _qapp()


@pytest.fixture(autouse=True)
def _library_env():
    """`_window` points AJSLICE_LIBRARY at the test's own folder; put it back afterwards."""
    old = os.environ.get("AJSLICE_LIBRARY")
    yield
    if old is None:
        os.environ.pop("AJSLICE_LIBRARY", None)
    else:
        os.environ["AJSLICE_LIBRARY"] = old


def _window(theme: str, tmp: Path):
    from PySide6.QtCore import QSettings
    from ajslice.gui.window import MainWindow, Prefs
    os.environ["AJSLICE_LIBRARY"] = str(tmp / "lib")
    prefs = Prefs(QSettings(str(tmp / "prefs.ini"), QSettings.Format.IniFormat))
    win = MainWindow(theme=theme, library=str(tmp / "lib"), prefs=prefs)
    win.resize(*SIZE)
    win.show()
    return win


def _close(win) -> None:
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication
    from ajslice.gui import demo as D
    try:
        after = getattr(win, "_shot_after", None)
        if callable(after):
            after()
        sh = getattr(win, "_opt_sheet", None)
        if sh is not None and getattr(sh, "job", None) is not None:
            sh.job.cancel()
            D.wait(lambda: sh.job is None or not sh.running(), 20)
        if win.job is not None and win.job.running:
            win.job.cancel()
            D.wait(lambda: not win.job.running, 20)
        if win.bg.job("generate") is not None:
            win.cancel_generate()
    finally:
        win.dialogs.ask = lambda *a, **k: "discard"
        win._shot_boxes = []
        for w in QApplication.topLevelWidgets():
            if w is not win and w.isVisible():
                w.close()
        win.close()
        win.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        D.pump(0.05)


def _shot(widget, theme: str, name: str, grab=None) -> None:
    if not SHOTS:
        return
    out = Path(SHOTS) / theme / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    (grab() if grab is not None else widget.grab()).save(str(out))


def check(roots, label: str, theme: str, user_names=frozenset()) -> list[str]:
    """Every rule on every visible text under `roots`; the failures, described."""
    items = [it for r in roots for it in walk(r)]
    assert items, f"{label}: nothing visible to check"
    return [describe(label, theme, v) for v in violations(items, user_names)]


#: the user's own files: what the demos open (the fixtures) and what the window saved (the test's folder)
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"


def user_names(tmp: Optional[Path] = None, win=None) -> frozenset:
    """(b)'s allow-list: the names of the files the user loaded or saved in this state — every file and folder under
    the test's own folder (projects, records, presets, exports the window wrote), the window's library folder, the
    demos' scratch folder and the fixtures the demos open —, the design's and the model's own names, what the user's
    text fields hold (a Name field) and the ids of the user's own presets and inks."""
    import tempfile
    from PySide6.QtWidgets import QLineEdit
    names = set()
    roots = [tmp, FIXTURES, Path(tempfile.gettempdir()) / "ajslice_demo"]
    try:
        roots.append(Path(win.library.root.text()))
    except Exception:
        pass
    for root in [p for p in roots if p is not None and Path(p).is_dir()]:
        for p in Path(root).rglob("*"):
            names.update((p.name, p.stem))                # (a folder of the user's is theirs too)
    for get in (lambda: win.ps.plan.name, lambda: win.model.name, lambda: Path(win.model.path).stem,
                lambda: win._calib_sheet.fm.name):           # (the coupon design the calibration sheet loaded)
        try:
            names.add(str(get()))
        except Exception:
            pass
    try:
        names.update(e.text().strip() for e in win.findChildren(QLineEdit) if e.text().strip())
    except Exception:
        pass
    try:
        names.update(str(i.id) for i in win.presets.all() if getattr(i, "kind", "") == "user")
    except Exception:
        pass
    try:
        names.update(str(r.get("ink_id")) for r in win.inks.rows() if r.get("ink_id"))
    except Exception:
        pass
    return frozenset(n for n in names if len(n) >= 3)


#: (2026-11-14; brief: "one window per module with a reset between tests; demo states built once per
#: module"; the plan kept, 2026-11-13): each (demo, theme) state is built once per module and
#: its findings are what every test that walks it asserts on (the eight main pages in the dark theme were built twice:
#: by test_the_main_pages_follow_the_text_rules and by test_every_demo_state_in_both_themes), and the app's slices are
#: shared within the module (ajslice/tests/test_v17_t4.py: SharedResults).  Each demo still gets a window of its own,
#: made in its test's folder (see _demo_state)
_STATES: dict = {}
_KIT: dict = {}


class LatticeMemo:
    """(2026-11-16; brief: "a slice served from the test cache"; the same sharing as
    `SharedResults` for the app's slices — brief, 2026-11-13): a lattice that
    a demo generates AND WAITS FOR (`demo._lattice(…, generate=True)`, which settles before it returns) is generated
    once per module for the same inputs; a later Generate with the same inputs, inside such a call, gets a deep copy of
    that result through the app's own Generate path (the window's background job, its on_done). A Generate a demo
    watches running, cancels or calls itself (`d_lattice_busy`), one that fails, and any other parametric kind run as
    before. Measured: 6 to 7 generations of the default 3 × 3 pillar-strut lattice per module, ≈ 25 s each (ours)."""

    def __init__(self) -> None:
        self.kept: dict = {}
        self.active = 0
        self.hits = 0
        self.runs = 0
        self._undo: list = []

    def install(self) -> None:
        import copy
        import pickle
        from ajslice.gui import demo as D
        from ajslice.gui import window as W
        real_generate, real_lattice = W.generate, D._lattice

        # 2026-12-12 (1.9): the stand-in takes the job's cancel token and hands it to the real Generate. Without it
        # the background job found no `cancel_token` to pass, so a cancelled Generate (`d_lattice_busy`, cancelled
        # by `_close`) ran on for minutes after its window had closed — into the interpreter's shutdown, where a
        # thread still inside the geometry library crashed the process (rc 139) after every test had passed.
        def generate(kind, params, prof, passes, cal, _real=real_generate, cancel_token=None):
            key = None
            if self.active and kind == "lattice":
                try:
                    key = pickle.dumps((kind, params, prof, passes, cal))
                except Exception:
                    key = None
            if key is not None and key in self.kept:
                self.hits += 1
                return copy.deepcopy(self.kept[key])
            out = _real(kind, params, prof, passes, cal, cancel_token=cancel_token)
            self.runs += 1
            if key is not None:
                try:
                    self.kept[key] = copy.deepcopy(out)
                except Exception:
                    pass                            # not copyable: not shared
            return out

        def lattice(win, family, n=3, *, generate=True, _real=real_lattice, **values):
            self.active += bool(generate)
            try:
                return _real(win, family, n, generate=generate, **values)
            finally:
                self.active -= bool(generate)
        W.generate, D._lattice = generate, lattice
        self._undo = [(W, "generate", real_generate), (D, "_lattice", real_lattice)]

    def uninstall(self) -> None:
        for mod, name, val in self._undo:
            setattr(mod, name, val)
        self._undo = []
        self.kept.clear()


@pytest.fixture(scope="module", autouse=True)
def _one_window_per_theme(tmp_path_factory):
    _KIT["tmp"] = tmp_path_factory
    memo = _KIT["lattices"] = LatticeMemo()
    memo.install()
    yield
    memo.uninstall()
    for sw in _KIT.pop("windows", {}).values():
        sw.finish()
    res = _KIT.pop("results", None)
    if res is not None:
        res.uninstall()
    _KIT.clear()
    _STATES.clear()


@pytest.fixture(autouse=True)
def _no_demo_window_open(request):
    """A test that builds its own window starts with no demo window open (its walk takes every top-level window)."""
    if getattr(request.node, "originalname", "") not in ("test_the_main_pages_follow_the_text_rules",
                                                           "test_every_demo_state_in_both_themes"):
        for sw in _KIT.get("windows", {}).values():
            sw.discard()
    yield


def _demo_window(theme: str, tmp: Path, label: str):
    from ajslice.tests.test_v17_t4 import SharedResults, SharedWindow
    if "results" not in _KIT:
        _KIT["results"] = SharedResults()
    wins = _KIT.setdefault("windows", {})
    for t, other in wins.items():
        if t != theme:
            other.discard()                         # one window open at a time
    sw = wins.get(theme)
    if sw is None:
        sw = wins[theme] = SharedWindow(f"test_v13_ui_text[{theme}]", lambda home, t=theme: _window(t, home), _close,
                                        None, _KIT["tmp"].mktemp(f"window_{theme}"), results=_KIT["results"],
                                        home_in_test=True)      # its data folder: the test's, as before
    w, _ = sw.get(tmp, label)
    os.environ["AJSLICE_LIBRARY"] = str(tmp / "lib")       # as _window set it for the test
    return sw, w


def _after_demo(win) -> None:
    """What `_close` did for the demo before the window closed: its own clean-up hook, its screenshot boxes."""
    after = win.__dict__.pop("_shot_after", None)
    if callable(after):
        after()
    win.__dict__.pop("_shot_boxes", None)


def run_demo(name: str, theme: str, tmp: Path) -> list[str]:
    if (name, theme) not in _STATES:
        _STATES[(name, theme)] = _demo_state(name, theme, tmp)
    return list(_STATES[(name, theme)])


def _demo_state(name: str, theme: str, tmp: Path) -> list[str]:
    from ajslice.gui import demo as D
    sw, win = _demo_window(theme, tmp, f"{name}[{theme}]")
    ok = False
    try:
        D.pump(0.3)
        D.DEMOS[name](win)
        D.pump(0.3)
        bad = check(top_levels(win), name, theme, user_names(tmp, win))
        _shot(win, theme, name, grab=lambda: D._grab(win))
        ok = True
        return bad
    finally:
        _after_demo(win)
        if not ok:
            sw.discard()                            # a demo that raised: its window is not reused
        else:
            sw.discard()                            # closed after its demo, as before: a window's data folder (user
            # presets, inks, records, projects) is fixed when it is made, and rule (b) allows the names in the
            # test's own folder only — so each demo gets a window made in its own folder (measured 2026-11-14)


# --------------------------------------------------------------------------- #
# the checker itself
# --------------------------------------------------------------------------- #
def test_words_are_counted_as_the_screen_shows_them():
    assert words("4 × 4 mm") == 1 and words("Ø1,200 µm") == 1 and words("40°") == 1 and words("12 mm/s") == 1
    assert words("SYNTH_mushroom.stl · 100 µm · 1 of 50 layers fail") == 6
    assert words("Split 2D | 3D") == 3 and words("Save as v02") == 3 and words("Layers 0–204") == 2
    assert words("Jointed · 3 pin hinges, 2 loose") == 6 and words("— · → ×") == 0
    assert words("3,907 × 4,000 × 50 µm · 25 layers · below the 50-layer minimum") == 6
    assert words("A = 300-LFP · B = 300-mine_v01 — 5 differ") == 6


def test_the_walk_catches_each_rule(qapp):
    """A planted page: a 4-word button, a 7-word title, a 2-line and a 120-character caption, "(ours)" in a tooltip,
    an inline [ASSUMED] — each caught, with its object path; the same text in an open Why body breaks no length
    rule."""
    from PySide6.QtWidgets import QPushButton, QVBoxLayout, QWidget
    from ajslice.gui.widgets import WhyDropdown, label
    w = QWidget()
    w.setObjectName("Planted")
    lay = QVBoxLayout(w)
    b = QPushButton("Save all to folder…")
    lay.addWidget(b)
    lay.addWidget(label("One two three four five six seven", "title"))
    lay.addWidget(label("line one\nline two", "caption", wrap=True))
    long_ = "x" * 60 + " " + "y" * 59
    lay.addWidget(label(long_, "caption", wrap=True))
    ok = label("Fine", "caption")
    ok.setToolTip("deposition time (ours)")
    lay.addWidget(ok)
    lay.addWidget(label("layer 2 µm [ASSUMED]", "caption"))
    why = WhyDropdown("Why", expanded=True)
    why.add_extra(label(long_ + "\nmore", "bullet", wrap=True))
    lay.addWidget(why)
    w.resize(800, 600)
    w.show()
    try:
        got = check([w], "planted", "dark")
        assert any("button 4 words" in g and "Planted/QPushButton" in g for g in got)
        assert any("title 7 words" in g for g in got) and any("over one line" in g for g in got)
        assert any("caption 120 chars" in g for g in got) and any("says (ours)" in g for g in got)
        assert any("inline [MARKER]" in g for g in got)
        assert not any("WhyDropdown" in g for g in got), got                     # Details: length rules off
        assert len(got) == 6, got
    finally:
        w.close()
        w.deleteLater()


def test_the_walk_catches_repeats_raw_names_people_and_dates(qapp):
    """v1.3 fix round (2026-11-07), rules (a)–(c) on a planted page: a line shown twice (written two ways, once inside
    a longer line), a snake_case and a Hungarian name, a file name, a person's name, an ISO date — each caught; the
    same words with other numbers, and the names in a tooltip, a table cell, a data list, the user's own text or the
    user's own file are not."""
    from PySide6.QtGui import QStandardItem, QStandardItemModel
    from PySide6.QtWidgets import QTableView, QVBoxLayout, QWidget
    from ajslice.gui.widgets import label
    w = QWidget()
    w.setObjectName("Planted")
    lay = QVBoxLayout(w)
    lay.addWidget(label("Coverage 60.3 % · largest gap 45 µm", "caption"))
    lay.addWidget(label("Layer 3: coverage 60.3% · largest gap 45 µm · fine", "caption"))
    lay.addWidget(label("H at 1C = 1,412 µm; ratio 0.28", "caption"))       # the same words, other numbers: no repeat
    lay.addWidget(label("H at 2C = 998 µm; ratio 0.39", "caption"))
    data = label("PySide6_Essentials 2026-10-28", "caption")               # a list of data (uiText=data): exempt
    data.setProperty("uiText", "data")
    lay.addWidget(data)
    lay.addWidget(label("Uses critical_angle_deg here", "caption"))
    lay.addWidget(label("machine rapid gDblRapidSpeed", "caption"))
    lay.addWidget(label("Reads nozzles.json first", "caption"))
    lay.addWidget(label("Measured by Mike", "caption"))
    lay.addWidget(label("Coupon of 2026-10-28", "caption"))
    ok = label("Loaded part_one.stl", "caption")
    ok.setToolTip("critical_angle_deg — Mike 2026-10-28 — nozzles.json")
    lay.addWidget(ok)
    mine = label("my_notes from 2026-11-01 by Mike", "caption")
    mine.setProperty("uiText", "user")
    lay.addWidget(mine)
    tv = QTableView()
    m = QStandardItemModel(1, 1)
    m.setItem(0, 0, QStandardItem("swath_id 2026-10-28"))
    tv.setModel(m)
    lay.addWidget(tv)
    w.resize(800, 600)
    w.show()
    try:
        got = check([w], "planted", "dark", frozenset({"part_one.stl"}))
        assert any("shown twice" in g and "Coverage 60.3 %" in g for g in got), got
        assert any("identifier 'critical_angle_deg'" in g for g in got)
        assert any("identifier 'gDblRapidSpeed'" in g for g in got)
        assert any("file name 'nozzles.json'" in g for g in got)
        assert any("person 'Mike'" in g for g in got) and any("ISO date '2026-10-28'" in g for g in got)
        assert len(got) == 6, got
    finally:
        w.close()
        w.deleteLater()


# --------------------------------------------------------------------------- #
# the display helpers this pass added (function by function, synthetic inputs)
# --------------------------------------------------------------------------- #
def test_split_line_keeps_one_line_and_hands_on_the_rest():
    from ajslice.gui.widgets import split_line
    assert split_line("Short and sweet.") == ("Short and sweet.", "")
    head, rest = split_line("Layers 32–33: a strut printed as one drop covers only 65–70 % of its section — slow the "
                            "print speed well down at these layers.")
    assert head == "Layers 32–33: a strut printed as one drop covers only 65–70 % of its section." and \
        rest == "Slow the print speed well down at these layers."
    head, rest = split_line("At 500 µm tall the scalloped edge (24 scallops, 66 µm apart) is finer than one printed "
                            "line, so it prints as a smooth outline. Optimizing keeps 8 larger scallops.")
    assert len(head) <= 100 and head.endswith("printed line.") and rest.startswith("So it prints")
    head, _ = split_line("bar 143.0 px = 250 µm → 1.748 µm/px · used: 1.748 µm/px (bar: scale bar 250 µm = 143.0 px "
                         "(902,515)–(1044,515))")
    assert head == "bar 143.0 px = 250 µm → 1.748 µm/px." and head.count("(") == head.count(")")
    for n in (101, 180, 400):                         # any text: one line, ≤ 100 characters
        h, _r = split_line(" ".join(["word"] * (n // 5)))
        assert len(h) <= 100 and "\n" not in h


def test_strip_marks_and_set_line_show_the_marker_as_a_badge(qapp):
    from ajslice.gui.widgets import TagLabel, label, set_line, strip_marks
    assert strip_marks("layer 2 µm [ASSUMED] · step [VERIFY in AutoCAD]") == ("layer 2 µm · step", ["ASSUMED", "VERIFY"])
    lb, tag = label("", "caption"), TagLabel("", "assumed")
    set_line(lb, "used: 1.491 µm/px (rough: D8 = its expected ~510 µm [ASSUMED])", tag)
    assert "[ASSUMED]" not in lb.text() and "[ASSUMED]" in lb.toolTip() and not tag.isHidden() and \
        tag.text() == "ASSUMED"
    set_line(lb, "No scale yet.", tag)
    assert lb.text() == "No scale yet." and lb.toolTip() == "" and tag.isHidden()


def test_ui_marks_says_est_and_drops_decision_leftovers():
    from ajslice.gui.adapters import ui_marks
    assert ui_marks("reach limit (allowed step, ours)") == "reach limit (allowed step, est.)"
    assert ui_marks("Keeps 95 % at ×1.2 this size (est., ours)") == "Keeps 95 % at ×1.2 this size (est.)"
    # v1.3 fix round (2026-11-07): "µm" at display. Was: == "~1.7 um/layer (est., 2026-10-14)"
    assert ui_marks("~1.7 um/layer (ours, 2026-10-14)") == "~1.7 µm/layer (est., 2026-10-14)"
    assert ui_marks("300-500 um wide; ~30 um with the 300 um nozzle; sum, umbra") == \
        "300-500 µm wide; ~30 µm with the 300 µm nozzle; sum, umbra"
    assert ui_marks("Est. print time (ours): 3 min") == "Est. print time: 3 min"
    assert ui_marks("over the last 5 layers (Mike 2026-10-25)") == "over the last 5 layers"
    assert ui_marks("raised to 50 layers [ASSUMED floor, Mike 2026-10-24]") == "raised to 50 layers [ASSUMED floor]"
    assert ui_marks("exceeds the 1% limit (D-076); flattest") == "exceeds the 1% limit; flattest"
    assert ui_marks("ignored [ASSUMED] (ours). v0.7: + travel 3 mm") == "ignored [ASSUMED] (est.). + travel 3 mm"
    assert ui_marks("182 : 1 wide to tall") == "182 : 1 wide to tall"                    # nothing removed: untouched


def test_the_presets_source_column_is_a_short_kind():
    """v1.3 fix round (2026-11-07): the Source cell says where a value comes from in a word or two (an ASSUMED /
    VERIFY badge word), the note is the cell's tooltip — "µm", "(est.)"; the preset file's note is left as it is."""
    from ajslice.gui.presets_page import source_cells
    c = source_cells("kind", "assumed", "[ASSUMED] user estimate; pillar-style prints at ~30 um (ours)")
    assert c["kind"] == "ASSUMED" and c["_badge_kind"] == "warn"
    assert "~30 µm" in c["_tip_kind"] and "(est.)" in c["_tip_kind"] and "(ours)" not in c["_tip_kind"]
    assert source_cells("kind", "yours", "")["kind"] == "your value"
    assert source_cells("kind", "measured", "measured: NMC coupon")["kind"] == "measured"
    assert source_cells("kind", "preset", "validated: a colleague's array")["kind"] == "preset"
    assert source_cells("kind", "", "") == {"kind": "", "_tip_kind": ""}


def test_a_layer_says_its_verdict_line_once():
    """v1.3 fix round (2026-11-07): a layer inside a verdict line's ranges with the same sentence says "Part of layers
    … above." ("See layer 0 above." for a one-layer line; the sentence is its tooltip); another sentence, or a layer
    outside the ranges, keeps its own."""
    from ajslice.gui.adapters import LayerView, PlainLine, said_once
    lines = [PlainLine("fail", "Layers 5–6 and 40–41: a column leans further than the ink can stack.", k0=5)]
    lv = said_once(LayerView(k=41, n=50, header="", sentence="A column leans further than the ink can stack."), lines)
    assert lv.sentence == "Part of layers 5–6 and 40–41 above." and lv.sentence_tip.startswith("A column leans")
    out = said_once(LayerView(k=20, n=50, header="", sentence="A column leans further than the ink can stack."), lines)
    assert out.sentence.startswith("A column") and not out.sentence_tip
    other = said_once(LayerView(k=5, n=50, header="", sentence="The surface faces down too steeply here."), lines)
    assert other.sentence == "The surface faces down too steeply here."
    one = [PlainLine("warn", "Layer 0: the surface faces down too steeply here.", k0=0)]
    lv0 = said_once(LayerView(k=0, n=50, header="", sentence="The surface faces down too steeply here."), one)
    assert lv0.sentence == "See layer 0 above."


def test_preset_short_is_the_id_and_the_machine():
    from ajslice.gui.adapters import preset_short
    for n in ("300", "300-LFP", "300-NMC", "150"):
        t = preset_short(n)
        assert words(t) <= MAX_LABEL_WORDS and "[" not in t and "(" not in t and str(n) in t, t
    assert preset_short("300-LFP") == "300-LFP · Optomec AJ300, 300 µm nozzle"


def test_the_size_steps_fit_is_one_line():
    from ajslice.gui.stl_panel import fit_caption, fit_tip
    from ajslice.sizing import FitBox, fit_box
    fit = fit_box((20.0, 20.0, 1.0), FitBox(max_height_um=150.0, max_width_um=4000.0, max_depth_um=4000.0), 2.0,
                  separate_height=True)
    cap = fit_caption(fit)
    assert "\n" not in cap and len(cap) <= 100 and cap.startswith("4,000 × 4,000 × ") and " layers" in cap
    tip = fit_tip(fit)
    assert tip.startswith("Fit: ×") and "fit: fit" not in tip.lower() and "Mike" not in tip and "2026-" not in tip
    # v1.3 (dated edit): no 50-layer minimum — only a fit thinner than one layer says so.
    # Was: (20, 20, 0.01) → "below the 50-layer minimum".
    flat = fit_box((20.0, 20.0, 0.002), FitBox(max_width_um=4000.0), 2.0)
    assert fit_caption(flat).endswith("thinner than one layer")
    assert fit_caption(fit).endswith(" layers") and "minimum" not in fit_caption(fit)


def test_the_candidates_line_is_one_line_and_its_tooltip_the_whole_story():
    from ajslice.gui.optimizer import sheet_summary, sheet_summary_tip
    prm = {"intent": "preserve", "target_height_mm": 0.15, "max_width_mm": 8.0,
           "box_mm": (4.0, 4.0, 0.15), "separate_z": True}
    for missing in ([], [("jointed", "why")], [("solid", "why")], [("jointed", "a"), ("solid", "b")]):
        line = sheet_summary(1, (object(), None), missing, prm)
        assert len(line) <= 100 and "best first" in line, line
    assert "the jointed version is missing" in sheet_summary(1, (None, object()), [("jointed", "x")], prm)
    tip = sheet_summary_tip(1, (None, object()), [("jointed", "x")], prm)
    assert "the solid body only — the jointed version is missing" in tip and "Box 4 × 4 mm" in tip


def test_a_question_box_shows_its_question_in_one_line(qapp):
    from PySide6.QtWidgets import QMessageBox
    from ajslice.gui.project import recovery_prompt
    from ajslice.gui.widgets import set_box_text
    _t, text, _c = recovery_prompt({"saved": "2026-11-07T14:32:00", "project_path": "/x/lfp_cylinder.ajslice"})
    b = QMessageBox()
    set_box_text(b, text)
    assert b.text().startswith("Recover the unsaved project from") and "\n" not in b.text()
    assert len(b.informativeText()) <= 100 and "lfp_cylinder.ajslice" in b.detailedText()
    b2 = QMessageBox()
    set_box_text(b2, "x.ajslice has unsaved changes. It holds “Jointed · 1 pin hinge”, an optimized design that is not "
                     "exported — Save project keeps it in the project. Closing Tartnik discards them.")
    assert b2.text() == "x.ajslice has unsaved changes." and len(b2.informativeText()) <= 100
    assert b2.detailedText().endswith("Closing Tartnik discards them.")


# --------------------------------------------------------------------------- #
# the demo states
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("demo", FAST)
def test_the_main_pages_follow_the_text_rules(qapp, tmp_path, demo):
    bad = run_demo(demo, "dark", tmp_path)
    assert not bad, "\n".join(bad)


def _all_demos():
    from ajslice.gui.demo import DEMOS
    return [pytest.param(t, d, marks=pytest.mark.slow, id=f"{t}-{d}") for t in THEMES for d in DEMOS if d not in SKIP]


@pytest.mark.parametrize("theme,demo", _all_demos())
def test_every_demo_state_in_both_themes(qapp, tmp_path, theme, demo):
    bad = run_demo(demo, theme, tmp_path)
    assert not bad, "\n".join(bad)


def test_the_skip_list_names_real_demos():
    from ajslice.gui.demo import DEMOS
    assert set(SKIP) <= set(DEMOS) and set(FAST) <= set(DEMOS) and not set(FAST) & set(SKIP)


# --------------------------------------------------------------------------- #
# pages no fast demo reaches: built directly
# --------------------------------------------------------------------------- #
SYN = Path(__file__).resolve().parents[2] / "fixtures" / "optimizer" / "synthetic"


@pytest.fixture(scope="module")
def fake_designs():
    """SYNTHETIC designs as an optimizer run returns them (no optimizer run): the pin-hinge pair jointed (links,
    link map), the same pair as one solid body, and a 0.9 mm block with lattice infill (its line, the cut-away)."""
    import shapely
    import trimesh
    from ajslice.model import ProcessProfile
    from ajslice.optimize import infill as I
    from ajslice.optimize.contracts import Candidate, Metrics, OpReport, SectionStack
    from ajslice.optimize.joints import articulate_chevron
    from ajslice.optimize.stack import stack_from_mesh
    lfp = ProcessProfile.from_nozzle("300-LFP")
    st = stack_from_mesh(trimesh.load(str(SYN / "SYNTH_pin_hinge.stl")), lfp, target_height_mm=0.2, name="hinge")
    new, rep = articulate_chevron(st, lfp)

    def m(bodies, vr):
        return Metrics(volume_iou=0.93, silhouette_iou={"top": 0.97, "front": 0.95, "side": 0.96}, mean_dist_um=4.0,
                       max_dist_um=21.0, volume_ratio=vr, added_mm3=0.002, removed_mm3=0.0,
                       elements={"bodies": bodies}, fail_layers=0, warn_layers=2, features=120, print_time_s=640.0)
    jointed = Candidate(name="Jointed", intent="preserve", ops=[rep], stack=new, metrics=m((2, 2), 1.02))
    solid_rep = OpReport(op="lowpoly_rigid", params={"solid_label": "Solid body (low-poly)"},
                         summary="The two parts joined into one body", elements_before={"bodies": 2},
                         elements_after={"bodies": 1})
    solid = Candidate(name="Solid body (low-poly)", intent="preserve", ops=[solid_rep], stack=st,
                      metrics=m((2, 1), 1.1))
    block = shapely.box(-0.45, -0.45, 0.45, 0.45)
    n = int(round(0.45 / lfp.layer_height_mm))
    bst = SectionStack(sections=[block] * n, z_mm=[(k + 0.5) * lfp.layer_height_mm for k in range(n)],
                       layer_height_mm=lfp.layer_height_mm, name="block")
    fst, frep = I.fill_with_lattice(bst, lfp, cell="node", density=0.15)
    infill = Candidate(name="Lattice infill (node 15 %)", intent="solid", ops=[frep], stack=fst, metrics=m((1, 1), 0.4))
    import numpy as np
    for c, n_bodies in ((jointed, 2), (solid, 1), (infill, 1)):      # stand-in meshes: the panes' text, not the 3D
        x0, y0, x1, y1 = c.stack.sections[0].bounds if not c.stack.sections[0].is_empty else (-0.5, -0.5, 0.5, 0.5)
        h = c.stack.n_layers * c.stack.layer_height_mm
        parts = [trimesh.creation.box(extents=((x1 - x0) / n_bodies * 0.8, y1 - y0, h)) for _ in range(n_bodies)]
        for i, part in enumerate(parts):
            part.apply_translation((x0 + (i + 0.5) * (x1 - x0) / n_bodies, (y0 + y1) / 2.0, h / 2.0))
        c.mesh = trimesh.util.concatenate(parts)
        c.heat = np.zeros(len(c.mesh.vertices))
    return lfp, [jointed, solid, infill]


def _sheet(lfp, theme: str):
    """An OptimizerSheet on a 1600 × 1000 host (no window): a SYNTHETIC flat part's slice as its source."""
    import types
    import trimesh
    from PySide6.QtWidgets import QWidget
    from ajslice.gui.optimizer import OptimizerSheet
    from ajslice.gui.stl_panel import memory_model
    from ajslice.pipeline import slice_mesh_obj
    from ajslice.ui import _helpers as H
    host = QWidget()
    host.resize(*SIZE)
    host.show()
    sh = OptimizerSheet(host, active_profile=lambda: ("300-LFP", lfp), theme=theme,
                        slice_options=lambda: {"edge": "auto", "order": "nearest", "thin": "widen", "growth": "auto"})
    flat = trimesh.creation.box(extents=(2.0, 2.0, 0.2))
    res = slice_mesh_obj(flat.copy(), lfp, target_height_mm=0.1)
    stat = H.layer_status_for(res)
    ps = types.SimpleNamespace(plan=res.plan, statuses=stat["statuses"], key=("syn", "flat"), result=res, mesh=None)
    sh.set_source(ps, model=memory_model(flat.copy(), "flat"), nozzle="300-LFP",
                  size={"mode": "box", "sha": "x", "box_um": [4000.0, 4000.0, 150.0], "separate": True})
    sh.open_sheet()
    return host, sh


def _end_sheet(host, sh) -> None:
    from ajslice.gui import demo as D
    if sh.job is not None and sh.running():
        sh.job.cancel()
        D.wait(lambda: not sh.running(), 10)
    sh.deleteLater()
    host.close()
    host.deleteLater()
    D.pump(0.05)


@pytest.mark.parametrize("theme", THEME_PARAMS)
def test_optimize_sheet_with_a_fake_result(qapp, fake_designs, monkeypatch, theme):
    """The compare page as a run fills it — the jointed pane (one line per link, its Why, the link map), the solid
    body, the infill design (its line, the cut-away), the scores, the electrode cards, the candidates line."""
    from ajslice.gui import demo as D
    from ajslice.gui import style as S
    from ajslice.optimize import candidates as C
    lfp, cands = fake_designs
    S.apply(qapp, theme)
    monkeypatch.setattr(C, "optimize", lambda source, profile, **kw: C.Candidates(list(cands)))
    host, sh = _sheet(lfp, theme)
    try:
        sh.start()
        assert D.wait(lambda: sh.job is None, 60)
        D.pump(0.3)
        assert sh.pages.currentIndex() == 1 and len(sh.panes) >= 3
        jp = next(p for p in sh.panes if getattr(p, "link_rows", None))
        assert jp.link_map is not None and all(not why.expanded() for _w, why in jp.link_rows)
        for _w, why in jp.link_rows:                     # the reasoning, opened: Details, no length rule
            why.set_expanded(True)
        D.pump(0.1)
        bad = check([host], "optimize sheet (fake result)", theme)
        _shot(host, theme, "x_optimize_fake_result")
        assert not bad, "\n".join(bad)
    finally:
        _end_sheet(host, sh)


@pytest.mark.parametrize("theme", THEME_PARAMS)
def test_find_a_size_in_the_sheet(qapp, fake_designs, monkeypatch, theme):
    """Find a size's caption, table and result line, then the never-printable case: the closest attempt read-only
    under its large warning; and the no-candidate banner (one line per reason, the rest behind Why)."""
    from ajslice.gui import demo as D
    from ajslice.gui import style as S
    from ajslice.gui.optimizer import NoCandidate
    from .test_v13_size import install_fake
    lfp, _cands = fake_designs
    S.apply(qapp, theme)
    # v1.5 (S1, 2026-11-09): the box's 150 µm itself is tried first, so it must fail for the table to fill (it prints
    # up to 120 µm: 150, 116, then two halving steps). Was: lambda h: h >= 120.0 (2–150 µm on a ladder)
    install_fake(monkeypatch, lambda h: h <= 120.0)
    host, sh = _sheet(lfp, theme)
    try:
        sh.start_find_size()
        assert D.wait(lambda: sh._find is not None and not sh._find["active"], 60)
        D.pump(0.2)
        assert sh.find_table.rowCount() >= 3 and sh.find_use.isVisibleTo(sh)
        # 2026-11-07: every row in view, the pick included — the table has no inner scroll
        assert sh.find_table.verticalScrollBar().maximum() == 0, sh.find_table.rowCount()
        bad = check([host], "find a size (printable)", theme)
        _shot(host, theme, "x_find_a_size")
        _shot(sh.find_panel, theme, "x_find_a_size_table")
        install_fake(monkeypatch, lambda h: False)
        sh.start_find_size()
        assert D.wait(lambda: sh._find is not None and not sh._find["active"], 60)
        D.pump(0.3)
        assert sh.closest_pane is not None and sh.cmp_warn.isVisibleTo(sh)
        bad += check([host], "find a size (closest attempt)", theme)
        _shot(host, theme, "x_find_a_size_closest")
        sh.pages.setCurrentIndex(0)
        detail = ("At this size the scalloped edge (90 scallops, 17 µm apart) is finer than one printed line, so it "
                  "prints as a smooth outline. Keeping 8 scallops needs the part ≈ 0.65 mm tall; all 90 need ≈ 7.3 mm.")
        from ajslice.optimize.contracts import Reason
        env = [Reason(code="DETAIL", k0=0, k1=10, severity="warn", detail={"plain": detail, "height_for_min_mm": 0.65})]
        sh.show_no_candidate(NoCandidate(env, sh.params(), run=None))
        D.pump(0.2)
        assert sh.empty.isVisibleTo(sh) and sh.empty_why.isVisibleTo(sh)
        bad += check([host], "no candidate", theme)
        _shot(host, theme, "x_no_candidate")
        assert not bad, "\n".join(bad)
    finally:
        _end_sheet(host, sh)


@pytest.mark.parametrize("theme", THEME_PARAMS)
def test_the_echem_tab(qapp, tmp_path, theme):
    """Settings › Ink › Show Echem tab on a generated pillar-strut lattice: the diffusion map, the unit cell, the
    math and the battery check, as the tab shows them."""
    from ajslice.gui import demo as D
    win = _window(theme, tmp_path)
    try:
        D._lattice(win, "pillar_strut")                  # (its default cell: node)
        win.settings.echem_row.box.setChecked(True)
        win._ws("set_mode", "echem")
        page = win.ws.echem_page()
        page.wait_idle(60)
        D.pump(0.4)
        assert win.ws.mode() == "echem" and page.isVisible()
        bad = check(top_levels(win), "echem tab", theme)
        _shot(win, theme, "x_echem_tab")
        assert not bad, "\n".join(bad)
    finally:
        _close(win)


def test_the_help_window_chrome(qapp, tmp_path):
    """The help viewer (its own window): its chrome follows the rules; the guide's own text says no "(ours)"."""
    from ajslice.gui import demo as D
    win = _window("dark", tmp_path)
    try:
        D.DEMOS["help"](win)
        D.pump(0.3)
        bad = check(top_levels(win), "help", "dark")
        assert not bad, "\n".join(bad)
    finally:
        _close(win)
