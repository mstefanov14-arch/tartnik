"""
ajslice.gui.help — the user guide in the app (v1.1 D6): `docs/USER_GUIDE.md` in an offline help window
(Qt's own Markdown reader in a QTextBrowser — no new dependency, no network).

* **F1** opens the guide at the section for what is on screen (the open sheet, the panel with the focus, the source);
  each panel and sheet header has an ⓘ that opens its section (`HelpLinks`).
* Section anchors are GitHub's heading slugs ("## 7. Presets and inks" → `7-presets-and-inks`), so the same links
  work on GitHub and in the app (`slug`, `sections`).
* `python -m ajslice.gui.help --pdf USER_GUIDE.pdf` writes the guide as a PDF with the same Qt writer as the print
  report (the installer's docs step can call it).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import QEvent, QObject, QTimer, QUrl, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut, QTextCursor, QTextDocument, QTextImageFormat
from PySide6.QtWidgets import (QHBoxLayout, QLayout, QListWidget, QListWidgetItem, QSplitter, QTextBrowser,
                               QWidget)

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
GUIDE = DOCS / "USER_GUIDE.md"

#: the anchors panels and sheets link to (every one must be a heading of the guide — tested)
SECTIONS = {
    "quick-start": "1-quick-start",
    "export": "export-to-autocad-and-vmtools",
    "report": "the-print-report-pdf",
    "library": "save-to-the-library",
    "profile": "2-sizes-and-the-active-profile",
    "optimize": "3-optimize-for-aj",
    "watch": "4-watch-it-print-and-save-as-video",
    "parametric": "5-parametric-shapes",
    "lattice": "lattices",
    "coupons": "calibration-coupon-and-joint-coupon",
    "calibration": "6-calibration-from-images",
    "presets": "7-presets-and-inks",
    "projects": "8-projects-and-undo",
    "batch": "9-batch",
    "records": "10-print-records",
    "log": "log-this-print",
    "prints": "the-prints-tab",
    "troubleshooting": "11-troubleshooting",
    "shortcuts": "keyboard-shortcuts",
    "multi": "12-multi-material",
}
#: the sheet classes → their section (by class name, so a sheet module is never imported for it)
SHEET_SECTIONS = {"ExportSheet": "export", "OptimizerSheet": "optimize", "CalibImagesSheet": "calibration",
                  "BatchSheet": "batch", "PresetsSheet": "presets", "RecordsSheet": "records",
                  "ShortcutsSheet": "shortcuts", "AboutSheet": "troubleshooting", "WhatsNewSheet": "quick-start",
                  "SaveSheet": "library", "ImageSheet": "coupons", "DiagnosticsSheet": "troubleshooting",
                  "ProjectNotesSheet": "projects", "CommandPaletteSheet": "shortcuts",
                  "MultiMaterialSheet": "multi", "ComparePrintSheet": "calibration", "SettingsSheet": "profile"}


def slug(title: str) -> str:
    """GitHub's heading anchor: lower case, punctuation dropped (letters, digits, spaces, '-' and '_' stay), spaces
    → '-'."""
    t = title.strip().lower()
    t = re.sub(r"[^\w\- ]", "", t, flags=re.UNICODE)
    return t.replace(" ", "-")


def sections(md: Optional[str] = None) -> list[tuple[int, str, str]]:
    """[(level, title, slug)] of the guide's headings (outside code fences), in order."""
    text = md if md is not None else GUIDE.read_text(encoding="utf-8")
    out, fence = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fence = not fence
            continue
        m = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if m and not fence:
            out.append((len(m.group(1)), m.group(2).strip(), slug(m.group(2))))
    return out


def anchor(key: str) -> str:
    """The guide anchor of a panel / sheet key (SECTIONS), or the key itself when it is an anchor already."""
    return SECTIONS.get(key, key)


# --------------------------------------------------------------------------- #
# the help window
# --------------------------------------------------------------------------- #
class HelpViewer(QWidget):
    """The guide: contents on the left, the page on the right (Qt's Markdown reader), offline."""

    sectionShown = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None, *, path: Path = GUIDE) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setObjectName("HelpViewer")
        self.setWindowTitle("Tartnik — user guide")
        self.path = Path(path)
        self.resize(1180, 820)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.split = QSplitter(Qt.Orientation.Horizontal, self)
        self.toc = QListWidget(self.split)
        self.toc.setObjectName("HelpContents")
        self.toc.setMinimumWidth(240)
        self.toc.setMaximumWidth(340)
        self.toc.itemClicked.connect(lambda it: self.open_at(it.data(Qt.ItemDataRole.UserRole)))
        self.text = QTextBrowser(self.split)
        self.text.setObjectName("HelpText")
        self.text.setOpenLinks(False)
        self.text.setOpenExternalLinks(False)
        self.text.anchorClicked.connect(self._link)
        self.split.addWidget(self.toc)
        self.split.addWidget(self.text)
        self.split.setStretchFactor(1, 1)
        self.split.setSizes([280, 900])
        lay.addWidget(self.split)
        QShortcut(QKeySequence("Esc"), self, activated=self.close)
        self._current = ""
        self._md = ""
        self.load()

    def load(self) -> None:
        try:
            self._md = self.path.read_text(encoding="utf-8")
        except OSError as e:
            self._md = f"# The user guide is missing\n\n{self.path} could not be read ({e})."
        doc = self.text.document()
        doc.setBaseUrl(QUrl.fromLocalFile(str(self.path.parent) + "/"))
        self.text.setSearchPaths([str(self.path.parent)])
        doc.setDefaultStyleSheet("img { margin: 6px 0; }")
        doc.setDocumentMargin(24)
        self.text.setMarkdown(self._md)
        self.toc.clear()
        self._heads = sections(self._md)
        for level, title, sl in self._heads:
            if level == 1:
                continue
            it = QListWidgetItem(("      " if level >= 3 else "") + title)
            it.setData(Qt.ItemDataRole.UserRole, sl)
            self.toc.addItem(it)
        QTimer.singleShot(0, self._fit_images)

    def anchors(self) -> list[str]:
        return [s for _l, _t, s in self._heads]

    def _block_for(self, sl: str):
        want = next(((lv, t) for lv, t, s in self._heads if s == sl), None)
        if want is None:
            return None
        doc = self.text.document()
        b = doc.begin()
        while b.isValid():
            if b.blockFormat().headingLevel() == want[0] and b.text().strip() == want[1]:
                return b
            b = b.next()
        return None

    def open_at(self, key: str) -> bool:
        """Scroll to the section `key` (a SECTIONS key or an anchor); False when the guide has no such heading."""
        sl = anchor(key)
        b = self._block_for(sl)
        if b is None:
            return False
        self._current = sl
        cur = QTextCursor(b)
        self.text.setTextCursor(cur)
        rect = self.text.document().documentLayout().blockBoundingRect(b)
        self.text.verticalScrollBar().setValue(int(rect.top()))
        for i in range(self.toc.count()):
            if self.toc.item(i).data(Qt.ItemDataRole.UserRole) == sl:
                self.toc.blockSignals(True)
                self.toc.setCurrentRow(i)
                self.toc.blockSignals(False)
                break
        self.sectionShown.emit(sl)
        return True

    def current_section(self) -> str:
        return self._current

    def _link(self, url: QUrl) -> None:
        if url.scheme() in ("", "file") and url.fragment() and not url.path().endswith((".png", ".jpg")):
            if not url.path() or url.path().endswith("USER_GUIDE.md"):
                self.open_at(url.fragment())
                return
        if url.scheme() in ("http", "https"):
            from PySide6.QtGui import QDesktopServices
            QDesktopServices.openUrl(url)

    def _fit_images(self) -> None:
        """Every picture at most the page's width (Markdown has no width attribute)."""
        doc = self.text.document()
        maxw = max(320, self.text.viewport().width() - 40)
        b = doc.begin()
        while b.isValid():
            it = b.begin()
            while not it.atEnd():
                frag = it.fragment()
                if frag.isValid() and frag.charFormat().isImageFormat():
                    fmt = frag.charFormat().toImageFormat()
                    img = doc.resource(QTextDocument.ResourceType.ImageResource, QUrl(fmt.name()))
                    w0 = getattr(img, "width", lambda: 0)() if img is not None else 0
                    w = min(maxw, w0 or maxw)
                    h0 = getattr(img, "height", lambda: 0)() if img is not None else 0
                    if w0 and abs(fmt.width() - w) > 1:
                        nf = QTextImageFormat(fmt)
                        nf.setWidth(w)
                        if h0:
                            nf.setHeight(h0 * w / w0)
                        c = QTextCursor(doc)
                        c.setPosition(frag.position())
                        c.setPosition(frag.position() + frag.length(), QTextCursor.MoveMode.KeepAnchor)
                        c.setCharFormat(nf)
                it += 1
            b = b.next()

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        QTimer.singleShot(0, self._fit_images)


# --------------------------------------------------------------------------- #
# ⓘ on panels and sheets
# --------------------------------------------------------------------------- #
def find_layout(root: Optional[QLayout], w: QWidget) -> Optional[QLayout]:
    """The layout (in `root`'s tree) that holds `w` directly."""
    if root is None:
        return None
    for i in range(root.count()):
        it = root.itemAt(i)
        if it.widget() is w:
            return root
        sub = it.layout()
        if sub is not None:
            got = find_layout(sub, w)
            if got is not None:
                return got
    return None


def info_button(section: str, open_help: Callable[[str], Any], parent: Optional[QWidget] = None):
    from .widgets import IconButton
    b = IconButton("circle-help", "Help: the user guide at this section (F1)", size=15, parent=parent)
    b.setObjectName("HelpLink")
    b.setProperty("help_section", section)
    b.clicked.connect(lambda: open_help(section))
    return b


class HelpLinks(QObject):
    """Puts an ⓘ in the header of every sheet shown over `host` (by the sheet's class, SHEET_SECTIONS) — sheets made
    later included (a Show event filter on the host's children)."""

    def __init__(self, host: QWidget, open_help: Callable[[str], Any],
                 on_show: Optional[Callable[[QWidget], Any]] = None) -> None:
        super().__init__(host)
        self.host = host
        self.open_help = open_help
        self.on_show = on_show                              # every shown child of the host (the window's hooks)
        host.installEventFilter(self)
        for ch in host.children():
            if isinstance(ch, QWidget):
                ch.installEventFilter(self)

    def eventFilter(self, obj, ev) -> bool:                 # noqa: N802 — Qt's name
        t = ev.type()
        if obj is self.host and t == QEvent.Type.ChildAdded:
            ch = ev.child()
            if isinstance(ch, QWidget):
                ch.installEventFilter(self)
        elif t == QEvent.Type.Show and isinstance(obj, QWidget) and obj is not self.host and obj.parent() is self.host:
            self.attach(obj)
            if self.on_show is not None:
                try:
                    self.on_show(obj)
                except Exception:                           # a hook never breaks showing a sheet
                    import logging
                    logging.getLogger("ajslice.gui").exception("sheet hook")
        return False

    def attach(self, sheet: QWidget) -> Optional[QWidget]:
        sec = SHEET_SECTIONS.get(type(sheet).__name__)
        if sec is None or getattr(sheet, "_help_btn", None) is not None:
            return getattr(sheet, "_help_btn", None)
        close = getattr(sheet, "close_btn", None)
        if close is None or close.parentWidget() is None:
            return None
        lay = find_layout(close.parentWidget().layout(), close)
        if lay is None:
            return None
        b = info_button(sec, self.open_help, close.parentWidget())
        lay.insertWidget(lay.indexOf(close), b, 0, Qt.AlignmentFlag.AlignTop)
        sheet._help_btn = b
        return b


def section_for_sheet(sheet: Any) -> Optional[str]:
    return SHEET_SECTIONS.get(type(sheet).__name__)


# --------------------------------------------------------------------------- #
# the guide as a PDF (the installer's docs step)
# --------------------------------------------------------------------------- #
def guide_pdf(out: Path, path: Path = GUIDE) -> int:
    """`docs/USER_GUIDE.md` → a PDF (Qt's Markdown reader + QPdfWriter, the print report's writer); the pages.

    Each picture is read from disk and added to the document as a resource (as the print report does): the copy
    `QTextDocument.print_` lays out does not load files from the base URL, so without it every picture printed as a
    16 px placeholder (v1.1 follow-up).  A picture the guide names but that is missing is an error."""
    from PySide6.QtGui import QImage
    from .report import print_pdf
    base = Path(path).parent
    doc = QTextDocument()
    doc.setBaseUrl(QUrl.fromLocalFile(str(base) + "/"))
    doc.setMarkdown(Path(path).read_text(encoding="utf-8"))
    # pictures: at most the page's text width (A4 at 110 dpi less the margins ≈ 800 px)
    maxw = 760
    frags = []
    b = doc.begin()
    while b.isValid():
        it = b.begin()
        while not it.atEnd():
            frag = it.fragment()
            if frag.isValid() and frag.charFormat().isImageFormat():
                frags.append((frag.position(), frag.length(), frag.charFormat().toImageFormat()))
            it += 1
        b = b.next()
    missing = []
    for pos, length, fmt in frags:
        name = fmt.name()
        img = QImage(str(base / QUrl(name).path())) if not QUrl(name).isLocalFile() else QImage(QUrl(name).toLocalFile())
        if img.isNull():
            missing.append(name)
            continue
        doc.addResource(QTextDocument.ResourceType.ImageResource, QUrl(name), img)
        w = min(maxw, img.width())
        nf = QTextImageFormat(fmt)
        nf.setWidth(w)
        nf.setHeight(img.height() * w / img.width())
        c = QTextCursor(doc)
        c.setPosition(pos)
        c.setPosition(pos + length, QTextCursor.MoveMode.KeepAnchor)
        c.setCharFormat(nf)
    if missing:
        raise FileNotFoundError(f"the guide names picture(s) that are not in {base}: {', '.join(missing)}")
    return print_pdf(doc, Path(out), title="Tartnik — user guide")


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m ajslice.gui.help", description="the ajslice user guide")
    ap.add_argument("--pdf", metavar="OUT", help="write docs/USER_GUIDE.md as a PDF (Qt's writer)")
    a = ap.parse_args(argv)
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv[:1])
    if a.pdf:
        n = guide_pdf(Path(a.pdf))
        print(f"wrote {a.pdf} ({n} pages)")
        return 0
    v = HelpViewer()
    v.show()
    return int(app.exec())


if __name__ == "__main__":                                   # pragma: no cover
    sys.exit(main())


__all__ = ["SECTIONS", "SHEET_SECTIONS", "slug", "sections", "anchor", "HelpViewer", "HelpLinks", "info_button",
           "find_layout", "guide_pdf", "section_for_sheet", "GUIDE"]
