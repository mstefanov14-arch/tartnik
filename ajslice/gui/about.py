"""
ajslice.gui.about — v1.1 D2 (module): the About sheet (version, build, git ref, preset table, library versions,
third-party licences read from the installed metadata), *What's new* (the current version's section of
docs/CHANGELOG.md; opens once after an update and from the menu) and the opt-in update check (Settings › App: off by
default, disabled until a release-feed URL is set; it only says that a newer version exists, with the links — it never
downloads or installs anything).  The data side is `ajslice.appinfo` (Qt-free).

v1.1 fix round 2 (F4) — process rule: "no update check for now".  `UPDATE_CHECK_ENABLED` is False: the window
builds no Settings › App group and no check ever starts (`UpdateChecker.start` refuses).  The code stays here so it
can come back by setting the constant to True.
"""
from __future__ import annotations

import datetime as dt
import threading
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import QObject, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (QCheckBox, QFrame, QGridLayout, QHBoxLayout, QLineEdit, QTextBrowser, QVBoxLayout,
                               QWidget)

from .. import appinfo as AI
from .sheets import Sheet
from .widgets import Button, CollapsibleSection, label, overline

#: process rule: "no update check for now" — False: no Settings › App rows, no check is ever started (the code is
#: kept so it can come back)
UPDATE_CHECK_ENABLED = False
#: QSettings keys (Prefs)
K_UPDATE_ON = "app/update_check"            # bool, default False (opt-in)
K_FEED_URL = "app/update_feed_url"          # str, default "" — [MISSING]: maintainer has not chosen a feed
K_LAST_CHECK = "app/update_last_check"      # ISO time of the last automatic check
K_LAST_SEEN = "app/last_seen_version"       # the version whose What's new was last shown
FEED_PLACEHOLDER = "[MISSING] release feed URL — https://… or file://…"
#: the licences of the files ajslice itself ships (as the v1.0 About listed them; the texts are in the package)
OWN_ASSETS = [("Open Sans (font)", "SIL Open Font License 1.1", "ajslice/gui/fonts/OFL_OpenSans.txt"),
              ("Source Code Pro (font)", "SIL Open Font License 1.1", "ajslice/gui/fonts/OFL_SourceCodePro.txt"),
              ("Lucide icons", "ISC License", "ajslice/gui/icons/LICENSE_lucide.txt")]


def _bool(v: Any) -> bool:
    return v is True or str(v).strip().lower() in ("1", "true", "yes", "on")


def _open_url(url: str) -> None:
    if url:
        QDesktopServices.openUrl(QUrl(url))


# --------------------------------------------------------------------------- #
# About
# --------------------------------------------------------------------------- #
def version_block() -> str:
    """The text *Copy version info* puts on the clipboard (bug reports)."""
    b = AI.build_info()
    pt = AI.preset_table_info()
    lines = [f"{AI.APP_DISPLAY_NAME} {b['version']} (ajslice)", f"built: {b['built']}", f"git: {b['git_ref']}",
             f"preset table: {Path(pt['path']).name} sha256 {str(pt['sha256'] or '—')[:12]} "
             f"({len(pt['presets'])} presets: {', '.join(pt['presets'])}"
             + ("" if pt["packaged"] else "; AJSLICE_NOZZLES") + ")"]
    lines += [f"{n}: {v}" for n, v in AI.versions()[1:]]
    return "\n".join(lines)


class AboutSheet(Sheet):
    """v1.1: version + build + git ref + preset table + versions, and the third-party licences as each package's
    metadata states them (the full texts: THIRD_PARTY_NOTICES.txt of the build, or *Save notices…*)."""

    def __init__(self, host: QWidget, *, whats_new: Optional[Callable[[], None]] = None,
                 save_path: Optional[Callable[[str, str, str], Optional[str]]] = None,
                 toast: Optional[Callable[..., Any]] = None) -> None:
        super().__init__(host, f"About {AI.APP_DISPLAY_NAME}", width=760, tall=True,
                         subtitle="STL → fabrication rules → AutoLISP (.lsp) for aerosol-jet printing on an Optomec "
                                  "AJ300.")
        self._save_path = save_path
        self._toast = toast
        b = AI.build_info()
        pt = AI.preset_table_info()
        self.info = {"build": b, "presets": pt}
        self.body.addWidget(overline("This copy"))
        rows = [("Version", b["version"]), ("Build date", b["built"]), ("Git ref", b["git_ref"]),
                ("Preset table", f"{Path(pt['path']).name} · sha256 {str(pt['sha256'] or '—')[:12]} · "
                                 f"{len(pt['presets'])} presets ({', '.join(pt['presets'])})"
                                 + ("" if pt["packaged"] else " · from AJSLICE_NOZZLES"))]
        if pt.get("version"):
            rows.insert(4, ("Preset table version", str(pt["version"])))
        self.body.addLayout(self._grid(rows, selectable=True))
        self.body.addWidget(overline("Python, Qt and libraries"))
        self.versions = AI.versions()[1:]
        self.body.addLayout(self._grid(self.versions, cols=2))
        self.body.addWidget(overline("Third-party licences"))
        lic = label("As each installed package's own metadata states it.", "caption")
        lic.setToolTip("As each installed package's own metadata states it (nothing typed from memory). The full "
                       "licence texts are in THIRD_PARTY_NOTICES.txt next to the program (the build writes it) — or "
                       "Save notices… below.")
        self.body.addWidget(lic)
        dists = AI.third_party(names=AI.LIBRARIES + AI.QT_DISTS + ("imageio", "lazy_loader"), with_texts=False)
        self.dists = dists
        self.body.addLayout(self._grid([(d.name, f"{d.version} · {d.licence}") for d in dists]))
        self.body.addLayout(self._grid([(n, w) for n, w, _ in OWN_ASSETS]))
        # v1.3 (item 3): the notices (Qt's LGPL terms, ffmpeg, the font and icon licence files) behind one collapsed
        # Details section; the full texts stay in THIRD_PARTY_NOTICES.txt / Save notices…
        self.lic_details = CollapsibleSection("Licence details", expanded=False, key="licences")
        self.lic_details.content.setProperty("uiText", "detail")
        qt = next((d for d in dists if d.name.lower().replace("_", "-") == "pyside6-essentials"), None)
        if qt is not None:
            self.qt_note = label(AI.QT_NOTICE.format(licence=qt.licence), "muted", wrap=True)
            self.lic_details.body.addWidget(self.qt_note)
        self.ff_lines = []
        for exe in AI.ffmpeg_executables():
            try:
                ff = AI.ffmpeg_info(exe)
            except OSError:
                continue
            line = AI.FFMPEG_NOTICE.format(file=ff.get("file"), line=AI.ffmpeg_licence_line(ff))
            self.ff_lines.append(line)
            self.lic_details.body.addWidget(label(line, "muted", wrap=True))
        self.lic_details.body.addWidget(label("Licence texts of the fonts and icons ship with the package: "
                                              + ", ".join(f for _, _, f in OWN_ASSETS) + ".", "caption", wrap=True))
        self.body.addWidget(self.lic_details)
        self.body.addWidget(label("Colours follow the CMU brand palette; no CMU logo is used.", "muted"))
        marks = label("(est.) marks the app's own estimates; ASSUMED and VERIFY badges mark values to check.",
                      "muted")
        self.body.addWidget(marks)
        self.body.addStretch(1)
        foot = self.use_footer()
        self.copy_btn = Button("Copy version info", "secondary", icon_name="list",
                               tooltip="Version, build, git ref, preset table and library versions — for a bug report")
        self.copy_btn.clicked.connect(self.copy_info)
        foot.addWidget(self.copy_btn)
        self.notices_file = AI.notices_file()
        if self.notices_file is not None:
            self.notices_btn = Button("Open third-party notices", "secondary", icon_name="file-text",
                                      tooltip=str(self.notices_file))
            self.notices_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.notices_file))))
        else:
            self.notices_btn = Button("Save notices…", "secondary", icon_name="download",
                                      tooltip="Write THIRD_PARTY_NOTICES.txt (every installed package's licence text, "
                                              "from its metadata)")
            self.notices_btn.clicked.connect(self.save_notices)
        foot.addWidget(self.notices_btn)
        if whats_new is not None:
            wn = Button("What's new", "ghost", icon_name="info")
            wn.clicked.connect(lambda: (self.close_sheet(), whats_new()))
            foot.addWidget(wn)
            self.whats_new_btn = wn
        foot.addStretch(1)
        c = Button("Close", "ghost")
        c.clicked.connect(self.close_sheet)
        foot.addWidget(c)

    @staticmethod
    def _grid(rows, *, cols: int = 1, selectable: bool = False) -> QGridLayout:
        g = QGridLayout()
        g.setHorizontalSpacing(16)
        g.setVerticalSpacing(4)
        per = (len(rows) + cols - 1) // cols if cols > 1 else len(rows)
        for i, (k, v) in enumerate(rows):
            c, r = divmod(i, per) if cols > 1 else (0, i)
            key = label(str(k), "muted")
            val = label(str(v), "value", wrap=True, selectable=selectable)
            for w in (key, val):                       # v1.3 fix round (2026-11-07): a table of data (package names,
                w.setProperty("uiText", "data")        # versions, licences as their metadata spells them)
            g.addWidget(key, r, 2 * c)
            g.addWidget(val, r, 2 * c + 1)
            g.setColumnStretch(2 * c + 1, 1)
        return g

    def copy_info(self) -> None:
        QGuiApplication.clipboard().setText(version_block())
        if self._toast:
            self._toast("ok", "Version info copied")

    def save_notices(self) -> Optional[Path]:
        if self._save_path is None:
            return None
        p = self._save_path("Save third-party notices", str(Path.home() / AI.NOTICES_NAME), "Text (*.txt)")
        if not p:
            return None
        ffs = [AI.ffmpeg_info(e) for e in AI.ffmpeg_executables()]
        Path(p).write_text(AI.notices_text(AI.third_party(), ffs), encoding="utf-8")
        if self._toast:
            self._toast("ok", f"Saved {Path(p).name}")
        return Path(p)


# --------------------------------------------------------------------------- #
# What's new
# --------------------------------------------------------------------------- #
class WhatsNewSheet(Sheet):
    """The current version's section of docs/CHANGELOG.md (Markdown)."""

    def __init__(self, host: QWidget, *, ver: Optional[str] = None, text: Optional[str] = None) -> None:
        ver = ver or AI.version()
        head, body, exact = AI.changelog_section(ver, text)
        import re as _re
        if exact and body:          # v1.6.0 (UI review UI-09): the version's test builds (1.6.0b1) follow its section
            pre = [(h, b) for v, h, b in AI.changelog_sections(text)
                   if v and v != ver and _re.fullmatch(_re.escape(ver) + r"(?:a|b|rc)\d+", v)]
            body = body + "".join(f"\n\n## {h}\n\n{b}" for h, b in pre)
        tail = _re.sub(r"^\[?v?\d+(?:\.\d+)*[A-Za-z0-9.+-]*\]?\s*[—–:-]*\s*", "", head or "").strip()
        super().__init__(host, f"What's new in {AI.APP_DISPLAY_NAME} {ver}", width=760, tall=True,
                         subtitle=(tail if exact else (f"The changelog has no section for {ver}; this is its newest "
                                                       f"({head})." if head else "No changelog in this copy.")))
        self.heading, self.markdown, self.exact = head, body, exact
        self.view = QTextBrowser()
        self.view.setOpenExternalLinks(True)
        self.view.setFrameShape(QFrame.Shape.NoFrame)
        self.view.setStyleSheet("QTextBrowser { background: transparent; border: none; }")
        self.view.setMarkdown(body or "docs/CHANGELOG.md is not in this copy.")
        self.view.setMinimumHeight(200)
        self.body.addWidget(self.view, 1)
        foot = self.use_footer()
        foot.addWidget(label(f"From {AI.CHANGELOG.relative_to(AI.ROOT) if AI.CHANGELOG.is_file() else 'docs/CHANGELOG.md'}"
                             , "caption"))
        foot.addStretch(1)
        c = Button("Close", "primary")
        c.clicked.connect(self.close_sheet)
        foot.addWidget(c)

    def _place(self) -> None:
        """A reading sheet: 80 % of the window's height (the notes scroll inside it)."""
        r = self.rect()
        w = min(self._w, max(320, r.width() - 64))
        h = max(240, int(r.height() * 0.8))
        self.card.setGeometry((r.width() - w) // 2, max(16, (r.height() - h) // 2), w, h)


# --------------------------------------------------------------------------- #
# update check
# --------------------------------------------------------------------------- #
class UpdateChecker(QObject):
    """Runs `appinfo.check_for_update` on a worker thread; `finished(info | None, error text, manual)` arrives on
    the GUI thread.  One check at a time."""

    finished = Signal(object, str, bool)

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._busy = False

    def busy(self) -> bool:
        return self._busy

    def start(self, url: str, *, manual: bool = False, current: Optional[str] = None,
              timeout: float = AI.UPDATE_TIMEOUT_S) -> bool:
        if not UPDATE_CHECK_ENABLED:                     # v1.1 fix round 2 (F4): "no update check for now"
            return False
        if self._busy:
            return False
        self._busy = True

        def run() -> None:
            errs: list = []
            info = AI.check_for_update(url, current, timeout=timeout, errors=errs)
            self._busy = False
            self.finished.emit(info, errs[0] if errs else "", manual)
        threading.Thread(target=run, name="ajslice-update-check", daemon=True).start()
        return True


class AppSettings(QObject):
    """Settings › App: the opt-in update check (off; disabled until a feed URL is set), the feed URL, Check now."""

    def __init__(self, prefs, *, on_result: Optional[Callable[[Any, str, bool], None]] = None,
                 parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.prefs = prefs
        self.checker = UpdateChecker(self)
        self.checker.finished.connect(self._done)
        self._on_result = on_result
        self.section = CollapsibleSection("App", expanded=False, key="app")
        body = self.section.body
        self.rows: list[QWidget] = []
        r1 = QWidget()
        l1 = QHBoxLayout(r1)
        l1.setContentsMargins(22, 3, 0, 3)
        l1.setSpacing(8)
        self.toggle = QCheckBox(r1)
        self.toggle.setAccessibleName("Check for updates")
        t = label("Check for updates (once a day, from the release feed below). It only tells you that a newer "
                  "version exists, with its links — it never downloads or installs anything.", None, wrap=True)
        t.mousePressEvent = lambda ev: self.toggle.toggle() if self.toggle.isEnabled() else None
        l1.addWidget(self.toggle, 0, Qt.AlignmentFlag.AlignTop)
        l1.addWidget(t, 1)
        r1.search_text = "check for updates update feed release app version new".casefold()
        r1.matches = lambda q, w=r1: not q or q.casefold() in w.search_text
        self.rows.append(r1)
        r2 = QWidget()
        l2 = QVBoxLayout(r2)
        l2.setContentsMargins(22, 2, 0, 2)
        l2.setSpacing(4)
        l2.addWidget(label("Release feed (JSON)", "label"))
        self.url = QLineEdit(str(prefs.get(K_FEED_URL, "") or ""))
        self.url.setPlaceholderText(FEED_PLACEHOLDER)
        self.url.setToolTip("The JSON release feed to read (docs/INSTALL.md › Update check): {\"latest\": "
                            "{\"version\": …, \"notes_url\": …, \"download_url\": …}} or a GitHub releases/latest API "
                            "URL. Empty = no check.")
        self.url.editingFinished.connect(self._url_edited)
        self.url.textChanged.connect(lambda _t: self._sync())
        l2.addWidget(self.url)
        rr = QHBoxLayout()
        self.check_btn = Button("Check now", "secondary", icon_name="refresh-cw",
                                tooltip="Read the feed once (5 s timeout)")
        self.check_btn.clicked.connect(self.check_now)
        rr.addWidget(self.check_btn)
        rr.addStretch(1)
        l2.addLayout(rr)
        self.status = label("", "caption", wrap=True)
        l2.addWidget(self.status)
        r2.search_text = "release feed url update check now app".casefold()
        r2.matches = lambda q, w=r2: not q or q.casefold() in w.search_text
        self.rows.append(r2)
        for r in self.rows:
            body.addWidget(r)
        self.toggle.setChecked(_bool(prefs.get(K_UPDATE_ON, False)) and bool(self.feed_url()))
        self.toggle.toggled.connect(self._toggled)
        self.last_info = None
        self._sync()

    def install(self, panel) -> None:
        """Add the group to the settings panel (before its closing stretch; searchable; its fold state remembered)."""
        lay = panel._body                                   # noqa: SLF001 — the panel's own group list
        idx = max(0, lay.count() - 1)
        lay.insertWidget(idx, self.section)
        panel._groups["app"] = self.section                 # noqa: SLF001
        panel._group_rows["app"] = list(self.rows)          # noqa: SLF001

    def feed_url(self) -> str:
        return self.url.text().strip()

    def enabled(self) -> bool:
        return self.toggle.isChecked() and bool(self.feed_url())

    def _sync(self) -> None:
        has = bool(self.feed_url())
        self.toggle.setEnabled(has)
        self.check_btn.setEnabled(has and not self.checker.busy())
        if not has:
            if self.toggle.isChecked():
                self.toggle.setChecked(False)
            self.status.setText("Off — no release feed set [MISSING]. Paste the feed's URL above to enable the check.")
        elif not self.status.text() or self.status.text().startswith("Off"):
            self.status.setText("On — checked at start, once a day." if self.toggle.isChecked() else
                                "Off (opt-in). Tick the box to check at start, once a day.")

    def _url_edited(self) -> None:
        self.prefs.set(K_FEED_URL, self.feed_url())
        self._sync()

    def _toggled(self, on: bool) -> None:
        self.prefs.set(K_UPDATE_ON, bool(on))
        self.status.setText("On — checked at start, once a day." if on else "Off (opt-in).")

    def check_now(self) -> bool:
        self.prefs.set(K_FEED_URL, self.feed_url())
        if not self.feed_url():
            self._sync()
            return False
        self.status.setText("Checking …")
        self.check_btn.setEnabled(False)
        return self.checker.start(self.feed_url(), manual=True)

    def auto_check(self) -> bool:
        """At start: only when ticked, a feed is set and the last check is a day old (and never while
        `UPDATE_CHECK_ENABLED` is False)."""
        if not UPDATE_CHECK_ENABLED or not self.enabled() or not AI.check_due(self.prefs.get(K_LAST_CHECK)):
            return False
        self.prefs.set(K_LAST_CHECK, dt.datetime.now().astimezone().isoformat(timespec="seconds"))
        return self.checker.start(self.feed_url(), manual=False)

    def _done(self, info, err: str, manual: bool) -> None:
        self.last_info = info
        self.check_btn.setEnabled(bool(self.feed_url()))
        if info is None:
            if manual:                                      # an automatic check stays silent on failure
                self.status.setText(f"Could not read the feed ({err or 'no answer'}). Nothing was changed.")
        elif info.newer:
            self.status.setText(f"{AI.APP_DISPLAY_NAME} {info.latest} is available (you have {info.current})"
                                + (f" — {info.date}" if info.date else "") + ".")
        else:
            self.status.setText(f"You have the newest version ({info.current}; the feed says {info.latest}).")
        if self._on_result is not None:
            self._on_result(info, err, manual)


def update_toast_text(info) -> str:
    links = " · ".join(t for t, u in (("release notes", info.notes_url), ("download page", info.download_url)) if u)
    return f"{AI.APP_DISPLAY_NAME} {info.latest} is available (you have {info.current})" + (f" — {links}" if links else "")
