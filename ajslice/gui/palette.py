"""
ajslice.gui.palette — the Ctrl+K Command Palette sheet.
"""
from __future__ import annotations

import re
from typing import Optional, Sequence

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QAction, QKeySequence, QPalette
from PySide6.QtWidgets import QListWidget, QListWidgetItem, QWidget

from .sheets import Sheet
from .widgets import SearchField, label

_MNEMONIC_RE = re.compile(r"&(.)")


def _clean_text(text: str) -> str:
    return _MNEMONIC_RE.sub(r"\1", str(text or "")).split("\t")[0].strip()


def _shortcut_text(act: QAction) -> str:
    sc = act.shortcuts()
    if not sc:
        return ""
    return sc[0].toString(QKeySequence.SequenceFormat.NativeText)


class CommandPaletteSheet(Sheet):
    """Searchable command palette over MainWindow QActions (Ctrl+K)."""

    def __init__(self, host: QWidget, actions: Sequence[QAction] = ()) -> None:
        super().__init__(host, "Command palette", width=560, tall=True,
                         subtitle="Filter commands by name or shortcut, then press Enter.")
        self._actions: list[QAction] = []
        self.search = SearchField("Type a command or shortcut…", parent=self)
        self.search.textChanged.connect(self._filter)
        self.search.installEventFilter(self)
        self.body.addWidget(self.search)

        self.list = QListWidget(self)
        self.list.setMinimumHeight(260)
        self.list.setAlternatingRowColors(True)
        self.list.itemActivated.connect(self._trigger_item)
        self.body.addWidget(self.list, 1)

        self.empty = label("No matching command.", "muted", parent=self)
        self.empty.hide()
        self.body.addWidget(self.empty)
        self.set_actions(actions)

    def set_actions(self, actions: Sequence[QAction]) -> None:
        seen: set[int] = set()
        out: list[QAction] = []
        for a in actions:
            if not isinstance(a, QAction) or id(a) in seen:
                continue
            if a.isSeparator() or not _clean_text(a.text()):
                continue
            seen.add(id(a))
            out.append(a)
        self._actions = out
        self._filter(self.search.text())

    def _filter(self, query: str) -> None:
        q = str(query or "").strip().casefold()
        self.list.clear()
        dis_color = self.palette().color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text)
        for act in self._actions:
            name = _clean_text(act.text())
            sc = _shortcut_text(act)
            tip = str(act.toolTip() or "")
            hay = f"{name} {sc} {tip}".casefold()
            if q and q not in hay:
                continue
            disp = f"{name}   ({sc})" if sc else name
            it = QListWidgetItem(disp)
            it.setData(Qt.ItemDataRole.UserRole, act)
            if tip:
                it.setToolTip(tip)
            if not act.isEnabled():
                it.setForeground(dis_color)
            self.list.addItem(it)
        has = self.list.count() > 0
        self.list.setVisible(has)
        self.empty.setVisible(not has)
        if has:
            self.list.setCurrentRow(0)

    def _trigger_item(self, item: Optional[QListWidgetItem]) -> None:
        if item is None:
            return
        act = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(act, QAction) or not act.isEnabled():
            return
        self.close_sheet()
        act.trigger()

    def trigger_selected(self) -> bool:
        it = self.list.currentItem()
        if it is None:
            return False
        act = it.data(Qt.ItemDataRole.UserRole)
        if not isinstance(act, QAction) or not act.isEnabled():
            return False
        self.close_sheet()
        act.trigger()
        return True

    def open_sheet(self) -> None:
        super().open_sheet()
        self.search.clear()
        self._filter("")
        self.search.setFocus(Qt.FocusReason.ShortcutFocusReason)

    def eventFilter(self, obj: QObject, ev) -> bool:       # noqa: N802 — Qt's name
        if obj is getattr(self, "search", None) and ev.type() == QEvent.Type.KeyPress:
            k = ev.key()
            if k == Qt.Key.Key_Down:
                n = self.list.count()
                if n:
                    self.list.setCurrentRow(min(n - 1, self.list.currentRow() + 1))
                return True
            if k == Qt.Key.Key_Up:
                if self.list.count():
                    self.list.setCurrentRow(max(0, self.list.currentRow() - 1))
                return True
            if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.trigger_selected()
                return True
            if k == Qt.Key.Key_Escape:
                if self.search.text():
                    self.search.clear()
                else:
                    self.close_sheet()
                return True
        return super().eventFilter(obj, ev)
