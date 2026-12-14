"""
ajslice.gui.infill_controls — *Lattice infill* settings for the Optimize pane (v1.3 module, design specification).

A small widget the pane embeds: the cell (Off / Node / Diamond), the density (10–30 %, default 15) and the skin lines
(default 2). `value()` is the dict `optimize(infill=…)` takes — {"cell", "density" (a share 0–1), "skin_lines"} — or
None when Off; `changed(object)` is emitted with it on every edit. Short labels; the detail is in the tooltips.
"""
from __future__ import annotations

from typing import Any, Optional

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QGridLayout, QSpinBox, QVBoxLayout, QWidget

from .widgets import SegmentedControl, label, overline

#: the cells offered in the app (the CLI also takes "x"): key, button text, icon (none), tooltip
CELLS = (
    ("off", "Off", None, "No lattice: the design keeps its solid inside."),
    ("node", "Node", None, "Struts rise from the cell corners to a node over the centre, then fan out to the corners above. "
                     "Every node is a short vertical post, so the slicer follows each strut cleanly."),
    ("diamond", "Diamond", None, "The diamond lattice stretched in height so every strut leans at the critical angle or "
                           "steeper; each node is a vertical post."),
)
DENSITY_RANGE = (10, 30)          # % (user/process brief: 10–30 %)
DEFAULT_DENSITY = 15              # %
SKIN_RANGE = (1, 6)               # printed lines
DEFAULT_SKIN = 2
#: v1.6 work-package (review G2): a 2-digit field as wide as the sheet's *Height* field, not the sheet's width
FIELD_W = 130

DENSITY_TIP = ("The share of the inside the posts and struts fill, as printed (each drop counted at its printed size). "
               "The optimizer solves the cell width for it and reports the density it reached.")
SKIN_TIP = ("Printed lines of solid wall kept around the lattice on every layer; the bottom and top are solid too. "
            "The lattice fills what is left inside.")
TITLE_TIP = ("Adds one extra design: the body with a lattice inside a solid skin, offered only when it prints with "
             "no failing layer, also as its exported STL. Bodies too thin for one cell get no lattice.")


class InfillControls(QWidget):
    """*Lattice infill*: Off / Node / Diamond, density, skin lines → `value()` (dict | None), `changed(object)`."""

    changed = Signal(object)

    def __init__(self, value: Optional[dict] = None, *, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.title = overline("Lattice infill")
        self.title.setToolTip(TITLE_TIP)
        lay.addWidget(self.title)
        self.cell = SegmentedControl(CELLS, current="off", stretch=True)
        self.cell.changed.connect(self._edited)
        lay.addWidget(self.cell)
        self.fields = QWidget(self)                      # v1.6 work-package (G2): shown only with a lattice picked
        grid = QGridLayout(self.fields)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        self.density_label = label("Density", "caption")
        self.density_label.setToolTip(DENSITY_TIP)
        self.density = QSpinBox()
        self.density.setRange(*DENSITY_RANGE)
        self.density.setSuffix(" %")
        self.density.setValue(DEFAULT_DENSITY)
        self.density.setToolTip(DENSITY_TIP)
        self.density.setFixedWidth(FIELD_W)
        self.density.valueChanged.connect(self._edited)
        self.skin_label = label("Skin lines", "caption")
        self.skin_label.setToolTip(SKIN_TIP)
        self.skin = QSpinBox()
        self.skin.setRange(*SKIN_RANGE)
        self.skin.setValue(DEFAULT_SKIN)
        self.skin.setToolTip(SKIN_TIP)
        self.skin.setFixedWidth(FIELD_W)
        self.skin.valueChanged.connect(self._edited)
        grid.addWidget(self.density_label, 0, 0)
        grid.addWidget(self.density, 0, 1)
        grid.addWidget(self.skin_label, 1, 0)
        grid.addWidget(self.skin, 1, 1)
        grid.setColumnStretch(2, 1)
        lay.addWidget(self.fields)
        if value:
            self.set_value(value)
        self._sync()

    # ------------------------------------------------------------------ value
    def value(self) -> Optional[dict]:
        """The dict for `optimize(infill=…)`, or None when Off."""
        cell = self.cell.current()
        if cell in (None, "off"):
            return None
        return {"cell": str(cell), "density": round(self.density.value() / 100.0, 4), "skin_lines": int(self.skin.value())}

    def set_value(self, v: Any) -> None:
        """Show `v` (a dict as `value()` returns, None / "off" = Off) without emitting `changed`."""
        self.blockSignals(True)
        try:
            if not v or v == "off":
                self.cell.set_current("off")
            else:
                cell = str(v.get("cell", "node")).lower()
                self.cell.set_current(cell if cell in {k for k, *_ in CELLS} else "node")
                d = float(v.get("density", DEFAULT_DENSITY / 100.0))
                d = d * 100.0 if d <= 1.0 else d
                self.density.setValue(int(round(min(max(d, DENSITY_RANGE[0]), DENSITY_RANGE[1]))))
                self.skin.setValue(int(v.get("skin_lines", DEFAULT_SKIN)))
        finally:
            self.blockSignals(False)
        self._sync()

    # ------------------------------------------------------------------ internals
    def _sync(self) -> None:
        on = self.cell.current() not in (None, "off")
        for w in (self.density, self.density_label, self.skin, self.skin_label):
            w.setEnabled(on)
        self.fields.setVisible(on)                       # v1.6 work-package (G2): Density and Skin lines with a lattice only

    def _edited(self, *_a) -> None:
        self._sync()
        self.changed.emit(self.value())


__all__ = ["InfillControls", "CELLS", "DENSITY_RANGE", "DEFAULT_DENSITY", "SKIN_RANGE", "DEFAULT_SKIN"]
