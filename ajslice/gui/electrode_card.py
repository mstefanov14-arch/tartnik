"""
ajslice.gui.electrode_card — the *Electrode* metrics card (v1.1 Phase 2, module; lattice specification, desktop GUI design notes).

"This puts the battery numbers next to the geometry." Every number is `electrode.electrode_metrics(…)` (module) of
the plan on screen — a parametric plan, a sliced model, an optimizer candidate — so lattices, pads and candidates can be
compared. Each row is ajslice's own number (ours); its basis is the row's tooltip and the "How measured" dropdown.

Areal loading needs the ink's dried density and solids fraction (`electrode.INK_KEYS`, Settings › Ink, empty by
default, kept for the session). Without both the row reads "[MISSING]: add the ink's dried density and solids
fraction" — never a typical value.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QVBoxLayout, QWidget

from ..services import plain as P
from .widgets import Button, CollapsibleSection, KeyValueList, TagLabel, WhyDropdown, label

log = logging.getLogger("ajslice.gui")

#: the row the card shows when the ink is not given (user/process ink library comes later, module)
MISSING_TEXT = "Needs the ink's density"          # v1.3 (item 3): the row says what to add; the ink button adds it
#: card rows: (key, label) in order
ROWS = (("solid_volume_mm3", "Solid volume"), ("footprint_area_mm2", "Footprint"),
        ("solid_fraction", "Solid fraction"), ("surface_area_per_footprint", "Surface / footprint"),
        ("height_um", "Height"), ("areal_loading_mg_cm2", "Areal loading"))


def compute(obj: Any, profile: Any, ink: Optional[dict] = None) -> dict:
    """`electrode.electrode_metrics(obj, profile, ink=…)` (worker thread); {"error": …} when it cannot be read."""
    from ..electrode import electrode_metrics
    try:
        return electrode_metrics(obj, profile, ink=dict(ink or {}) or None)
    except Exception as exc:                            # display only: never breaks the inspector
        log.info("electrode metrics failed", exc_info=True)
        return {"error": f"{exc.__class__.__name__}: {exc}"}


def ink_key(ink: Optional[dict]) -> tuple:
    return tuple(sorted((k, str(v)) for k, v in (ink or {}).items() if v not in (None, "")))


def row_values(m: dict) -> list[tuple[str, str, str]]:
    """[(label, value, basis)]; the loading row "[MISSING]: …" without the ink.  v1.3 (item 3): no "(est.)" on each
    row — the card carries one "est." badge."""
    b = dict(m.get("basis") or {})
    out = []
    vol, area = m.get("solid_volume_mm3"), m.get("footprint_area_mm2")
    out.append(("Solid volume", f"{float(vol or 0):.4g} mm³", b.get("solid_volume_mm3", "")))
    out.append(("Footprint", f"{float(area or 0):.4g} mm²", b.get("footprint_area_mm2", "")))
    phi = m.get("solid_fraction")
    out.append(("Solid fraction", (f"{phi:.3f} · porosity {m['porosity']:.3f}" if phi is not None else
                                   "— (no footprint or height)"), b.get("solid_fraction", "")))
    spf = m.get("surface_area_per_footprint")
    sb = dict(m.get("surface_breakdown_mm2") or {})
    sbt = (f"; sides {sb.get('sides', 0):.3g}, top {sb.get('top', 0):.3g}, bottom {sb.get('bottom', 0):.3g}, treads "
           f"{sb.get('ledges', 0):.3g} mm²") if sb else ""
    out.append(("Surface / footprint", (f"{spf:.2f} × · {float(m.get('surface_area_mm2') or 0):.4g} mm²"
                                        if spf is not None else "—"), b.get("surface_area_mm2", "") + sbt))
    out.append(("Height", f"{float(m.get('height_um') or 0):,.1f} µm", b.get("height_um", "")))
    load = m.get("areal_loading_mg_cm2")
    if load is not None:
        ink = dict(m.get("ink") or {})
        act = m.get("active_loading_mg_cm2")
        v = f"{load:.3g} mg cm⁻²" + (f" · active {act:.3g}" if act is not None else "")
        why = (b.get("areal_loading_mg_cm2", "") + f" — ink{(' ' + ink['name']) if ink.get('name') else ''}: dried "
               f"density {ink.get('dried_density_g_cm3'):g} g/cm³ × solids fraction {ink.get('solids_fraction'):g}"
               + (f", active fraction {ink.get('active_fraction'):g}" if ink.get("active_fraction") else ""))
        out.append(("Areal loading", v, why))
    else:
        out.append(("Areal loading", MISSING_TEXT, str(m.get("loading_status") or "")))
    return out


def rationale(m: dict) -> P.Rationale:
    """The "How measured" dropdown: each metric's basis (rows), what it means (bullets), the sources (basis)."""
    b = dict(m.get("basis") or {})
    rows = [("Volume", b.get("solid_volume_mm3", "")), ("Footprint", b.get("footprint_area_mm2", "")),
            ("Height", b.get("height_um", "")), ("Solid fraction", b.get("solid_fraction", "")),
            ("Surface", b.get("surface_area_mm2", "")), ("Loading", b.get("areal_loading_mg_cm2", ""))]
    bullets = ["Porosity = 1 − the solid fraction: the open share of the footprint × height box.",
               "Surface / footprint: how much electrode surface stands on each mm² of current collector.",
               "Areal loading needs the ink (Settings › Ink): no typical value is ever assumed."]
    basis = [f"Sections: {m.get('sections', '—')}.",
             f"Layer height {float(m.get('layer_height_um') or 0):g} µm — the estimate in Settings › Process "
             "[ASSUMED].", "Every number is the app's own estimate; nothing "
                           "is measured."]
    return P.Rationale(heading="", rows=[(k, v) for k, v in rows if v], bullets=bullets, basis=basis)


class ElectrodeCard(QFrame):
    """The card: title + "ours", the rows, "How measured". `compact` (the optimizer's compare panes): no frame title
    row of its own, an overline instead."""

    inkRequested = Signal()

    #: the inspector's card starts folded (maintainer, v1.0: "critical language is fail or warning layers … with the full
    #: rationale in a dropdown" — the inspector stays ≤ 60 words); the user's last choice is kept for the session
    open_default = False

    def __init__(self, *, compact: bool = False, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.compact = compact
        self.setProperty("role", "card" if not compact else "")
        outer = QVBoxLayout(self)
        m = 0 if compact else 12
        outer.setContentsMargins(m, (m - 2) if m else 0, m, m)
        outer.setSpacing(6)
        self.fold = None
        if compact:                                    # the compare panes: open (that is what they compare)
            head = QHBoxLayout()
            head.setSpacing(6)
            self.title = label("ELECTRODE", "overline")
            head.addWidget(self.title)
            self.tag = TagLabel("est.", "default", "Tartnik's own estimates from the layer sections — nothing measured")
            head.addWidget(self.tag)
            head.addStretch(1)
            outer.addLayout(head)
            lay = outer
        else:                                          # the inspector: folded, one line of numbers beside the title
            self.fold = CollapsibleSection("Electrode", expanded=ElectrodeCard.open_default, key="electrode")
            self.fold.toggled.connect(self._toggled)
            self.fold.header_button().setToolTip("Electrode metrics (est.): solid volume, footprint, solid fraction "
                                                 "/ porosity, surface per footprint, height, areal loading")
            self.title = self.fold.header_button()
            self.tag = None
            outer.addWidget(self.fold)
            lay = self.fold.body
        self.rows = KeyValueList(label_w=118 if not compact else 104)
        lay.addWidget(self.rows)
        self.state = label("", "caption", wrap=True)
        lay.addWidget(self.state)
        self.ink_btn = Button("Add the ink…", "link", tooltip="Settings › Ink: the dried density and the solids "
                                                             "fraction of your ink (kept for this session)")
        self.ink_btn.clicked.connect(self.inkRequested)
        self.ink_btn.hide()
        lay.addWidget(self.ink_btn)
        self.how = WhyDropdown("How measured")
        lay.addWidget(self.how)
        self.metrics: Optional[dict] = None
        self.set_pending()

    def _toggled(self, on: bool) -> None:
        ElectrodeCard.open_default = bool(on)

    def set_expanded(self, on: bool) -> None:
        if self.fold is not None:
            self.fold.set_expanded(bool(on), emit=False)

    def expanded(self) -> bool:
        return self.fold.expanded() if self.fold is not None else True

    def _summary(self, text: str) -> None:
        if self.fold is not None:
            self.fold.set_summary(text)

    def set_pending(self, text: str = "Measuring the layer sections…") -> None:
        self._summary("…")
        self.metrics = None
        self.rows.clear()
        self._texts: list = []
        self.state.setText(text)
        self.state.setVisible(bool(text))
        self.how.setVisible(False)
        self.ink_btn.hide()

    def set_metrics(self, m: Optional[dict]) -> None:
        self.metrics = m
        self.rows.clear()
        self._texts = []
        if not m or m.get("error"):
            self._summary("not available")
            self.state.setText(f"Electrode metrics not available: {(m or {}).get('error', 'no plan')}")
            self.state.show()
            self.how.setVisible(False)
            self.ink_btn.hide()
            return
        if not m.get("n_layers"):
            self._summary("nothing deposited")
            self.state.setText("Nothing deposited — no electrode metrics.")
            self.state.show()
            self.how.setVisible(False)
            return
        self.state.hide()
        phi, spf = m.get("solid_fraction"), m.get("surface_area_per_footprint")
        self._summary(" · ".join(x for x in ((f"solid {phi:.3f}" if phi is not None else ""),
                                             (f"{spf:.2f}× surface" if spf is not None else "")) if x) + " · est.")
        for k, v, why in row_values(m):
            missing = v == MISSING_TEXT
            from .adapters import ui_marks                     # v1.3 (item 3): the basis says "(est.)"
            self.rows.add(k, v, tooltip=ui_marks(why), mono=not missing, sev="warn" if missing else None)
            self._texts.append((k, v))
        self.ink_btn.setVisible(m.get("areal_loading_mg_cm2") is None and not self.compact)
        self.how.set_rationale(rationale(m))
        self.how.setVisible(True)

    def texts(self) -> list[tuple[str, str]]:
        """(label, value) of the rows on the card (tests, the word checks)."""
        return list(self._texts)


__all__ = ["ElectrodeCard", "compute", "row_values", "rationale", "ink_key", "MISSING_TEXT", "ROWS"]
