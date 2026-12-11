"""
ajslice.gui.style — the application stylesheet (Qt QSS) built from ajslice.gui.tokens (v0.8).

Owner: module after the parent's first version (the parent wrote the base so both builders style against one
system from the start).  module does not edit this file: its widgets opt in through the dynamic properties below,
and anything view-specific goes in the workspace's own scoped stylesheet.

Conventions — set with `w.setProperty(name, value)` (then `style().unpolish(w); style().polish(w)` if changed later):
  role      on QPushButton / QToolButton: "primary" (the one main action of a region: Slice, Generate, Export) ·
            "secondary" (default buttons) · "ghost" (low-emphasis text buttons) · "tool" (icon-only toolbar
            buttons, checkable for toggles) · "segment" (checkable buttons of a segmented control — put them in a
            QFrame with role "segmented") · "danger" (Cancel slicing, Discard)
            on QFrame: "card" (raised group) · "panel" (side panel body) · "toolbar" (a floating tool strip over a
            viewport) · "segmented" (segmented-control container) · "divider" (1-px rule) · "header" (the top bar) ·
            "statusbar" (the bottom bar) · "rail" (the left mode rail) · "tile" (a metric tile)
            on QLabel: "overline" (section heading, caps) · "title" · "heading" · "caption" · "muted" ·
            "numeric" (mono, tabular) · "numeric-l" (mono, tile values) · "code" · "tag" (provenance tag pill)
  status    on QLabel / QFrame: "ok" | "warn" | "fail" | "info" — text colour (and a left bar on QFrame[role=card])
  tag       on QLabel[role=tag]: "preset" | "default" | "assumed" | "verify" | "user" | "measured"
  dense     "true" on QTableView / QTreeView for 22-px rows
module additions (v0.8): QToolButton role "header" (header actions) · "chip" (header confirm / job chips, with
  `status`) · "sb" (status-bar items) · "disclosure" (collapsible-section headers) · "link" (inline text actions);
  QFrame role "chip" / "banner" / "toast" / "sheet" / "sheet-head" / "actionbar" / "vsep" / "callout" / "stage" /
  "panel-head" / "workspace-host"; QLabel role "wordmark" / "label" / "kbd" / "dot" / "value"; QLineEdit role
  "number" (mono, unit suffix drawn by the widget) / "search"; QPushButton `size` "lg".  Translucent status fills are
  the status colour at a fixed alpha, composed here from the token (never a new hex).  `current_theme()` is the theme
  `apply()` set last (painted widgets read their colours from it).
Fonts: Open Sans everywhere, Source Code Pro for role numeric / numeric-l / code and QSpinBox / QDoubleSpinBox
values (tabular figures).
"""
from __future__ import annotations

from . import tokens as T

_CURRENT = {"theme": T.DEFAULT_THEME}


def current_theme() -> str:
    """The theme the last `apply()` set ('dark' until then)."""
    return _CURRENT["theme"]


def pal() -> dict:
    """The colour roles of the current theme."""
    return T.palette(current_theme())


def alpha(hex_color: str, a: float) -> str:
    """'rgba(r, g, b, a)' of a token colour at alpha `a` (0–1) — the translucent status fills."""
    r, g, b, _ = T.rgba(hex_color)
    return f"rgba({r}, {g}, {b}, {a:.3f})"


def repolish(w) -> None:
    """Re-apply the stylesheet to a widget after a dynamic property changed."""
    st = w.style()
    st.unpolish(w)
    st.polish(w)
    w.update()


def glyph_dir(theme: str = T.DEFAULT_THEME) -> str:
    """A folder of tinted SVG glyphs the stylesheet references (check mark, arrows) — written once per theme into
    the user's temp folder (QSS can only point at files), forward slashes for Qt."""
    import tempfile
    from pathlib import Path
    p = T.palette(theme)
    d = Path(tempfile.gettempdir()) / f"ajslice_gui_glyphs_{theme}"
    d.mkdir(parents=True, exist_ok=True)
    for name, role, out in (("check", "on_accent", "check"), ("chevron-down", "text_muted", "down"),
                            ("chevron-up", "text_muted", "up"), ("chevron-down", "text_disabled", "down_off"),
                            ("chevron-up", "text_disabled", "up_off")):
        svg = (T.ICON_DIR / f"{name}.svg").read_text(encoding="utf-8").replace("currentColor", p[role][:7])
        if name == "check":
            svg = svg.replace('stroke-width="2"', 'stroke-width="3.5"')
        target = d / f"{out}.svg"
        if not target.exists() or target.read_text(encoding="utf-8") != svg:
            target.write_text(svg, encoding="utf-8")
    return d.as_posix()


def qss(theme: str = T.DEFAULT_THEME) -> str:
    """The full application stylesheet for a theme.  (QSS has no text-transform: QLabel role "overline" text is
    upper-cased by the code that sets it, or use tokens.qfont("overline").)"""
    p = T.palette(theme)
    g = glyph_dir(theme)
    r_sm, r_md, r_lg = T.RADIUS["sm"], T.RADIUS["md"], T.RADIUS["lg"]
    ui, mono = T.FONT_UI, T.FONT_MONO
    ctl = T.SIZE["control_h"]
    btn = T.SIZE["button_h"]
    tb = T.SIZE["toolbar_btn"]
    c = dict(p)
    return f"""
/* ---------- base ---------- */
* {{ font-family: "{ui}"; font-size: 13px; }}
QWidget {{ color: {c['text_2']}; background: transparent; selection-background-color: {c['selection_bg']};
          selection-color: {c['text']}; }}
QMainWindow, QDialog {{ background: {c['bg_app']}; }}
QMainWindow::separator {{ background: {c['border']}; width: 1px; height: 1px; }}
QToolTip {{ background: {c['surface_3']}; color: {c['text']}; border: 1px solid {c['border_strong']};
           border-radius: {r_sm}px; padding: 4px 8px; font-size: 12px; }}
QFrame[role="panel"] {{ background: {c['surface_1']}; }}
QFrame[role="header"] {{ background: {c['surface_0']}; border-bottom: 1px solid {c['border']}; }}
QFrame[role="statusbar"] {{ background: {c['surface_0']}; border-top: 1px solid {c['border']}; }}
QFrame[role="rail"] {{ background: {c['surface_0']}; border-right: 1px solid {c['border']}; }}
QFrame[role="card"] {{ background: {c['surface_2']}; border: 1px solid {c['border']}; border-radius: {r_md}px; }}
QFrame[role="card"][status="ok"] {{ border-left: 3px solid {c['ok']}; }}
QFrame[role="card"][status="warn"] {{ border-left: 3px solid {c['warn']}; }}
QFrame[role="card"][status="fail"] {{ border-left: 3px solid {c['fail']}; }}
QFrame[role="card"][status="info"] {{ border-left: 3px solid {c['info']}; }}
QFrame[role="tile"] {{ background: {c['surface_2']}; border: 1px solid {c['border']}; border-radius: {r_md}px; }}
QFrame[role="toolbar"] {{ background: {c['surface_1']}; border: 1px solid {c['border']}; border-radius: {r_md}px; }}
QFrame[role="divider"] {{ background: {c['border']}; max-height: 1px; min-height: 1px; border: none; }}
QFrame[role="segmented"] {{ background: {c['surface_2']}; border: 1px solid {c['border']}; border-radius: {r_sm}px; }}

/* ---------- text roles ---------- */
QLabel[role="overline"] {{ color: {c['text_muted']}; font-size: 11px; font-weight: 600; letter-spacing: 0.6px; }}
QLabel[role="title"] {{ color: {c['text']}; font-size: 14px; font-weight: 600; }}
QLabel[role="heading"] {{ color: {c['text']}; font-size: 17px; font-weight: 600; }}
QLabel[role="caption"] {{ color: {c['text_muted']}; font-size: 11px; }}
QLabel[role="caption"][need="true"] {{ font-size: 12px; }}
QLabel[role="muted"] {{ color: {c['text_muted']}; }}
QLabel[role="numeric"] {{ font-family: "{mono}"; color: {c['text']}; font-size: 13px; font-weight: 500; }}
QLabel[role="numeric-l"] {{ font-family: "{mono}"; color: {c['text']}; font-size: 22px; font-weight: 600; }}
QLabel[role="code"] {{ font-family: "{mono}"; color: {c['text_2']}; font-size: 12px; }}
QLabel[status="ok"] {{ color: {c['ok_text']}; }}
QLabel[status="warn"] {{ color: {c['warn_text']}; }}
QLabel[status="fail"] {{ color: {c['fail_text']}; }}
QLabel[status="info"] {{ color: {c['info_text']}; }}
QLabel[role="tag"] {{ font-size: 10px; font-weight: 600; padding: 0px 5px; border-radius: {r_sm}px;
                     border: 1px solid {c['border_strong']}; color: {c['text_muted']}; background: {c['surface_2']}; }}
QLabel[role="tag"][tag="assumed"] {{ color: {c['warn_text']}; border-color: {c['warn']}; }}
QLabel[role="tag"][tag="verify"] {{ color: {c['warn_text']}; border-color: {c['warn']}; }}
QLabel[role="tag"][tag="user"] {{ color: {c['ok_text']}; border-color: {c['ok']}; }}
QLabel[role="tag"][tag="measured"] {{ color: {c['ok_text']}; border-color: {c['ok']}; }}
QLabel a {{ color: {c['accent_text']}; }}

/* ---------- buttons ---------- */
QPushButton {{ min-height: {btn - 2}px; padding: 0px 12px; border-radius: {r_sm}px; font-weight: 500;
              color: {c['text']}; background: {c['surface_3']}; border: 1px solid {c['border_strong']}; }}
QPushButton:hover {{ background: {c['surface_4']}; }}
QPushButton:pressed {{ background: {c['surface_2']}; }}
QPushButton:focus {{ border: {T.FOCUS_PX}px solid {c['focus']}; }}
QPushButton:disabled {{ color: {c['text_disabled']}; background: {c['surface_2']}; border-color: {c['border']}; }}
QPushButton[role="primary"] {{ background: {c['accent']}; color: {c['on_accent']}; border: 1px solid {c['accent']};
                              font-weight: 600; }}
QPushButton[role="primary"]:hover {{ background: {c['accent_hover']}; border-color: {c['accent_hover']}; }}
QPushButton[role="primary"]:pressed {{ background: {c['accent_pressed']}; }}
QPushButton[role="primary"]:disabled {{ background: {c['surface_3']}; color: {c['text_disabled']};
                                       border-color: {c['border']}; }}
QPushButton[role="ghost"] {{ background: transparent; border: 1px solid transparent; color: {c['text_2']}; }}
QPushButton[role="ghost"]:hover {{ background: {c['surface_3']}; color: {c['text']}; }}
QPushButton[role="danger"] {{ background: transparent; color: {c['fail_text']}; border: 1px solid {c['fail']}; }}
QPushButton[role="danger"]:hover {{ background: {c['surface_3']}; }}
QToolButton {{ border: 1px solid transparent; border-radius: {r_sm}px; padding: 3px; color: {c['text_2']};
              background: transparent; }}
QToolButton:hover {{ background: {c['surface_3']}; color: {c['text']}; }}
QToolButton:pressed {{ background: {c['surface_4']}; }}
QToolButton:checked {{ background: {c['surface_4']}; color: {c['text']}; border-color: {c['border_strong']}; }}
QToolButton:disabled {{ color: {c['text_disabled']}; }}
QToolButton[role="tool"] {{ min-width: {tb - 8}px; min-height: {tb - 8}px; }}
QToolButton[role="segment"], QPushButton[role="segment"] {{ border: none; border-radius: {r_sm - 1}px;
              padding: 3px 10px; color: {c['text_muted']}; background: transparent; font-weight: 500; min-height: {ctl - 6}px; }}
QToolButton[role="segment"]:hover, QPushButton[role="segment"]:hover {{ color: {c['text']}; }}
QToolButton[role="segment"]:checked, QPushButton[role="segment"]:checked {{ background: {c['surface_4']};
              color: {c['text']}; border-bottom: 2px solid {c['accent']}; }}
QToolButton::menu-indicator {{ image: none; width: 0px; }}

/* ---------- inputs ---------- */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background: {c['surface_2']}; border: 1px solid {c['border_strong']}; border-radius: {r_sm}px;
    color: {c['text']}; padding: 0px 6px; min-height: {ctl - 2}px; }}
QPlainTextEdit, QTextEdit {{ padding: 4px 6px; }}
QSpinBox, QDoubleSpinBox {{ font-family: "{mono}"; padding-right: 2px; }}
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{ border-color: {c['text_muted']}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {{
    border: 1px solid {c['focus']}; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    color: {c['text_disabled']}; background: {c['surface_1']}; border-color: {c['border']}; }}
QLineEdit[invalid="true"], QSpinBox[invalid="true"], QDoubleSpinBox[invalid="true"] {{ border-color: {c['fail']}; }}
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {{
    width: 14px; border: none; background: transparent; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url("{g}/up.svg"); width: 9px; height: 9px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url("{g}/down.svg"); width: 9px; height: 9px; }}
QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled {{ image: url("{g}/up_off.svg"); }}
QSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:disabled {{ image: url("{g}/down_off.svg"); }}
QComboBox::drop-down {{ border: none; width: 20px; }}
QComboBox::down-arrow {{ image: url("{g}/down.svg"); width: 11px; height: 11px; }}
QComboBox::down-arrow:disabled {{ image: url("{g}/down_off.svg"); }}
QComboBox QAbstractItemView {{ background: {c['surface_2']}; border: 1px solid {c['border_strong']};
    selection-background-color: {c['surface_4']}; selection-color: {c['text']}; outline: none; padding: 2px; }}
QCheckBox, QRadioButton {{ spacing: 8px; color: {c['text_2']}; }}
QCheckBox:disabled, QRadioButton:disabled {{ color: {c['text_disabled']}; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 14px; height: 14px; border: 1px solid {c['border_strong']};
    background: {c['surface_2']}; }}
QCheckBox::indicator {{ border-radius: {r_sm}px; }}
QRadioButton::indicator {{ border-radius: 7px; }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color: {c['text_muted']}; }}
QCheckBox::indicator:checked {{ background: {c['accent']}; border-color: {c['accent']}; image: url("{g}/check.svg"); }}
QCheckBox::indicator:checked:disabled {{ background: {c['surface_4']}; border-color: {c['border_strong']}; }}
QRadioButton::indicator:checked {{ background: {c['surface_2']}; border: 4px solid {c['accent']}; }}

/* ---------- slider (the layer slider) ---------- */
QSlider::groove:horizontal {{ height: 4px; background: {c['surface_4']}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {c['accent']}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 14px; height: 14px; margin: -6px 0; border-radius: 7px;
    background: {c['text']}; border: 2px solid {c['accent']}; }}
QSlider::handle:horizontal:hover {{ background: {c['on_accent']}; }}
QSlider::groove:vertical {{ width: 4px; background: {c['surface_4']}; border-radius: 2px; }}
QSlider::add-page:vertical {{ background: {c['accent']}; border-radius: 2px; }}
QSlider::handle:vertical {{ width: 14px; height: 14px; margin: 0 -6px; border-radius: 7px;
    background: {c['text']}; border: 2px solid {c['accent']}; }}

/* ---------- tabs ---------- */
QTabWidget::pane {{ border: none; border-top: 1px solid {c['border']}; background: transparent; }}
QTabWidget::tab-bar {{ left: 0px; }}
QTabWidget {{ background: transparent; }}
QTabBar {{ qproperty-drawBase: 0; background: transparent; }}
QTabBar::tab {{ background: transparent; color: {c['text_muted']}; padding: 6px 12px; border: none;
    border-bottom: 2px solid transparent; font-weight: 500; }}
QTabBar::tab:hover {{ color: {c['text']}; }}
QTabBar::tab:selected {{ color: {c['text']}; border-bottom: 2px solid {c['accent']}; }}
QTabBar::tab:disabled {{ color: {c['text_disabled']}; }}

/* ---------- tables, trees, lists ---------- */
QTableView, QTreeView, QListView {{ background: {c['surface_1']}; alternate-background-color: {c['surface_2']};
    border: 1px solid {c['border']}; border-radius: {r_sm}px; gridline-color: {c['border']}; outline: none; }}
QTableView::item, QTreeView::item, QListView::item {{ padding: 2px 6px; min-height: {T.SIZE['row_h'] - 4}px; }}
QTableView[dense="true"]::item, QTreeView[dense="true"]::item {{ min-height: 18px; padding: 1px 6px; }}
QTableView::item:selected, QTreeView::item:selected, QListView::item:selected {{ background: {c['surface_4']};
    color: {c['text']}; }}
QTableView::item:hover, QTreeView::item:hover, QListView::item:hover {{ background: {c['surface_3']}; }}
QHeaderView::section {{ background: {c['surface_2']}; color: {c['text_muted']}; border: none;
    border-bottom: 1px solid {c['border']}; border-right: 1px solid {c['border']}; padding: 4px 6px;
    font-size: 11px; font-weight: 600; }}
QTableCornerButton::section {{ background: {c['surface_2']}; border: none; }}

/* ---------- menus ---------- */
QMenuBar {{ background: transparent; color: {c['text_2']}; }}
QMenuBar::item {{ padding: 4px 10px; background: transparent; border-radius: {r_sm}px; }}
QMenuBar::item:selected {{ background: {c['surface_3']}; color: {c['text']}; }}
QMenu {{ background: {c['surface_2']}; border: 1px solid {c['border_strong']}; border-radius: {r_md}px; padding: 4px; }}
QMenu::item {{ padding: 5px 24px 5px 10px; border-radius: {r_sm}px; color: {c['text_2']}; }}
QMenu::item:selected {{ background: {c['surface_4']}; color: {c['text']}; }}
QMenu::item:disabled {{ color: {c['text_disabled']}; }}
QMenu::separator {{ height: 1px; background: {c['border']}; margin: 4px 6px; }}
QMenu::icon {{ padding-left: 6px; }}

/* ---------- scroll bars, splitters, progress ---------- */
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ width: 10px; background: transparent; margin: 0; }}
QScrollBar:horizontal {{ height: 10px; background: transparent; margin: 0; }}
QScrollBar::handle:vertical {{ background: {c['surface_4']}; border-radius: 4px; min-height: 24px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {c['surface_4']}; border-radius: 4px; min-width: 24px; margin: 2px; }}
QScrollBar::handle:hover {{ background: {c['border_strong']}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QSplitter::handle {{ background: {c['border']}; }}
QSplitter::handle:horizontal {{ width: 1px; }}
QSplitter::handle:vertical {{ height: 1px; }}
QSplitter::handle:hover {{ background: {c['accent']}; }}
QProgressBar {{ background: {c['surface_3']}; border: none; border-radius: 2px; max-height: 4px; min-height: 4px;
    text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {c['accent']}; border-radius: 2px; }}
QProgressBar[status="fail"]::chunk {{ background: {c['fail']}; }}
QGroupBox {{ border: none; margin-top: 18px; padding-top: 4px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 0px; padding: 0px; color: {c['text_muted']};
    font-size: 11px; font-weight: 600; }}
""" + q1_qss(theme) + v10_qss(theme)


class _SpinBoxNoButtons:
    """Qt's stylesheet style collapses the editor of a QAbstractSpinBox with `NoButtons` to 1 px as soon as any box
    rule (border, padding) styles it (reported by module; Qt 6.12).  A stylesheet cannot select the enum, so an
    application event filter marks such spin boxes `nobuttons="true"` when they are polished / shown, and the rule in
    q1_qss() gives their (absent) buttons zero width at the content origin — the editor then gets the whole field."""

    _filter = None

    @classmethod
    def install(cls, app) -> None:
        if cls._filter is not None:
            return
        from PySide6.QtCore import QEvent, QObject
        from PySide6.QtWidgets import QAbstractSpinBox

        class F(QObject):
            def eventFilter(self, obj, ev):                     # noqa: N802 (Qt name)
                t = ev.type()
                if t in (QEvent.Type.Polish, QEvent.Type.Show) and isinstance(obj, QAbstractSpinBox):
                    nb = "true" if obj.buttonSymbols() == QAbstractSpinBox.ButtonSymbols.NoButtons else "false"
                    if obj.property("nobuttons") != nb:
                        obj.setProperty("nobuttons", nb)
                        if t == QEvent.Type.Show:
                            repolish(obj)
                return False
        cls._filter = F(app)
        app.installEventFilter(cls._filter)


def q1_qss(theme: str = T.DEFAULT_THEME) -> str:
    """Rules on top of the base stylesheet for application shell components."""
    c = dict(T.palette(theme))
    a = alpha
    r_sm, r_md, r_lg = T.RADIUS["sm"], T.RADIUS["md"], T.RADIUS["lg"]
    mono = T.FONT_MONO
    ctl = T.SIZE["control_h"]
    st_rules = []
    for sev in ("ok", "warn", "fail", "info"):
        f, t = c[sev], c[f"{sev}_text"]
        st_rules.append(f"""
QToolButton[role="chip"][status="{sev}"], QFrame[role="chip"][status="{sev}"] {{ background: {a(f, 0.13)};
    border-color: {a(f, 0.45)}; color: {t}; }}
QToolButton[role="chip"][status="{sev}"]:hover {{ background: {a(f, 0.22)}; }}
QFrame[role="banner"][status="{sev}"] {{ background: {a(f, 0.10)}; border-color: {a(f, 0.32)};
    border-left: 3px solid {f}; }}
QFrame[role="callout"][status="{sev}"] {{ background: {a(f, 0.08)}; border-color: {a(f, 0.30)}; }}
QFrame[role="stage"][status="{sev}"] {{ background: {a(f, 0.14)}; border-color: {a(f, 0.40)}; }}
QFrame[role="stage"][status="{sev}"] QLabel {{ color: {t}; }}
QFrame[role="tile"][status="{sev}"] {{ border-top: 2px solid {f}; }}
QLabel[role="value"][status="{sev}"] {{ color: {t}; }}""")
    return f"""
/* ---------- Q1: application shell ---------- */
QAbstractSpinBox[nobuttons="true"]::up-button, QAbstractSpinBox[nobuttons="true"]::down-button {{
    subcontrol-origin: content; width: 0px; border: none; }}
QWidget#AppRoot {{ background: {c['bg_app']}; }}
QFrame[role="workspace-host"] {{ background: {c['viewport_bottom']}; }}
QFrame[role="panel-head"] {{ background: {c['surface_1']}; border-bottom: 1px solid {c['border']}; }}
QFrame[role="actionbar"] {{ background: {c['surface_1']}; border-top: 1px solid {c['border']}; }}
QFrame[role="vsep"] {{ background: {c['border']}; min-width: 1px; max-width: 1px; border: none; }}
QLabel[role="wordmark"] {{ color: {c['text']}; font-size: 15px; font-weight: 700; letter-spacing: 0.3px; }}
QLabel[role="label"] {{ color: {c['text_2']}; font-weight: 500; }}
QLabel[role="value"] {{ font-family: "{mono}"; color: {c['text']}; font-size: 12px; }}
QLabel[role="kbd"] {{ font-family: "{mono}"; font-size: 11px; color: {c['text']}; background: {c['surface_3']};
    border: 1px solid {c['border_strong']}; border-bottom-width: 2px; border-radius: {r_sm}px; padding: 0px 5px; }}
QLabel[role="tag"][tag="preset"] {{ color: {c['text_muted']}; }}
QLabel[role="tag"][tag="default"] {{ color: {c['info_text']}; border-style: dashed; }}

/* header actions */
QToolButton[role="header"] {{ padding: 3px 8px; color: {c['text_2']}; border: 1px solid transparent;
    border-radius: {r_sm}px; font-weight: 500; }}
QToolButton[role="header"]:hover {{ background: {c['surface_3']}; color: {c['text']}; }}
QToolButton[role="header"]:pressed, QToolButton[role="header"]:checked {{ background: {c['surface_4']};
    color: {c['text']}; }}
QToolButton[role="header"]:disabled {{ color: {c['text_disabled']}; }}
QToolButton[role="header"][popupMode="1"] {{ padding-right: 18px; }}
QToolButton[role="header"]::menu-button {{ width: 16px; border-left: 1px solid {c['border']}; }}
QToolButton[role="header"]::menu-arrow {{ image: url("{glyph_dir(theme)}/down.svg"); width: 9px; height: 9px; }}
QToolButton[role="chip"], QFrame[role="chip"] {{ padding: 2px 8px; border-radius: {r_sm}px;
    border: 1px solid {c['border_strong']}; background: {c['surface_2']}; color: {c['text_2']}; font-weight: 600;
    font-size: 12px; }}
QFrame[role="chip"] {{ padding: 0px; }}
QFrame[role="chip"] QLabel {{ background: transparent; }}

/* status bar items */
QToolButton[role="sb"] {{ padding: 0px 6px; border: none; border-radius: 2px; color: {c['text_2']};
    font-family: "{mono}"; font-size: 12px; }}
QToolButton[role="sb"]:hover {{ background: {c['surface_3']}; color: {c['text']}; }}
QToolButton[role="sb"]:disabled {{ color: {c['text_muted']}; }}
QLabel[role="sb"] {{ font-family: "{mono}"; font-size: 12px; color: {c['text_2']}; padding: 0px 4px; }}
QLabel[role="sb-muted"] {{ font-size: 12px; color: {c['text_muted']}; padding: 0px 4px; }}

/* disclosure headers, links */
QToolButton[role="disclosure"] {{ border: none; padding: 6px 2px; color: {c['text_muted']}; font-size: 11px;
    font-weight: 600; letter-spacing: 0.6px; text-align: left; background: transparent; }}
QToolButton[role="disclosure"]:hover {{ color: {c['text']}; }}
QToolButton[role="link"], QPushButton[role="link"] {{ border: none; padding: 0px; color: {c['accent_text']};
    background: transparent; font-weight: 500; min-height: 0px; }}
QToolButton[role="link"]:hover, QPushButton[role="link"]:hover {{ color: {c['text']}; }}
QPushButton[role="link"]:disabled {{ color: {c['text_disabled']}; }}
QPushButton[size="lg"] {{ min-height: 34px; font-size: 14px; }}

/* inputs */
QLineEdit[role="number"] {{ font-family: "{mono}"; font-size: 12px; padding-left: 6px; }}
QLineEdit[role="number"][invalid="true"], QLineEdit[invalid="true"] {{ border: 1px solid {c['fail']}; }}
QLineEdit[role="search"] {{ padding-left: 2px; min-height: {ctl}px; }}

/* cards, banners, callouts, toasts, sheets */
QFrame[role="banner"] {{ background: {c['surface_2']}; border: 1px solid {c['border']}; border-left: 3px solid {c['info']};
    border-radius: {r_md}px; }}
QFrame[role="callout"] {{ background: {c['surface_2']}; border: 1px solid {c['border']}; border-radius: {r_md}px; }}
QFrame[role="stage"] {{ background: {c['surface_2']}; border: 1px solid {c['border']}; border-radius: {r_sm}px; }}
QFrame[role="stage"] QLabel {{ color: {c['text_muted']}; font-size: 11px; }}
QFrame[role="toast"] {{ background: {c['surface_3']}; border: 1px solid {c['border_strong']}; border-radius: {r_lg}px; }}
QFrame[role="sheet"] {{ background: {c['surface_1']}; border: 1px solid {c['border_strong']}; border-radius: {r_lg}px; }}
QFrame[role="sheet-head"] {{ background: transparent; border: none; border-bottom: 1px solid {c['border']}; }}
QFrame[role="sheet-foot"] {{ background: transparent; border: none; border-top: 1px solid {c['border']}; }}
QFrame[role="card"] QLabel, QFrame[role="tile"] QLabel, QFrame[role="banner"] QLabel, QFrame[role="toast"] QLabel,
QFrame[role="callout"] QLabel {{ background: transparent; }}
QFrame[role="thumb"] {{ background: {c['viewport_bottom']}; border: 1px solid {c['border']}; border-radius: {r_sm}px; }}

/* inspector tabs: a full-width bar */
QTabWidget#InspectorTabs::pane {{ border: none; border-top: 1px solid {c['border']}; }}
QTabWidget#InspectorTabs > QTabBar::tab {{ padding: 9px 12px 7px 12px; }}
QTabWidget#ExportTabs::pane {{ border: none; border-top: 1px solid {c['border']}; }}
QPlainTextEdit[role="log"] {{ font-family: "{mono}"; font-size: 11px; color: {c['text_2']}; background: {c['surface_0']};
    border: 1px solid {c['border']}; }}
QTableView[dense="true"] {{ font-size: 12px; }}
""" + "".join(st_rules)



def v10_qss(theme: str = T.DEFAULT_THEME) -> str:
    """module v1.0 rules: the "Why" dropdowns (heading, key-value rows, bullets, the muted Basis block), the layer
    chips, the optimize prompt, the print-playback bar and the candidate cards."""
    c = dict(T.palette(theme))
    a = alpha
    r_sm, r_md = T.RADIUS["sm"], T.RADIUS["md"]
    mono = T.FONT_MONO
    chips = []
    for sev in ("ok", "warn", "fail", "info"):
        f, t = c[sev], c[f"{sev}_text"]
        chips.append(f"""
QToolButton[role="layerchip"][status="{sev}"] {{ background: {a(f, 0.12)}; border: 1px solid {a(f, 0.42)}; color: {t}; }}
QToolButton[role="layerchip"][status="{sev}"]:hover {{ background: {a(f, 0.22)}; }}
QFrame[role="prompt"][status="{sev}"] {{ background: {a(f, 0.07)}; border: 1px solid {a(f, 0.30)}; }}""")
    return f"""
/* ---------- B1 v1.0: dropdowns, chips, prompt, playback, candidates ---------- */
QFrame[role="why"] {{ background: transparent; border: none; }}
QFrame[role="why-head"] {{ background: transparent; border: none; border-radius: {r_sm}px; }}
QFrame[role="why-head"]:hover {{ background: {c['surface_3']}; }}
QFrame[role="why-head"]:focus {{ border: 1px solid {c['focus']}; }}
QLabel[role="why-title"] {{ color: {c['accent_text']}; font-size: 12px; font-weight: 600; }}
QFrame[role="why-body"] {{ background: {c['surface_1']}; border: 1px solid {c['border']}; border-radius: {r_md}px; }}
QLabel[role="why-heading"] {{ color: {c['text']}; font-size: 13px; font-weight: 600; }}
QLabel[role="kv-key"] {{ color: {c['text_muted']}; font-size: 12px; }}
QLabel[role="kv-val"] {{ font-family: "{mono}"; color: {c['text']}; font-size: 12px; }}
QLabel[role="bullet"] {{ color: {c['text_2']}; font-size: 12px; }}
QFrame[role="basis"] {{ background: {c['surface_0']}; border: none; border-left: 2px solid {c['border_strong']};
    border-radius: 0px; }}
QLabel[role="basis-head"] {{ color: {c['text_muted']}; font-size: 10px; font-weight: 600; letter-spacing: 0.6px; }}
QLabel[role="basis"] {{ color: {c['text_muted']}; font-size: 11px; }}
QLabel[role="sentence"] {{ color: {c['text']}; font-size: 13px; }}
QToolButton[role="layerchip"] {{ padding: 2px 8px; border-radius: {r_sm}px; font-family: "{mono}"; font-size: 12px;
    font-weight: 600; }}
QFrame[role="prompt"] {{ border-radius: {r_md}px; }}
QFrame[dense="true"] QToolButton[role="segment"] {{ padding: 3px 3px; }}
QFrame[role="printbar"] {{ background: {c['surface_1']}; border: 1px solid {c['border']}; border-radius: {r_md}px; }}
QLabel[role="covchip"] {{ font-family: "{mono}"; font-size: 12px; color: {c['text']}; background: {c['surface_1']};
    border: 1px solid {c['border_strong']}; border-radius: {r_sm}px; padding: 2px 8px; }}
QLabel[role="covchip"][status="ok"] {{ color: {c['ok_text']}; border-color: {a(c['ok'], 0.6)}; }}
QLabel[role="covchip"][status="warn"] {{ color: {c['warn_text']}; border-color: {a(c['warn'], 0.6)}; }}
QLabel[role="covchip"][status="info"] {{ color: {c['text_muted']}; }}
QFrame[role="cand"] {{ background: {c['surface_2']}; border: 1px solid {c['border']}; border-radius: {r_md}px; }}
QFrame[role="cand"][best="true"] {{ border: 1px solid {a(c['ok'], 0.7)}; }}
QLabel[role="score"] {{ color: {c['text']}; font-size: 12px; }}
QFrame[role="popover"] {{ background: {c['surface_3']}; border: 1px solid {c['border_strong']}; border-radius: {r_md}px; }}
""" + "".join(chips)


class _NoGC:
    """Python's cycle collector paused while Qt walks every widget (setFont / setPalette / setStyleSheet).

    QA #19: a collection that runs inside Qt's repolish loop (from any Python callback it triggers — an event filter,
    a changeEvent) can delete a Python-owned widget that loop still holds → SIGSEGV (seen under Xvfb after several
    windows in one process).  Collected first, then paused for the walk."""

    def __enter__(self):
        import gc
        self._was = gc.isenabled()
        gc.collect()
        gc.disable()
        return self

    def __exit__(self, *exc):
        import gc
        if self._was:
            gc.enable()
        return False


def apply(app, theme: str = T.DEFAULT_THEME) -> None:
    """Fonts + palette + stylesheet on a QApplication (idempotent; call again to switch themes)."""
    with _NoGC():
        _apply(app, theme)


def _apply(app, theme: str) -> None:
    from PySide6.QtGui import QColor, QPalette
    T.palette(theme)                                  # raises on an unknown theme before anything changes
    _CURRENT["theme"] = theme
    if not _CURRENT.get("fonts"):
        T.register_fonts()
        _CURRENT["fonts"] = True
    app.setFont(T.qfont("body"))
    p = T.palette(theme)
    pal = QPalette()
    roles = {QPalette.ColorRole.Window: p["bg_app"], QPalette.ColorRole.WindowText: p["text_2"],
             QPalette.ColorRole.Base: p["surface_2"], QPalette.ColorRole.AlternateBase: p["surface_1"],
             QPalette.ColorRole.Text: p["text"], QPalette.ColorRole.Button: p["surface_3"],
             QPalette.ColorRole.ButtonText: p["text"], QPalette.ColorRole.Highlight: p["accent"],
             QPalette.ColorRole.HighlightedText: p["on_accent"], QPalette.ColorRole.ToolTipBase: p["surface_3"],
             QPalette.ColorRole.ToolTipText: p["text"], QPalette.ColorRole.PlaceholderText: p["text_muted"],
             QPalette.ColorRole.Link: p["accent_text"]}
    for role, hx in roles.items():
        pal.setColor(role, QColor(hx[:7]))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(p["text_disabled"]))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(p["text_disabled"]))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor(p["text_disabled"]))
    app.setPalette(pal)
    _SpinBoxNoButtons.install(app)
    sheet = qss(theme)
    if app.styleSheet() != sheet:                     # re-applying the same sheet re-polishes every widget
        app.setStyleSheet(sheet)
