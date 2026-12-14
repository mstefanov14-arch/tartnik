"""
ajslice.gui.tokens — the design tokens of the desktop application (v0.8; FROZEN CONTRACT — builders read, the parent
edits).  Every colour, size, radius and font the GUI draws comes from here; no widget hard-codes a hex value.

Direction (process rule, docs/GUI_BRIEF_2026-10-30.md §3, merged with docs/UI_DESIGN_BRIEF.md v2): a dark
graphite engineering interface — neutral grey surfaces and hairline separators, off-white text, ONE accent
(Carnegie Red, CMU) for the primary action and active states only, and the CMU Tartan status colours reserved for
technical meaning (ok / warn / fail).  A coherent light theme with the same roles.  Fonts: Open Sans (CMU's
primary typeface) for the interface, Source Code Pro for numbers, units and coordinates (tabular by design).

Status is always icon + word + colour (never colour alone): ✓ OK green · ▲ WARN gold · ✕ FAIL red · ● INFO grey.
Text colours meet WCAG 2.2 AA (≥ 4.5 : 1) on the surfaces they sit on; tests/test_gui_tokens.py checks every pair
listed in TEXT_PAIRS for both themes.

Inputs: none (constants).  Outputs: dicts / helpers; `register_fonts()` loads the bundled TTFs into Qt.
Sources: CMU brand colours (brand.cmu.edu, read 2026-10-26: Carnegie Red #C41230, Iron Gray #6D6E71, Steel Gray
#E0E0E0, Tartan Green Thread #009647, Gold Thread #FDB515, Scots Rose #EF3A47); graphite surfaces and text tints are
ours.  Fonts: fonts/OFL_OpenSans.txt, fonts/OFL_SourceCodePro.txt (SIL OFL 1.1).  Icons: icons/LICENSE_lucide.txt.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
FONT_DIR = HERE / "fonts"
ICON_DIR = HERE / "icons"

# --------------------------------------------------------------------------- #
# colour roles — the same keys in both themes
# --------------------------------------------------------------------------- #
DARK: dict[str, str] = {
    # surfaces, back to front
    "bg_app": "#0F1012",          # window background behind the panels
    "viewport_top": "#17191C",    # 3D / 2D workspace background: a very subtle vertical fade (top → bottom)
    "viewport_bottom": "#0C0D0F",
    "surface_0": "#141518",       # header bar, status bar, tool rails
    "surface_1": "#18191D",       # side panels
    "surface_2": "#1F2125",       # cards, group headers, input fields
    "surface_3": "#26282D",       # hover
    "surface_4": "#2E3036",       # pressed, selected rows
    "border": "#2A2C31",          # hairline separators (1 px)
    "border_strong": "#3B3E44",   # input / control outlines
    "scrim": "#000000B3",         # behind a modal sheet (8-digit = alpha)
    # text
    "text": "#EDEEF0",            # headings, values
    "text_2": "#C4C6CB",          # body text
    # v1.4 (R30, 2026-11-08): captions and disabled text one step up (muted 5.4 → 6.3 : 1 on surface_2; disabled
    # 2.6 → 3.7 : 1 — readable, still clearly greyed)
    "text_muted": "#9DA2AC",      # labels, units, captions
    "text_disabled": "#72767E",
    # the one accent (primary action, active state, selection, the layer slider)
    "accent": "#C41230",          # Carnegie Red — fills (buttons, active tab bar, slider groove fill)
    "accent_hover": "#D52241",
    "accent_pressed": "#A30F28",
    "accent_text": "#FF6B80",     # accent used AS text / thin lines on dark surfaces (≥ 4.5 : 1, ours)
    "on_accent": "#FFFFFF",
    "focus": "#FF6B80",           # focus ring (2 px)
    "selection_bg": "#C4123040",  # selected text / table rows (accent at 25 %)
    # status (technical meaning only) — fill = icon / bar / cell; text = words on surface_1 / surface_2
    "ok": "#009647", "ok_text": "#2DB36A",
    "warn": "#FDB515", "warn_text": "#FDB515",
    "fail": "#EF3A47", "fail_text": "#F5606B",
    "info": "#7C818B", "info_text": "#9095A0",
    # data colours (viewports)
    "deposit": "#A7ADB6",         # printable deposits below the current layer (lower = darker, by the view)
    "deposit_low": "#4A4F57",
    "layer_current": "#FFFFFF",   # layer k
    "layer_below": "#7C818B",     # layer k − 1 in the 2D view (dashed)
    "dropped": "#6B7079",         # contours the min-trace filter removed (grey, dashed)
    "ghost": "#6E8CB0",           # the scaled STL behind the build-up (drawn translucent)
    "mesh": "#9BA3AE",            # the model as loaded
    "mesh_edge": "#3B3E44",
    "overhang": "#EF3A47",        # faces below the critical angle (= fail)
    "travel": "#5B8DEF",          # travel moves / print order overlay (blue: not a status colour)
    "plate": "#1A1C20",           # build plate fill
    "grid_minor": "#24262B",
    "grid_major": "#33363C",
    "axis_x": "#D9665B", "axis_y": "#6BBF73", "axis_z": "#5B8DEF",
    "measure": "#FFD166",         # the ruler tool's line and label
}

LIGHT: dict[str, str] = {
    "bg_app": "#ECEEF1",
    "viewport_top": "#FBFBFC",
    "viewport_bottom": "#E6E8EC",
    "surface_0": "#F7F8FA",
    "surface_1": "#FFFFFF",
    "surface_2": "#F2F3F5",
    "surface_3": "#E9EBEE",
    "surface_4": "#DEE1E5",
    "border": "#DCDFE3",
    "border_strong": "#BFC4CA",
    "scrim": "#0000004D",
    "text": "#14161A",
    "text_2": "#3A3E45",
    "text_muted": "#575D66",      # v1.4 (R30): one step up (5.3 → 6.0 : 1 on surface_2)
    "text_disabled": "#8C929A",   # v1.4 (R30): 2.2 → 2.8 : 1 on surface_2
    "accent": "#C41230",
    "accent_hover": "#AE0F2A",
    "accent_pressed": "#940C23",
    "accent_text": "#B0102B",
    "on_accent": "#FFFFFF",
    "focus": "#C41230",
    "selection_bg": "#C4123029",
    "ok": "#007839", "ok_text": "#006B33",
    "warn": "#FDB515", "warn_text": "#7A5608",
    "fail": "#D72A38", "fail_text": "#B3122A",
    "info": "#6D6E71", "info_text": "#5F656E",
    "deposit": "#5D636C",
    "deposit_low": "#B9BEC5",
    "layer_current": "#000000",
    "layer_below": "#8A9099",
    "dropped": "#9AA0A8",
    "ghost": "#5C7EA8",
    "mesh": "#8E97A3",
    "mesh_edge": "#C2C7CD",
    "overhang": "#D72A38",
    "travel": "#2F6FE0",
    "plate": "#E3E6EA",
    "grid_minor": "#D5D9DE",
    "grid_major": "#BEC3CA",
    "axis_x": "#C2410C", "axis_y": "#15803D", "axis_z": "#1D4ED8",
    "measure": "#B7791F",
}

THEMES = {"dark": DARK, "light": LIGHT}
DEFAULT_THEME = "dark"

#: (text role, background role) pairs that must reach 4.5 : 1 in both themes (tests/test_gui_tokens.py)
TEXT_PAIRS = [(t, b) for t in ("text", "text_2", "text_muted", "accent_text", "ok_text", "warn_text", "fail_text",
                               "info_text") for b in ("surface_1", "surface_2")] + [
    ("on_accent", "accent"), ("text", "surface_0"), ("text_muted", "surface_0")]

# --------------------------------------------------------------------------- #
# status — always icon + word + colour
# --------------------------------------------------------------------------- #
STATUS = {
    #        word     icon (icons/*.svg)  fill role  text role
    "ok":   ("OK",    "circle-check",     "ok",      "ok_text"),
    "warn": ("WARN",  "triangle-alert",   "warn",    "warn_text"),
    "fail": ("FAIL",  "circle-x",         "fail",    "fail_text"),
    "info": ("INFO",  "info",             "info",    "info_text"),
}
STATUS_GLYPH = {"ok": "✓", "warn": "▲", "fail": "✕", "info": "●"}   # for plain-text places (tooltips, logs)

# --------------------------------------------------------------------------- #
# typography — pixel sizes (Qt: QFont.setPixelSize), 96-dpi logical pixels
# --------------------------------------------------------------------------- #
FONT_UI = "Open Sans"
FONT_MONO = "Source Code Pro"
FONT_FILES = ("OpenSans_400Regular.ttf", "OpenSans_500Medium.ttf", "OpenSans_600SemiBold.ttf",
              "OpenSans_700Bold.ttf", "SourceCodePro_400Regular.ttf", "SourceCodePro_500Medium.ttf",
              "SourceCodePro_600SemiBold.ttf")
TYPE = {
    #  role:        (family, px, weight, letter-spacing px, uppercase)
    "overline":     (FONT_UI, 11, 600, 0.6, True),     # panel section headings ("PROCESS", "RULES")
    "caption":      (FONT_UI, 11, 400, 0.0, False),    # units, hints, provenance tags
    "small":        (FONT_UI, 12, 400, 0.0, False),    # secondary text, table body
    "body":         (FONT_UI, 13, 400, 0.0, False),    # default
    "label":        (FONT_UI, 13, 500, 0.0, False),    # parameter labels, buttons
    "title":        (FONT_UI, 14, 600, 0.0, False),    # panel / card titles
    "heading":      (FONT_UI, 17, 600, 0.0, False),    # verdict line, dialog titles
    "display":      (FONT_UI, 22, 600, 0.0, False),    # big numbers in tiles
    "numeric":      (FONT_MONO, 13, 500, 0.0, False),  # values, coordinates, counts, times
    "numeric_s":    (FONT_MONO, 12, 400, 0.0, False),  # tables, status bar
    "code":         (FONT_MONO, 12, 400, 0.0, False),  # logs, file names, flag codes
}

# --------------------------------------------------------------------------- #
# spacing, radii, borders, elevation, sizes, motion
# --------------------------------------------------------------------------- #
SPACE = {"xxs": 2, "xs": 4, "sm": 8, "md": 12, "lg": 16, "xl": 24, "xxl": 32}     # 4-px grid
RADIUS = {"sm": 3, "md": 5, "lg": 8}          # inputs & buttons · cards & panels · dialogs & popovers (restrained)
BORDER_PX = 1
FOCUS_PX = 2
ELEVATION = {                                  # (blur px, y offset px, shadow alpha 0–255) — popovers, dialogs only
    "e1": (16, 4, 115),
    "e2": (32, 12, 140),
}
SIZE = {
    "header_h": 44, "statusbar_h": 26, "rail_w": 48,                    # chrome
    "left_w": 320, "left_min": 272, "left_max": 460,                    # settings panel
    "right_w": 360, "right_min": 300, "right_max": 520,                 # inspector
    "control_h": 26, "button_h": 28, "toolbar_btn": 28, "icon": 16, "icon_toolbar": 18,
    "row_h": 26, "tile_h": 64, "strip_h": 14, "slider_h": 22,
    "min_window_w": 1180, "min_window_h": 720,
}
MOTION_MS = {"fast": 90, "normal": 140}       # hover / expand; no decorative animation


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def palette(theme: str = DEFAULT_THEME) -> dict[str, str]:
    """The colour roles of a theme ('dark' or 'light')."""
    try:
        return THEMES[theme]
    except KeyError:
        raise ValueError(f"theme must be one of {sorted(THEMES)} (got {theme!r})") from None


def rgba(hex_color: str) -> tuple[int, int, int, int]:
    """'#RRGGBB' or '#RRGGBBAA' → (r, g, b, a) 0–255."""
    h = hex_color.lstrip("#")
    if len(h) not in (6, 8):
        raise ValueError(f"not a hex colour: {hex_color!r}")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    a = int(h[6:8], 16) if len(h) == 8 else 255
    return r, g, b, a


def rgbaf(hex_color: str, alpha: Optional[float] = None) -> tuple[float, float, float, float]:
    """Floats 0–1 (OpenGL / pyqtgraph); `alpha` overrides the colour's own alpha."""
    r, g, b, a = rgba(hex_color)
    return r / 255.0, g / 255.0, b / 255.0, (a / 255.0 if alpha is None else float(alpha))


def _lum(hex_color: str) -> float:
    def ch(c: int) -> float:
        c = c / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b, _ = rgba(hex_color)
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def contrast(fg: str, bg: str) -> float:
    """WCAG 2.x contrast ratio of two opaque colours."""
    a, b = _lum(fg), _lum(bg)
    hi, lo = max(a, b), min(a, b)
    return (hi + 0.05) / (lo + 0.05)


def status_parts(sev: str, theme: str = DEFAULT_THEME) -> dict[str, str]:
    """{'word', 'icon', 'fill', 'text', 'glyph'} for a severity ('ok' | 'warn' | 'fail' | 'info'; case-insensitive)."""
    s = str(sev).lower()
    if s not in STATUS:
        s = "info"
    word, icon, fill, text = STATUS[s]
    p = palette(theme)
    return {"word": word, "icon": icon, "fill": p[fill], "text": p[text], "glyph": STATUS_GLYPH[s]}


def register_fonts() -> list[str]:
    """Load the bundled TTFs into Qt's font database (needs a QGuiApplication).  Returns the families loaded; a
    missing file is skipped (Qt then falls back to the system UI font)."""
    from PySide6.QtGui import QFontDatabase
    fams: list[str] = []
    for name in FONT_FILES:
        p = FONT_DIR / name
        if not p.exists():
            continue
        fid = QFontDatabase.addApplicationFont(str(p))
        if fid >= 0:
            fams += [f for f in QFontDatabase.applicationFontFamilies(fid) if f not in fams]
    return fams


def qfont(role: str = "body"):
    """A QFont for a TYPE role (needs Qt)."""
    from PySide6.QtGui import QFont
    fam, px, weight, spacing, upper = TYPE[role]
    f = QFont(fam)
    f.setPixelSize(px)
    f.setWeight(QFont.Weight(weight))
    if spacing:
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spacing)
    if upper:
        f.setCapitalization(QFont.Capitalization.AllUppercase)
    if fam == FONT_MONO:
        f.setStyleHint(QFont.StyleHint.Monospace)
    return f
