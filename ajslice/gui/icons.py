"""
ajslice.gui.icons — the application's icon set as tinted QIcons (v0.8; FROZEN CONTRACT — builders use, the parent adds).

The SVGs in icons/ are Lucide (lucide-static 0.460.0, ISC licence — icons/LICENSE_lucide.txt): one stroke style
(24-px grid, 2-px stroke, round caps) so every icon belongs to the same family.  `icon(name, role)` recolours the
stroke (`currentColor`) with a token colour and renders crisp pixmaps for the normal / disabled / active states.

Use:    from ajslice.gui.icons import icon, available
        QToolButton.setIcon(icon("scan", "text_2"))          # role = a key of tokens.palette(theme)
        icon("circle-x", color="#EF3A47")                     # or an explicit colour
Need an icon that is not in icons/?  Ask the parent (do not add files to icons/ yourself) — `available()` lists them.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

from . import tokens as T


def available() -> list[str]:
    """Names of the bundled icons (file stems)."""
    return sorted(p.stem for p in T.ICON_DIR.glob("*.svg"))


@lru_cache(maxsize=None)
def svg_text(name: str) -> str:
    p = T.ICON_DIR / f"{name}.svg"
    if not p.exists():
        raise KeyError(f"no icon {name!r} in {T.ICON_DIR} (available: {', '.join(available())})")
    return p.read_text(encoding="utf-8")


def _tinted(name: str, color: str, stroke: Optional[float] = None) -> bytes:
    s = svg_text(name).replace("currentColor", color[:7])
    if stroke is not None:
        s = s.replace('stroke-width="2"', f'stroke-width="{stroke:g}"')
    return s.encode("utf-8")


def pixmap(name: str, size: int = T.SIZE["icon"], color: str = "#FFFFFF", *, stroke: Optional[float] = None,
           device_pixel_ratio: float = 1.0):
    """A QPixmap of the icon in `color`, `size` logical px (rendered at the device pixel ratio)."""
    from PySide6.QtCore import QByteArray, QRectF, Qt
    from PySide6.QtGui import QPainter, QPixmap
    from PySide6.QtSvg import QSvgRenderer
    px = max(1, int(round(size * device_pixel_ratio)))
    pm = QPixmap(px, px)
    pm.fill(Qt.GlobalColor.transparent)
    r = QSvgRenderer(QByteArray(_tinted(name, color, stroke)))
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    r.render(p, QRectF(0, 0, px, px))
    p.end()
    pm.setDevicePixelRatio(device_pixel_ratio)
    return pm


def icon(name: str, role: str = "text_2", *, theme: str = T.DEFAULT_THEME, color: Optional[str] = None,
         active_role: str = "text", disabled_role: str = "text_disabled", stroke: Optional[float] = None,
         sizes: tuple = (16, 18, 20, 24, 32)):
    """A QIcon with Normal (`role`), Active / Selected (`active_role`) and Disabled (`disabled_role`) modes, tinted
    from the theme's palette (or `color` for every mode)."""
    from PySide6.QtGui import QGuiApplication, QIcon
    pal = T.palette(theme)
    dpr = 1.0
    app = QGuiApplication.instance()
    if app is not None:
        try:
            dpr = max(1.0, float(app.devicePixelRatio()))
        except Exception:
            dpr = 1.0
    ic = QIcon()
    modes = ((QIcon.Mode.Normal, color or pal[role]), (QIcon.Mode.Active, color or pal[active_role]),
             (QIcon.Mode.Selected, color or pal[active_role]), (QIcon.Mode.Disabled, pal[disabled_role]))
    for s in sizes:
        for mode, c in modes:
            ic.addPixmap(pixmap(name, s, c, stroke=stroke, device_pixel_ratio=dpr), mode)
    return ic
