"""
ajslice.gui.link_map — v1.3 (item 1): the LINK MAP of a Jointed design — a small top view of its parts as they print,
each link numbered where it is, and an arrow from each part printed apart to its place (the 1.2 "assembly map"
holdover; process rule: "way too much text again explaining joints").

`link_map_data(candidate)` is plain data (no Qt; the tests read it); `LinkMap` paints it.  Units: mm in the data,
µm in what the widget says.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Optional

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtWidgets import QWidget

from . import tokens as T

log = logging.getLogger(__name__)

#: the top view is drawn from every this-many-th layer (enough for a plan view; ours)
MAP_LAYER_STEP = 4
#: a part's outline is simplified by this share of the map's width before it is drawn (ours)
MAP_SIMPLIFY = 0.004
#: the kinds that move (drawn in the "ok" colour), the ones that do not ("warn"), as `joints.link_kind` names them
MOVING_KINDS = ("pin", "locked", "hooked", "pin hinge", "to assemble")      # v1.3.1: + the pin and hole


def _links(candidate) -> list:
    rep = next((r for r in (getattr(candidate, "ops", None) or []) if getattr(r, "op", "") == "articulate_chevron"),
               None)
    if rep is None:
        return []
    return [e for e in ((getattr(rep, "params", None) or {}).get("links") or []) if isinstance(e, dict)]


def link_map_data(candidate) -> Optional[dict]:
    """{"parts": [(body, polygon)], "links": [{"n", "xy", "kind", "line"}], "arrows": [{"part", "from", "to"}],
    "turn": [{"part", "xy"}], "bounds": (x0, y0, x1, y1)} — the parts' top views as printed (the candidate's own
    stack), each link's number where its joint is, and for every part printed apart an arrow from where it prints to
    its place; None for a design without links."""
    import shapely
    from ..optimize.joints import link_kind, link_lines
    links = _links(candidate)
    st = getattr(candidate, "stack", None)
    secs = list(getattr(st, "sections", None) or [])
    if not links or not secs:
        return None
    from . import design as D
    secs, owner, nb = D._body_index(candidate)                       # noqa: SLF001 (the pane's own cache)
    from ..optimize.stack import section_parts
    per: dict = {}
    ks = list(range(0, len(secs), MAP_LAYER_STEP))
    if len(secs) - 1 not in ks:
        ks.append(len(secs) - 1)
    for k in ks:
        if secs[k] is None or secs[k].is_empty:
            continue
        for i, p in enumerate(section_parts(secs[k])):
            per.setdefault(owner.get((k, i), 0), []).append(p)
    parts = []
    allg = []
    for b, ps in sorted(per.items()):
        u = shapely.union_all(ps)
        allg.append(u)
        parts.append((b, u))
    if not parts:
        return None
    x0, y0, x1, y1 = shapely.union_all(allg).bounds
    tol = MAP_SIMPLIFY * max(x1 - x0, y1 - y0, 1e-6)
    parts = [(b, shapely.simplify(u, tol, preserve_topology=True)) for b, u in parts]
    lines = {ln["link"]: ln for ln in link_lines(links)}
    out_links, arrows, turn = [], [], []
    for e in links:
        xy = e.get("xy_mm")
        n = e.get("link")
        if xy is not None:
            out_links.append({"n": n, "xy": (float(xy[0]), float(xy[1])), "kind": link_kind(e),
                              "line": (lines.get(n) or {}).get("line", "")})
        off = e.get("offset_mm") or [0.0, 0.0]
        if xy is not None and math.hypot(float(off[0]), float(off[1])) > 1e-9:
            # the joint is at xy when assembled; the part that moves prints `off` away from there
            arrows.append({"part": e.get("moved_part"), "from": (float(xy[0]) + float(off[0]),
                                                                 float(xy[1]) + float(off[1])),
                           "to": (float(xy[0]), float(xy[1])), "link": n})
        if e.get("flip") and xy is not None:
            turn.append({"part": e.get("moved_part"), "xy": (float(xy[0]) + float(off[0]), float(xy[1]) + float(off[1]))})
    for a in arrows + turn:                            # (the bounds hold every arrow's tail too)
        for key in ("from", "to", "xy"):
            if key in a:
                x0, y0 = min(x0, a[key][0]), min(y0, a[key][1])
                x1, y1 = max(x1, a[key][0]), max(y1, a[key][1])
    return {"parts": parts, "links": out_links, "arrows": arrows, "turn": turn, "bounds": (x0, y0, x1, y1),
            "n_parts": nb}


class LinkMap(QWidget):
    """The link map (module doc): parts in their body colours as they print, numbered link markers (the "ok" colour
    for a link that moves, "warn" for loose parts), arrows from parts printed apart to their place."""

    def __init__(self, candidate: Any = None, *, theme: str = T.DEFAULT_THEME, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.theme = theme
        self.data = None
        try:
            self.data = link_map_data(candidate) if candidate is not None else None
        except Exception:                              # the map only; never breaks the pane
            log.exception("link map")
        self.setMinimumHeight(170)
        self.setToolTip("Top view as it prints: each link numbered where its joint is; an arrow from a part printed "
                        "apart to its place.")

    def set_theme(self, theme: str) -> None:
        self.theme = theme
        self.update()

    def paintEvent(self, ev) -> None:
        from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
        from . import design as D
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pal = T.palette(self.theme)
        p.fillRect(self.rect(), QColor(pal["viewport_bottom"][:7]))
        d = self.data
        if not d:
            p.end()
            return
        x0, y0, x1, y1 = d["bounds"]
        pad = 14.0
        w, h = max(1.0, self.width() - 2 * pad), max(1.0, self.height() - 2 * pad)
        sc = min(w / max(x1 - x0, 1e-9), h / max(y1 - y0, 1e-9))
        ox, oy = pad + (w - sc * (x1 - x0)) / 2.0, pad + (h - sc * (y1 - y0)) / 2.0

        def pt(x, y):
            return QPointF(ox + (x - x0) * sc, oy + (y1 - y) * sc)
        nb = max([b for b, _g in d["parts"]] + [0]) + 1
        cols = D.body_colors(nb, self.theme)
        for b, g in d["parts"]:
            path = QPainterPath()
            for poly in getattr(g, "geoms", [g]):
                if poly.geom_type != "Polygon":
                    continue
                for ring in [poly.exterior, *poly.interiors]:
                    c = list(ring.coords)
                    if len(c) < 3:
                        continue
                    path.moveTo(pt(*c[0]))
                    for xy in c[1:]:
                        path.lineTo(pt(*xy))
                    path.closeSubpath()
            r, gg, bb, _a = (int(255 * v) for v in cols[max(0, b)])
            p.setPen(QPen(QColor(r, gg, bb), 1.0))
            p.setBrush(QColor(r, gg, bb, 120))
            p.drawPath(path)
        # arrows: from where a part prints to its place
        pen = QPen(QColor(pal["text_2"][:7]), 1.4)
        pen.setStyle(Qt.PenStyle.DashLine)
        for a in d["arrows"]:
            s_, t_ = pt(*a["from"]), pt(*a["to"])
            p.setPen(pen)
            p.drawLine(s_, t_)
            ang = math.atan2(t_.y() - s_.y(), t_.x() - s_.x())
            solid = QPen(QColor(pal["text_2"][:7]), 1.4)
            p.setPen(solid)
            for da in (2.6, -2.6):
                p.drawLine(t_, QPointF(t_.x() + 7.0 * math.cos(ang + da), t_.y() + 7.0 * math.sin(ang + da)))
        f = QFont(p.font())
        f.setPointSizeF(max(7.0, f.pointSizeF() * 0.85))
        f.setBold(True)
        p.setFont(f)
        for t in d["turn"]:
            q = pt(*t["xy"])
            p.setPen(QColor(pal["text"][:7]))
            p.drawText(QRectF(q.x() - 40, q.y() + 8, 80, 14), Qt.AlignmentFlag.AlignCenter, "turn over")
        for ln in d["links"]:
            q = pt(*ln["xy"])
            col = pal["ok"] if ln["kind"] in MOVING_KINDS else pal["warn"]
            p.setPen(QPen(QColor(pal["text"][:7]), 1.0))
            p.setBrush(QColor(col[:7]))
            p.drawEllipse(q, 8.0, 8.0)
            p.setPen(QColor(pal["bg_app"][:7]))
            p.drawText(QRectF(q.x() - 8, q.y() - 8, 16, 16), Qt.AlignmentFlag.AlignCenter, str(ln["n"]))
        p.end()


__all__ = ["LinkMap", "link_map_data"]
