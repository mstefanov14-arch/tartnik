"""
ajslice.gui.echem_inset — where the Echem tab's diffusion map is measured, in 3D (Tartnik 1.9, row E1): a small view of
the whole part with a translucent plane at the map's cut.  The plane follows the map's axis (X / Y) and its position
slider at once; the camera stays where the user turned it.

The data (no Qt in its functions; testable without a display):

* `plane_quad(layers, axis, frac)` — the cut's plane in the part's frame (µm; x and y as the plan, z from the bottom of
  layer 0 — the build view's frame).  Its position is `diffusion.cut_position` (the number the map's label reads);
  its corners span the footprint along the cut and the part's height, reaching `PLANE_MARGIN` of the span past the part
  at each side and above it so the plane reads as a plane.  `axis="x"` is the plane y = const, `axis="y"` x = const.
* `part_inset(design, layers, mesh)` — the whole part as unindexed triangles (three vertices each): an STL design's
  mesh as the build view's ghost shows it (`preview.buildup._ghost`: the mesh that was sliced, decimated by vertex
  clustering to `INSET_MAX_FACES` faces), else the plan's printed layers as the build view's solid
  (`buildup_solid.build_solid`, at most `INSET_MAX_VERTICES` vertices: every s-th layer's footprint above that), else
  (a design that is no plan, e.g. an optimizer stack) the footprint stood up to the design's height.

The view (`PlaneInset`): the workspace's 3D widget (`view3d.gl_view_class`, its mesh and line items) with the part
opaque and lit, the plane translucent, its outline drawn on top.  Without OpenGL the part is shown from above (its
footprint) with the cut as a line across it.  Display only: nothing here changes a number the tab reports.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import tokens as T
from .widgets import label

log = logging.getLogger(__name__)

#: faces of an STL design's mesh in the inset (display only; vertex clustering, as the build view's ghost) — ours
#: [ASSUMED]
INSET_MAX_FACES = 20_000
#: vertices of a plan's solid in the inset; above it every s-th layer's footprint stands for s layers (display budget,
#: ours [ASSUMED]; the build view's solid allows 3,000,000)
INSET_MAX_VERTICES = 200_000
#: the plane reaches this share of the part's span past the part at each side and above it (display only, ours
#: [ASSUMED])
PLANE_MARGIN = 0.08
#: opacity of the plane (display only, ours [ASSUMED])
PLANE_ALPHA = 0.38
#: the inset's width on the map card, px (display only, ours [ASSUMED])
INSET_WIDTH_PX = 280

KIND_WORDS = {"mesh": "The model as sliced", "solid": "The printed layers", "footprint": "The footprint, full height"}


# --------------------------------------------------------------------------- #
# the data (Qt-free)
# --------------------------------------------------------------------------- #
@dataclass
class InsetData:
    """The whole part for the inset: unindexed triangles in µm (the build view's frame)."""
    kind: str                       # "mesh" | "solid" | "footprint"
    pos: np.ndarray                 # (V, 3) float32 µm, three vertices per triangle
    nrm: np.ndarray                 # (V, 3) float32 unit normals
    lo: np.ndarray                  # (3,) µm: the part's bounds
    hi: np.ndarray                  # (3,) µm
    outline: list = field(default_factory=list)     # the footprint's rings, (M, 2) µm each (the top view)
    note: str = ""                  # what the triangles stand for (decimation, layer stride)
    n_faces_full: int = 0           # faces (mesh) or footprint parts (solid) the triangles stand for

    @property
    def n_triangles(self) -> int:
        return int(len(self.pos) // 3)

    def caption(self, gl: bool = True) -> str:
        """One line under the inset: what is drawn (in 3D, or from above without OpenGL)."""
        if gl:
            return f"{KIND_WORDS.get(self.kind, 'The part')} · plane: the map's cut"
        return "Footprint from above · line: the map's cut"


def _span(fp: Any, axis: str) -> tuple[float, float, float, float]:
    """(u_min, u_max, v_min, v_max) mm of the footprint: u along the cut, v across it (as `diffusion._span`)."""
    x0, y0, x1, y1 = fp.bounds
    return (x0, x1, y0, y1) if axis == "x" else (y0, y1, x0, x1)


def plane_quad(layers: dict, axis: str = "x", frac: float = 0.5, *, z_top_um: Optional[float] = None,
               margin: float = PLANE_MARGIN) -> dict:
    """The cut's plane (module notes): {"axis", "frac", "pos_um" (the constant coordinate), "normal" ("y" for axis x,
    "x" for axis y), "corners" (4, 3) µm (bottom-left, bottom-right, top-right, top-left along the cut), "u_um" (the
    footprint's span along the cut), "z_um" (0, the part's top), "line" (2, 2) µm — the cut seen from above}."""
    from ..echem import diffusion as EDF
    if axis not in ("x", "y"):
        raise ValueError(f"axis must be 'x' or 'y' (got {axis!r})")
    fp = layers.get("footprint")
    if fp is None or getattr(fp, "is_empty", True):
        raise ValueError("the design has no footprint (nothing is printed)")
    pos = float(EDF.cut_position(layers, axis, frac)) * 1000.0
    u0, u1, v0, v1 = (float(t) * 1000.0 for t in _span(fp, axis))
    z = np.asarray(layers.get("z_um", [0.0]), dtype=float)
    top = float(z[-1] - z[0]) if len(z) else 0.0
    if z_top_um is not None:
        top = max(top, float(z_top_um))
    span = max(u1 - u0, v1 - v0, top, 1e-3)
    m = float(margin) * span
    ua, ub, zt = u0 - m, u1 + m, top + m
    if axis == "x":                                 # the plane y = pos, x across the map
        corners = [[ua, pos, 0.0], [ub, pos, 0.0], [ub, pos, zt], [ua, pos, zt]]
        line = [[ua, pos], [ub, pos]]
    else:                                           # the plane x = pos, y across the map
        corners = [[pos, ua, 0.0], [pos, ub, 0.0], [pos, ub, zt], [pos, ua, zt]]
        line = [[pos, ua], [pos, ub]]
    return {"axis": axis, "frac": float(frac), "pos_um": pos, "normal": "y" if axis == "x" else "x",
            "corners": np.asarray(corners, dtype=float), "u_um": (u0, u1), "z_um": (0.0, top),
            "line": np.asarray(line, dtype=float)}


def plane_triangles(plane: dict) -> tuple[np.ndarray, np.ndarray]:
    """The plane as two triangles: (positions (6, 3), normals (6, 3)) float32."""
    c = np.asarray(plane["corners"], dtype=np.float32)
    pos = c[[0, 1, 2, 0, 2, 3]]
    n = np.array([0.0, 1.0, 0.0] if plane.get("normal") == "y" else [1.0, 0.0, 0.0], dtype=np.float32)
    return pos, np.repeat(n[None, :], 6, axis=0)


def plane_outline(plane: dict) -> np.ndarray:
    """The plane's edge as line segments (8, 3) float32 (GL_LINES pairs)."""
    c = np.asarray(plane["corners"], dtype=np.float32)
    return c[[0, 1, 1, 2, 2, 3, 3, 0]]


def footprint_rings(fp: Any) -> list:
    """The footprint's rings (exteriors and holes) in µm, each (M, 2)."""
    import shapely
    if fp is None or getattr(fp, "is_empty", True):
        return []
    rings = shapely.get_rings(shapely.get_parts(fp))
    return [np.asarray(shapely.get_coordinates(r), dtype=float) * 1000.0 for r in np.atleast_1d(rings)]


def _plan_of(design: Any) -> Any:
    """The plan behind a design (`electrode._sections`' reading): a Candidate's result plan, a SliceResult's plan, the
    plan itself; None for an optimizer stack (no plan)."""
    if design is None:
        return None
    if hasattr(design, "stack") and hasattr(design, "ops"):
        res = getattr(design, "result", None)
        return getattr(res, "plan", None)
    if hasattr(design, "plan") and hasattr(design, "summary") and not hasattr(design, "sections"):
        return design.plan
    if hasattr(design, "sections") and hasattr(design, "z_mm"):
        return None
    if hasattr(design, "columns") and hasattr(design, "paths") and hasattr(design, "profile"):
        return design
    return None


def _from_mesh(plan: Any, mesh: Any, max_faces: int) -> Optional[InsetData]:
    """An STL design's mesh in the build view's frame (`preview.buildup._ghost`; without a plan: z from the mesh's
    lowest point)."""
    from ..preview.buildup import _ghost
    from .viewdata import shading_normals
    g = None
    if plan is not None and getattr(plan, "layers", None) is not None and getattr(plan, "profile", None) is not None:
        g = _ghost(plan, mesh, max_faces)
        if g is None:
            return None
        v = np.column_stack([g["x"], g["y"], g["z"]]).astype(np.float64)
        f = np.column_stack([g["i"], g["j"], g["k"]]).astype(np.int64)
        n_full = int(g["n_faces_full"])
    else:
        from ..preview.mesh3d import cluster_decimate
        try:
            v0 = np.asarray(mesh.vertices, dtype=float)
            f0 = np.asarray(mesh.faces, dtype=np.int64)
        except Exception:                                   # noqa: BLE001 - not a mesh
            return None
        if v0.size == 0 or f0.size == 0:
            return None
        v, f, _m, _cell = cluster_decimate(v0, f0, None, max_faces)
        v = np.asarray(v, dtype=np.float64) * 1000.0
        v[:, 2] -= float(v0[:, 2].min()) * 1000.0
        f = np.asarray(f, dtype=np.int64)
        n_full = int(len(f0))
    if not len(f):
        return None
    _fn, corner = shading_normals(v, f)
    pos = np.ascontiguousarray(v[f].reshape(-1, 3), dtype=np.float32)
    nrm = np.ascontiguousarray(corner.reshape(-1, 3), dtype=np.float32)
    note = f"display {len(f):,} of {n_full:,} faces" if len(f) < n_full else ""
    return InsetData("mesh", pos, nrm, v.min(axis=0), v.max(axis=0), note=note, n_faces_full=n_full)


def _from_plan(plan: Any, budget: int, cancel_token: Any = None) -> Optional[InsetData]:
    """The plan's printed layers as the build view's solid (`buildup_solid.build_solid`)."""
    from .buildup_solid import build_solid
    sm = build_solid(plan, None, budget=int(budget), cancel_token=cancel_token)
    if sm.n_vertices == 0:
        return None
    pos = np.ascontiguousarray(sm.pos, dtype=np.float32)
    from .viewdata import ordinal
    note = f"every {ordinal(sm.stride)} layer shown" if sm.stride > 1 else ""
    return InsetData("solid", pos, np.ascontiguousarray(sm.nrm, dtype=np.float32), pos.min(axis=0).astype(float),
                     pos.max(axis=0).astype(float), note=note, n_faces_full=int(sm.n_parts_all))


def _from_footprint(fp: Any, top_um: float) -> Optional[InsetData]:
    """The footprint stood up from 0 to `top_um` (a design with no plan and no mesh)."""
    import shapely
    from .buildup_solid import _caps, _sides
    if fp is None or getattr(fp, "is_empty", True) or top_um <= 0:
        return None
    parts = shapely.get_parts(fp)
    parts = parts[shapely.get_type_id(parts) == 3]
    if not len(parts):
        return None
    polys = shapely.orient_polygons(shapely.transform(parts, lambda xy: xy * 1000.0), exterior_cw=False)
    z0 = np.zeros(len(polys))
    z1 = np.full(len(polys), float(top_um))
    Pc, Nc, _ = _caps(polys, z0, z1)
    Ps, Ns, _ = _sides(polys, z0, z1)
    pos = np.ascontiguousarray(np.concatenate([Pc, Ps]).reshape(-1, 3), dtype=np.float32)
    nrm = np.ascontiguousarray(np.concatenate([Nc, Ns]).reshape(-1, 3), dtype=np.float32)
    if not len(pos):
        return None
    return InsetData("footprint", pos, nrm, pos.min(axis=0).astype(float), pos.max(axis=0).astype(float),
                     n_faces_full=int(len(parts)))


def part_inset(design: Any, layers: dict, mesh: Any = None, *, max_faces: int = INSET_MAX_FACES,
               budget: int = INSET_MAX_VERTICES, cancel_token: Any = None) -> InsetData:
    """The whole part for the inset (module notes).  `mesh` (None = the design's own `.mesh`, if any): an STL design's
    model as sliced.  `cancel_token.is_set()` is looked at between the solid's layers."""
    fp = layers.get("footprint")
    z = np.asarray(layers.get("z_um", [0.0]), dtype=float)
    top = float(z[-1] - z[0]) if len(z) else 0.0
    plan = _plan_of(design)
    if mesh is None:
        mesh = getattr(design, "mesh", None)
    data = None
    if mesh is not None:
        data = _from_mesh(plan, mesh, int(max_faces))
    if data is None and plan is not None:
        data = _from_plan(plan, int(budget), cancel_token)
    if data is None:
        data = _from_footprint(fp, top)
    if data is None:
        raise ValueError("the design has nothing to draw")
    data.outline = footprint_rings(fp)
    return data


# --------------------------------------------------------------------------- #
# the view
# --------------------------------------------------------------------------- #
TIP = ("Where the diffusion map is measured: the whole part with the map's cut as a translucent plane. It moves with "
       "the Cut buttons and the slider. Drag to turn, wheel to zoom, double-click to fit.")
TIP_FLAT = ("Where the diffusion map is measured, seen from above: the part's footprint and the map's cut as a line. "
            "The 3D view needs OpenGL.")


class PlaneInset(QtWidgets.QFrame):
    """The inset (module notes): `set_part(InsetData | None)`, `set_plane(plane_quad(...) | None)`, `set_message(text)`.
    3D with OpenGL (made on first use), else the part from above."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None, *, gl: bool = False,
                 theme: str = T.DEFAULT_THEME) -> None:
        super().__init__(parent)
        self.setObjectName("echemInset")
        self.theme = theme
        self._gl_want = bool(gl)
        self.gl_view = None                     # the 3D widget, made on first use when OpenGL works
        self._items: dict = {}
        self.data: Optional[InsetData] = None
        self.plane: Optional[dict] = None
        self.fits = 0                           # times the camera was fitted to a part (tests: once per part)
        self.setFixedWidth(INSET_WIDTH_PX)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.stack = QtWidgets.QStackedWidget()
        self.stack.setMinimumHeight(240)
        import pyqtgraph as pg
        self.top = pg.PlotWidget()                                      # 0: the part from above (no OpenGL)
        self.top.setAspectLocked(True)
        self.top.hideButtons()
        self.top.setMenuEnabled(False)
        self.top.setLabel("bottom", "x (µm)")
        self.top.setLabel("left", "y (µm)")
        for ax in ("left", "bottom"):
            self.top.getAxis(ax).enableAutoSIPrefix(False)
        self.top_fill = QtWidgets.QGraphicsPathItem()
        self.top.addItem(self.top_fill)
        self.top_line = pg.PlotCurveItem()
        self.top_line.setZValue(10)
        self.top.addItem(self.top_line)
        self.stack.addWidget(self.top)
        self.msg = label("", "muted")                                   # 1: a message
        self.msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.msg.setWordWrap(True)
        self.stack.addWidget(self.msg)
        lay.addWidget(self.stack, 1)
        self.caption = label("", "caption")
        self.caption.setWordWrap(True)
        lay.addWidget(self.caption)
        self.setToolTip(TIP_FLAT)
        self.retheme(theme)
        self.set_message("")

    # ------------------------------------------------------------------ GL
    def gl_shown(self) -> bool:
        return self.gl_view is not None and self.stack.currentWidget() is self.gl_view

    def _ensure_gl(self):
        if self.gl_view is not None or not self._gl_want:
            return self.gl_view
        try:
            from . import view3d as V3
            GLView = V3.gl_view_class()
            LineItem, MeshItem, _ = V3.items()
            v = GLView("Cut plane")
            v.setMinimumHeight(240)
            part = MeshItem(alpha=1.0, lit=1.0, depth_value=0)
            plane = MeshItem(alpha=PLANE_ALPHA, lit=0.0, depth_write=False, depth_value=10)
            edge = LineItem(width=2.0, depth=False, depth_value=20)
            for it in (part, plane, edge):
                v.addItem(it)
            v.glFailed.connect(self._gl_failed)
            v.set_theme(self.theme)
            self._items = {"part": part, "plane": plane, "edge": edge}
            self.gl_view = v
            self.stack.addWidget(v)                                     # 2: the 3D view
            self.setToolTip(TIP)
        except Exception as exc:                                        # noqa: BLE001 - no 3D: the top view stays
            log.debug("echem inset 3D view: %s", exc)
            self._gl_want = False
            self.gl_view = None
        return self.gl_view

    def _gl_failed(self, reason: str) -> None:
        log.debug("echem inset: %s", reason)
        self._gl_want = False
        self.setToolTip(TIP_FLAT)
        if self.data is not None:
            self.caption.setText(self.data.caption(gl=False))
            self.stack.setCurrentWidget(self.top)

    # ------------------------------------------------------------------ API
    def set_message(self, text: str) -> None:
        self.msg.setText(text)
        self.stack.setCurrentWidget(self.msg)
        self.caption.setText("")

    def set_part(self, data: Optional[InsetData]) -> None:
        """The whole part (None = nothing): drawn, and the camera fitted to it and to the plane's reach."""
        self.data = data
        if data is None:
            self.set_message("")
            return
        self._draw_top_part()
        v = self._ensure_gl()
        self.caption.setText(data.caption(gl=v is not None))
        self.caption.setToolTip(data.note.capitalize() + " (display only)." if data.note else "")
        if v is not None:
            pal = v.colors
            col = np.repeat(np.array([T.rgbaf(pal["mesh"], 1.0)], dtype=np.float32), len(data.pos), axis=0)
            self._items["part"].set_data(data.pos, data.nrm, col)
            self._fit_gl()
            self.stack.setCurrentWidget(v)
        else:
            self.stack.setCurrentWidget(self.top)
        self._draw_plane()

    def set_plane(self, plane: Optional[dict]) -> None:
        """The map's cut (`plane_quad`), or None: moved at once, the camera left where it is."""
        self.plane = plane
        self._draw_plane()

    def state(self) -> dict:
        """What the inset holds (tests): the part's kind and triangles, the plane's axis, position and corners, the
        top view's line, whether the 3D view is shown, the camera fits."""
        p = self.plane or {}
        x, y = self.top_line.getData()
        return {"kind": self.data.kind if self.data is not None else None,
                "triangles": self.data.n_triangles if self.data is not None else 0,
                "axis": p.get("axis"), "pos_um": p.get("pos_um"),
                "corners": None if not p else np.asarray(p["corners"]).copy(),
                "top_line": None if x is None else np.column_stack([x, y]),
                "gl": self.gl_shown(), "fits": self.fits, "caption": self.caption.text(),
                "shown": self.stack.currentWidget() is not self.msg}

    def retheme(self, theme: str) -> None:
        self.theme = theme
        p = T.palette(theme)
        self.top.setBackground(p["surface_1"])
        for ax in ("left", "bottom"):
            a = self.top.getAxis(ax)
            a.setPen(p["text_muted"])
            a.setTextPen(p["text_muted"])
        if self.gl_view is not None:
            self.gl_view.set_theme(theme)
        self._draw_top_part()
        if self.data is not None and self.gl_view is not None:
            col = np.repeat(np.array([T.rgbaf(self.gl_view.colors["mesh"], 1.0)], dtype=np.float32),
                            len(self.data.pos), axis=0)
            self._items["part"].set_colors(col)
        self._draw_plane()

    # ------------------------------------------------------------------ drawing
    def _colors(self) -> dict:
        from .viewdata import view_colors
        return view_colors(self.theme)

    def _fit_gl(self) -> None:
        d = self.data
        v = self.gl_view
        if d is None or v is None:
            return
        lo, hi = np.asarray(d.lo, dtype=float).copy(), np.asarray(d.hi, dtype=float).copy()
        span = max(float((hi - lo)[:2].max()), float(hi[2]), 1e-3)
        m = PLANE_MARGIN * span                   # the plane's reach past the part, whatever its position
        lo[:2] -= m
        hi[:2] += m
        lo[2] = 0.0
        hi[2] += m
        v.set_bounds(lo, hi)
        v.set_camera("iso", fit=True)
        self.fits += 1

    def _draw_top_part(self) -> None:
        from .view2d import lines_path
        c = self._colors()
        rings = self.data.outline if self.data is not None else []
        if rings:
            path = lines_path(rings, closed=True)
            path.setFillRule(Qt.FillRule.OddEvenFill)
            self.top_fill.setPath(path)
        else:
            self.top_fill.setPath(QtGui.QPainterPath())
        fill = QtGui.QColor(c["mesh"])
        fill.setAlpha(150)
        self.top_fill.setBrush(QtGui.QBrush(fill))
        self.top_fill.setPen(QtGui.QPen(QtGui.QColor(c["text_muted"]), 0))
        if rings:
            allp = np.vstack(rings)
            lo, hi = allp.min(axis=0), allp.max(axis=0)
            m = PLANE_MARGIN * max(float((hi - lo).max()), 1e-3)
            # both at once: the locked aspect widens one of them so the whole footprint shows
            self.top.getViewBox().setRange(xRange=(lo[0] - 1.5 * m, hi[0] + 1.5 * m),
                                           yRange=(lo[1] - 1.5 * m, hi[1] + 1.5 * m), padding=0)

    def _draw_plane(self) -> None:
        import pyqtgraph as pg
        c = self._colors()
        p = self.plane
        if p is None or self.data is None:
            self.top_line.setData([], [])
            if self._items:
                self._items["plane"].set_data(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32),
                                              np.zeros((0, 4), np.float32))
                self._items["edge"].set_data(None)
            return
        ln = np.asarray(p["line"], dtype=float)
        self.top_line.setData(ln[:, 0], ln[:, 1], pen=pg.mkPen(c["measure"], width=2))
        if self._items:
            pos, nrm = plane_triangles(p)
            col = np.repeat(np.array([T.rgbaf(c["measure"], 1.0)], dtype=np.float32), len(pos), axis=0)
            self._items["plane"].set_data(pos, nrm, col)
            self._items["edge"].set_data(plane_outline(p), T.rgbaf(c["measure"], 1.0))
        if self.gl_view is not None:
            self.gl_view.update()


__all__ = ["InsetData", "PlaneInset", "plane_quad", "plane_triangles", "plane_outline", "part_inset",
           "footprint_rings", "INSET_MAX_FACES", "INSET_MAX_VERTICES", "PLANE_MARGIN", "PLANE_ALPHA"]
