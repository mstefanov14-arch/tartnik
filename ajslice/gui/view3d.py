"""
ajslice.gui.view3d — the 3D views of the workspace (v0.8): the model as loaded on a build plate and the
build-up of the planned deposits.  pyqtgraph.opengl (`GLViewWidget`) for the widget and the camera; the scene items
are small shader items of our own so a buffer is uploaded once and drawn as a PREFIX (the build-up draws the layers
below k as `glDrawArrays(GL_LINES, 0, offsets[k])` — nothing is rebuilt while k moves).

* `ModelView` — the mesh as loaded × scale (µm), decimated for display by `preview.mesh3d.cluster_decimate` (every
  number from the full mesh), smooth-shaded neutral grey with faces below the critical angle in the fail colour; a
  plate grid sized to the part; X / Y / Z extents labelled in µm; an axis triad.
* `BuildupView` — `preview.buildup.build_buildup_data` drawn natively: layer k thick (layer_current, or its WARN / FAIL
  colour), the layers below graded grey (lower = darker) or in their below-k WARN / FAIL shades, the translucent ghost of
  the scaled STL, the status bar at the back corner (every WARN / FAIL run up to k, the k marker) and the numbered
  overhang spots of `explain(k)`.  The camera keeps its angle while k changes; the frame is the whole part's.  A
  display-only Z exaggeration (×1 default) is labelled as such.
  v1.6 ("Take the skin of the original STL scaled, and map what printed material just out from that
  ghost"): with the ghost on, the outline of what each layer prints OUTSIDE the ghost (`viewdata.OutsideMap`: the one
  deposit model against the ghost's mesh cut at the layer) is drawn coloured by its distance from the model — dim on
  the skin, warm far out — with one legend entry and a caption line (the shares, est.).  It is measured between
  frames (`OutsideBuilder.step`), up to 160 layers (every s-th above), and drawn as a prefix like the layers below.
  1.9: *Solid* (the default of the Solid / Lines switch) draws the layers below k as solid slabs of the bead width —
  one mesh per plan (`buildup_solid.build_solid`), built on a thread of its own with a cancel token and drawn as a
  prefix whose shader lowers what stands above k to k (`SolidItem`); layer k stays the line sketch on its top.  Until
  the mesh is there, and with *Lines*, the layers below are the lines as before.  `set_ink_colors` is the colour hook
  of the solid (a colour per feature and layer; None = today's colours).
* `gl_status()` checks once that an OpenGL ≥ 2.1 context can be made (and that PyOpenGL can talk to it); without one
  the workspace shows `GLFallback` ("3D views need OpenGL 2.1 — the 2D layer view still works") and never builds a GL
  widget.  At run time a GL view that cannot get a context, or whose GL calls raise (`OpenGL.error.GLError`,
  `NullFunctionError`, a `RuntimeError` in `initializeGL` / `paintGL` / any item's paint), logs the error
  (`logging`), stops drawing and emits `glFailed(reason)`; the workspace then swaps both 3D panes for the fallback.
  No exception ever leaves a Qt virtual (the window must not close; the Windows package ships no software GL).

Mouse: left drag orbit · middle drag or Shift + left drag pan · wheel zoom · double-click fit.  Keys are the
workspace's (this widget ignores them so they reach it).
"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QPointF, QRectF, Qt

from . import tokens as T
from . import viewdata as VD

log = logging.getLogger(__name__)

CAMERA_PRESETS = {           # (elevation, azimuth) in pyqtgraph's euler camera, degrees
    "iso": (28.0, -55.0),
    "top": (90.0, -90.0),
    "front": (0.0, -90.0),
    "right": (0.0, 0.0),
}
Z_SCALES = (1, 2, 5, 10, 20)     # display-only Z exaggeration of the build-up (the parts are very flat)
FOV_DEG = 30.0
#: 1.9 (C4): a press and release this close (logical px) are a click, not a drag (display only) [ASSUMED]
CLICK_SLOP_PX = 4


# --------------------------------------------------------------------------- #
# OpenGL availability (checked once, before any GL widget exists)
# --------------------------------------------------------------------------- #
@dataclass
class GLStatus:
    ok: bool
    reason: str = ""
    version: str = ""
    renderer: str = ""


_GL_STATUS: Optional[GLStatus] = None


#: v1.0 (critical information only): the views' captions show their first line (+N, click to expand) unless the
#: Engineering detail switch is on (Workspace.set_detail)
CAPTION_DETAIL = {"on": False}


def gl_status(refresh: bool = False) -> GLStatus:
    """Can this machine make an OpenGL ≥ 2.1 context?  (AJSLICE_NO_GL=1 forces the 2D-only fallback.)"""
    global _GL_STATUS
    if _GL_STATUS is not None and not refresh:
        return _GL_STATUS
    if os.environ.get("AJSLICE_NO_GL", "").strip() not in ("", "0"):
        _GL_STATUS = GLStatus(False, "OpenGL switched off (AJSLICE_NO_GL)")
        return _GL_STATUS
    try:
        if QtWidgets.QApplication.instance() is None:
            return GLStatus(False, "no QApplication yet")
        plat = QtGui.QGuiApplication.platformName()
        if plat in ("offscreen", "minimal"):
            _GL_STATUS = GLStatus(False, f"no OpenGL on the '{plat}' platform")
            return _GL_STATUS
        ctx = QtGui.QOpenGLContext()
        if not ctx.create():
            _GL_STATUS = GLStatus(False, "an OpenGL context could not be created")
            return _GL_STATUS
        surf = QtGui.QOffscreenSurface()
        surf.setFormat(ctx.format())
        surf.create()
        if not surf.isValid() or not ctx.makeCurrent(surf):
            _GL_STATUS = GLStatus(False, "an OpenGL context could not be made current")
            return _GL_STATUS
        fmt = ctx.format()
        ver = fmt.version()
        try:
            from OpenGL import GL
            renderer = (GL.glGetString(GL.GL_RENDERER) or b"").decode("ascii", "replace")
            vstr = (GL.glGetString(GL.GL_VERSION) or b"").decode("ascii", "replace")
        except Exception as exc:                          # PyOpenGL cannot talk to this context
            ctx.doneCurrent()
            _GL_STATUS = GLStatus(False, f"PyOpenGL failed ({exc.__class__.__name__})")
            return _GL_STATUS
        ctx.doneCurrent()
        if not ctx.isOpenGLES() and tuple(ver) < (2, 1):
            _GL_STATUS = GLStatus(False, f"OpenGL {ver[0]}.{ver[1]} found", vstr, renderer)
            return _GL_STATUS
        _GL_STATUS = GLStatus(True, "", vstr, renderer)
    except Exception as exc:                              # never crash on a driver problem
        _GL_STATUS = GLStatus(False, f"OpenGL check failed ({exc.__class__.__name__}: {exc})")
    if not _GL_STATUS.ok:
        log.warning("3D views off: %s", _GL_STATUS.reason)
    else:
        log.info("OpenGL %s · %s", _GL_STATUS.version, _GL_STATUS.renderer)
    return _GL_STATUS


def set_gl_status(st: Optional[GLStatus]) -> None:
    """Tests: simulate a machine without OpenGL (or reset with None)."""
    global _GL_STATUS
    _GL_STATUS = st


# --------------------------------------------------------------------------- #
# shaders + items (imports of OpenGL / pyqtgraph.opengl only happen when a GL view is built)
# --------------------------------------------------------------------------- #
_LINE_SRC = {
    "vs": """
        uniform mat4 u_mvp;
        IN vec4 a_position;
        IN vec4 a_color;
        OUT vec4 v_color;
        void main() { v_color = a_color; gl_Position = u_mvp * a_position; }
    """,
    "fs": """
        IN vec4 v_color;
        FRAGDECL
        void main() { FRAGCOLOR = v_color; }
    """,
}
_MESH_SRC = {
    "vs": """
        uniform mat4 u_mvp;
        uniform mat3 u_nrm;
        IN vec4 a_position;
        IN vec4 a_color;
        IN vec3 a_normal;
        OUT vec4 v_color;
        OUT vec3 v_n;
        void main() { v_color = a_color; v_n = u_nrm * a_normal; gl_Position = u_mvp * a_position; }
    """,
    "fs": """
        uniform float u_alpha;
        uniform float u_lit;
        IN vec4 v_color;
        IN vec3 v_n;
        FRAGDECL
        void main() {
            vec3 n = normalize(v_n);
            if (!gl_FrontFacing) n = -n;
            vec3 l1 = normalize(vec3(0.35, 0.55, 1.0));
            vec3 l2 = normalize(vec3(-0.65, -0.25, 0.55));
            float d = max(dot(n, l1), 0.0) * 0.66 + max(dot(n, l2), 0.0) * 0.20;
            vec3 h = normalize(l1 + vec3(0.0, 0.0, 1.0));
            float sp = pow(max(dot(n, h), 0.0), 40.0) * 0.16;
            vec3 lit = v_color.rgb * (0.34 + d) + vec3(sp);
            FRAGCOLOR = vec4(mix(v_color.rgb, lit, u_lit), v_color.a * u_alpha);
        }
    """,
}


#: 1.9: the build-up's solid (`buildup_solid`): the mesh program, plus every vertex above `u_zcut` lowered to it (a
#: prism the slider cuts through ends at the cut, with its cap) and a vertex whose alpha is negative graded
#: `u_lo` → `u_hi` by the height it is drawn at over `u_ztop` (today's colour of the printable layers)
_SOLID_SRC = {
    "vs": """
        uniform mat4 u_mvp;
        uniform mat3 u_nrm;
        uniform float u_zcut;
        uniform float u_ztop;
        uniform vec4 u_lo;
        uniform vec4 u_hi;
        IN vec4 a_position;
        IN vec4 a_color;
        IN vec3 a_normal;
        OUT vec4 v_color;
        OUT vec3 v_n;
        void main() {
            vec4 p = a_position;
            p.z = min(p.z, u_zcut);
            if (a_color.a < 0.0) {
                float t = clamp(p.z / max(u_ztop, 0.001), 0.0, 1.0);
                v_color = vec4(mix(u_lo.rgb, u_hi.rgb, t), 1.0);
            } else {
                v_color = a_color;
            }
            v_n = u_nrm * a_normal;
            gl_Position = u_mvp * p;
        }
    """,
    "fs": _MESH_SRC["fs"],
}


def _glsl(src: str, kind: str, core: bool, es: bool) -> str:
    if core:
        head = "#version 300 es\nprecision mediump float;\n" if es else "#version 140\n"
        s = src.replace("IN ", "in " if kind == "fs" else "in ").replace("OUT ", "out ")
        s = s.replace("FRAGDECL", "out vec4 fragColor;").replace("FRAGCOLOR", "fragColor")
    else:
        head = "#ifdef GL_ES\nprecision mediump float;\n#endif\n" if es else "#version 120\n"
        s = src.replace("IN ", "attribute " if kind == "vs" else "varying ").replace("OUT ", "varying ")
        s = s.replace("FRAGDECL", "").replace("FRAGCOLOR", "gl_FragColor")
    return head + s


def _program(view, name: str):
    """A compiled shader program for the view's context (cached on the view: contexts are not shared)."""
    from OpenGL import GL
    from OpenGL.GL import shaders
    progs = view.__dict__.setdefault("_aj_programs", {})
    if name in progs:
        return progs[name]
    ctx = QtGui.QOpenGLContext.currentContext()
    fmt = ctx.format()
    es = ctx.isOpenGLES()
    core = tuple(fmt.version()) >= ((3, 0) if es else (3, 1))
    src = {"line": _LINE_SRC, "solid": _SOLID_SRC}.get(name, _MESH_SRC)
    vs = shaders.compileShader(_glsl(src["vs"], "vs", core, es), GL.GL_VERTEX_SHADER)
    fs = shaders.compileShader(_glsl(src["fs"], "fs", core, es), GL.GL_FRAGMENT_SHADER)
    prog = shaders.compileProgram(vs, fs, validate=False)
    GL.glBindAttribLocation(prog, 0, "a_position")
    GL.glBindAttribLocation(prog, 1, "a_color")
    if name in ("mesh", "solid"):
        GL.glBindAttribLocation(prog, 2, "a_normal")
    GL.glLinkProgram(prog)
    progs[name] = prog
    return prog


def _core_fc(ctx) -> bool:
    f = ctx.format()
    return (f.profile() == QtGui.QSurfaceFormat.OpenGLContextProfile.CoreProfile
            and not f.testOption(QtGui.QSurfaceFormat.FormatOption.DeprecatedFunctions))


def _make_items():
    """The GL item classes (built on first use so importing this module needs no OpenGL)."""
    from OpenGL import GL
    from PySide6 import QtOpenGL
    from pyqtgraph.opengl import GLGraphicsItem

    def guarded(fn):
        """A GL item's paint: any exception is reported to the view (logged once, the 3D view stops) instead of
        escaping into pyqtgraph / Qt."""
        def wrap(self):
            v = self.view()
            if v is not None and getattr(v, "_gl_dead", False):
                return
            try:
                fn(self)
            except Exception as exc:
                if v is not None and hasattr(v, "gl_failed"):
                    v.gl_failed(exc, f"{type(self).__name__}.paint")
                else:
                    log.exception("GL item paint failed")
        wrap.__name__ = fn.__name__
        return wrap

    class _Buf:
        def __init__(self):
            self.vbo = QtOpenGL.QOpenGLBuffer(QtOpenGL.QOpenGLBuffer.Type.VertexBuffer)
            self.data: Optional[np.ndarray] = None
            self.dirty = False

        def set(self, arr: Optional[np.ndarray]):
            self.data = None if arr is None else np.ascontiguousarray(arr, dtype=np.float32)
            self.dirty = True

        def bind_attrib(self, loc: int, size: int) -> bool:
            if self.data is None or not len(self.data):
                return False
            if self.dirty:
                if not self.vbo.isCreated():
                    self.vbo.create()
                self.vbo.bind()
                self.vbo.allocate(self.data, self.data.nbytes)
                self.vbo.release()
                self.dirty = False
            self.vbo.bind()
            GL.glVertexAttribPointer(loc, size, GL.GL_FLOAT, False, 0, None)
            self.vbo.release()
            GL.glEnableVertexAttribArray(loc)
            return True

    class LineItem(GLGraphicsItem.GLGraphicsItem):
        """GL_LINES (vertex pairs) or a line strip; per-vertex or one colour; draws the first `count` vertices."""

        def __init__(self, *, width: float = 1.0, mode: str = "lines", depth: bool = True, blend: bool = False,
                     depth_value: float = 0.0):
            super().__init__()
            self.setGLOptions({GL.GL_DEPTH_TEST: depth, GL.GL_BLEND: blend, GL.GL_CULL_FACE: False,
                               "glBlendFuncSeparate": (GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ONE,
                                                       GL.GL_ONE_MINUS_SRC_ALPHA)})
            self.setDepthValue(depth_value)
            self.width = float(width)
            self.mode = mode
            self._pos, self._col = _Buf(), _Buf()
            self._color = (1.0, 1.0, 1.0, 1.0)
            self._n = 0
            self.count: Optional[int] = None

        def set_data(self, pos: Optional[np.ndarray], color: Any = None):
            pos = np.zeros((0, 3), dtype=np.float32) if pos is None else np.asarray(pos, dtype=np.float32)
            self._pos.set(pos)
            self._n = len(pos)
            if isinstance(color, np.ndarray):
                self._col.set(color)
            elif color is not None:
                self._col.set(None)
                self._color = tuple(color)
            self.update()

        def set_color(self, color: Any):
            if isinstance(color, np.ndarray):
                self._col.set(color)
            else:
                self._col.set(None)
                self._color = tuple(color)
            self.update()

        @property
        def n_vertices(self) -> int:
            return self._n

        def drawn(self) -> int:
            return self._n if self.count is None else int(min(max(self.count, 0), self._n))

        @guarded
        def paint(self):
            n = self.drawn()
            if n <= 0:
                return
            self.setupGLState()
            view = self.view()
            prog = _program(view, "line")
            mvp = np.array(self.mvpMatrix().data(), dtype=np.float32)
            if not self._pos.bind_attrib(0, 3):
                return
            used = [0]
            if self._col.data is not None and len(self._col.data):
                self._col.bind_attrib(1, 4)
                used.append(1)
            else:
                GL.glDisableVertexAttribArray(1)
                GL.glVertexAttrib4f(1, *self._color)
            ctx = QtGui.QOpenGLContext.currentContext()
            if not _core_fc(ctx):
                GL.glLineWidth(max(1.0, self.width * view.devicePixelRatioF()))
            GL.glUseProgram(prog)
            GL.glUniformMatrix4fv(GL.glGetUniformLocation(prog, "u_mvp"), 1, False, mvp)
            GL.glDrawArrays(GL.GL_LINES if self.mode == "lines" else GL.GL_LINE_STRIP, 0, n)
            GL.glUseProgram(0)
            for loc in used:
                GL.glDisableVertexAttribArray(loc)
            if not _core_fc(ctx):
                GL.glLineWidth(1.0)

    class MeshItem(GLGraphicsItem.GLGraphicsItem):
        """Unindexed triangles with per-vertex normal + colour; opaque (lit) or translucent without depth writes."""

        def __init__(self, *, alpha: float = 1.0, lit: float = 1.0, depth_write: bool = True,
                     depth_value: float = 0.0, depth_test: bool = True):
            super().__init__()
            self.alpha = float(alpha)
            self.lit = float(lit)
            self.depth_write = bool(depth_write)
            blend = self.alpha < 1.0
            self.setGLOptions({GL.GL_DEPTH_TEST: bool(depth_test), GL.GL_BLEND: blend, GL.GL_CULL_FACE: False,
                               "glBlendFuncSeparate": (GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ONE,
                                                       GL.GL_ONE_MINUS_SRC_ALPHA)})
            self.setDepthValue(depth_value)
            self._pos, self._col, self._nrm = _Buf(), _Buf(), _Buf()
            self._n = 0

        def set_data(self, pos: np.ndarray, normals: np.ndarray, colors: np.ndarray):
            self._pos.set(pos)
            self._nrm.set(normals)
            self._col.set(colors)
            self._n = len(pos)
            self.update()

        def set_colors(self, colors: np.ndarray):
            self._col.set(colors)
            self.update()

        @guarded
        def paint(self):
            if self._n <= 0:
                return
            self.setupGLState()
            view = self.view()
            prog = _program(view, "mesh")
            mvp = np.array(self.mvpMatrix().data(), dtype=np.float32)
            nrm = np.array(self.modelViewMatrix().normalMatrix().data(), dtype=np.float32)
            ok = self._pos.bind_attrib(0, 3) and self._col.bind_attrib(1, 4) and self._nrm.bind_attrib(2, 3)
            if not ok:
                return
            if not self.depth_write:
                GL.glDepthMask(GL.GL_FALSE)
            GL.glUseProgram(prog)
            GL.glUniformMatrix4fv(GL.glGetUniformLocation(prog, "u_mvp"), 1, False, mvp)
            GL.glUniformMatrix3fv(GL.glGetUniformLocation(prog, "u_nrm"), 1, False, nrm)
            GL.glUniform1f(GL.glGetUniformLocation(prog, "u_alpha"), self.alpha)
            GL.glUniform1f(GL.glGetUniformLocation(prog, "u_lit"), self.lit)
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, self._n)
            GL.glUseProgram(0)
            for loc in (0, 1, 2):
                GL.glDisableVertexAttribArray(loc)
            if not self.depth_write:
                GL.glDepthMask(GL.GL_TRUE)

    class BackgroundItem(GLGraphicsItem.GLGraphicsItem):
        """The viewport's vertical fade (viewport_top → viewport_bottom), two triangles in clip space."""

        def __init__(self):
            super().__init__()
            self.setGLOptions({GL.GL_DEPTH_TEST: False, GL.GL_BLEND: False, GL.GL_CULL_FACE: False})
            self.setDepthValue(-1e9)
            self._pos, self._col = _Buf(), _Buf()
            self._pos.set(np.array([[-1, -1, 0.5], [1, -1, 0.5], [1, 1, 0.5], [-1, -1, 0.5], [1, 1, 0.5],
                                    [-1, 1, 0.5]], dtype=np.float32))
            self.set_colors("#000000", "#000000")

        def set_colors(self, top: str, bottom: str):
            t, b = T.rgbaf(top, 1.0), T.rgbaf(bottom, 1.0)
            self._col.set(np.array([b, b, t, b, t, t], dtype=np.float32))
            self.update()

        @guarded
        def paint(self):
            self.setupGLState()
            view = self.view()
            prog = _program(view, "line")
            if not (self._pos.bind_attrib(0, 3) and self._col.bind_attrib(1, 4)):
                return
            GL.glDepthMask(GL.GL_FALSE)
            GL.glUseProgram(prog)
            GL.glUniformMatrix4fv(GL.glGetUniformLocation(prog, "u_mvp"), 1, False,
                                  np.eye(4, dtype=np.float32))
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
            GL.glUseProgram(0)
            GL.glDisableVertexAttribArray(0)
            GL.glDisableVertexAttribArray(1)
            GL.glDepthMask(GL.GL_TRUE)

    return LineItem, MeshItem, BackgroundItem


_ITEMS = None


def items():
    global _ITEMS
    if _ITEMS is None:
        _ITEMS = _make_items()
    return _ITEMS


_SOLID_ITEM = None


def solid_item_class():
    """1.9: the build-up's solid (`buildup_solid.SolidMesh`) as a GL item — a `MeshItem` that draws the first `count`
    vertices with the "solid" program (`_SOLID_SRC`: lowered to `zcut`, graded `lo` → `hi` over `ztop`), opaque and
    lit, its faces turned away from the camera not drawn (the prisms are closed and wound counter-clockwise seen from
    outside), pushed back in depth by a polygon offset so the lines on its top faces (the current layer's sketch at
    k × layer height) stay in front."""
    global _SOLID_ITEM
    if _SOLID_ITEM is not None:
        return _SOLID_ITEM
    from OpenGL import GL
    _, MeshItem, _ = items()

    class SolidItem(MeshItem):
        def __init__(self, *, depth_value: float = 0.0, cull: bool = True):
            super().__init__(alpha=1.0, lit=1.0, depth_write=True, depth_value=depth_value)
            # closed prisms wound counter-clockwise seen from outside: the faces turned away are not drawn
            self.setGLOptions({GL.GL_DEPTH_TEST: True, GL.GL_BLEND: False, GL.GL_CULL_FACE: bool(cull)})
            self.count: Optional[int] = None
            self.zcut = 1e30
            self.ztop = 1.0
            self.lo = (0.35, 0.35, 0.37, 1.0)
            self.hi = (0.71, 0.71, 0.72, 1.0)

        def drawn(self) -> int:
            n = self._n if self.count is None else int(min(max(self.count, 0), self._n))
            return n - n % 3

        def paint(self):
            v = self.view()
            if v is not None and getattr(v, "_gl_dead", False):
                return
            try:
                self._paint_solid()
            except Exception as exc:
                if v is not None and hasattr(v, "gl_failed"):
                    v.gl_failed(exc, "SolidItem.paint")
                else:
                    log.exception("GL item paint failed")

        def _paint_solid(self):
            n = self.drawn()
            if n <= 0:
                return
            self.setupGLState()
            view = self.view()
            prog = _program(view, "solid")
            mvp = np.array(self.mvpMatrix().data(), dtype=np.float32)
            nrm = np.array(self.modelViewMatrix().normalMatrix().data(), dtype=np.float32)
            ok = self._pos.bind_attrib(0, 3) and self._col.bind_attrib(1, 4) and self._nrm.bind_attrib(2, 3)
            if not ok:
                return
            GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
            GL.glPolygonOffset(1.0, 1.0)
            GL.glCullFace(GL.GL_BACK)
            GL.glFrontFace(GL.GL_CCW)
            GL.glUseProgram(prog)
            loc = lambda name: GL.glGetUniformLocation(prog, name)  # noqa: E731
            GL.glUniformMatrix4fv(loc("u_mvp"), 1, False, mvp)
            GL.glUniformMatrix3fv(loc("u_nrm"), 1, False, nrm)
            GL.glUniform1f(loc("u_alpha"), 1.0)
            GL.glUniform1f(loc("u_lit"), self.lit)
            GL.glUniform1f(loc("u_zcut"), float(self.zcut))
            GL.glUniform1f(loc("u_ztop"), float(self.ztop))
            GL.glUniform4f(loc("u_lo"), *[float(x) for x in self.lo])
            GL.glUniform4f(loc("u_hi"), *[float(x) for x in self.hi])
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, n)
            GL.glUseProgram(0)
            for i in (0, 1, 2):
                GL.glDisableVertexAttribArray(i)
            GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)

    _SOLID_ITEM = SolidItem
    return SolidItem


def mesh_arrays(v: np.ndarray, f: np.ndarray, colors_rgba: np.ndarray, crease_deg: float = 40.0
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unindexed (pos, normal, colour) arrays of a triangle mesh; `colors_rgba` per face (F, 4)."""
    _, corner = VD.shading_normals(v, f, crease_deg)
    pos = np.asarray(v, dtype=np.float32)[np.asarray(f, dtype=np.int64)].reshape(-1, 3)
    nrm = corner.reshape(-1, 3).astype(np.float32)
    col = np.repeat(np.asarray(colors_rgba, dtype=np.float32), 3, axis=0)
    return pos, nrm, col


# --------------------------------------------------------------------------- #
# HUD widgets shared by the views
# --------------------------------------------------------------------------- #
NARROW_PANE_PX = 560        # below this pane width legends start collapsed and captions show one line
LEGEND_MAX_FRAC = 0.20      # an expanded legend covering more of the pane than this starts collapsed


class Legend(QtWidgets.QWidget):
    """A compact painted legend: [(kind, colour, label)], kind = line | dash | dot | thick | disc | ring | x | fill |
    square | badge.  Only what the view draws is listed.  Collapsible: a click toggles between the list and a small
    "Legend" pill; narrow panes start collapsed (`auto_collapse`) until the user chooses."""

    changed = QtCore.Signal()
    ROW = 17

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.entries: list[tuple[str, str, str]] = []
        self.pal = T.palette(T.DEFAULT_THEME)
        self.theme = T.DEFAULT_THEME
        self._font = T.qfont("caption")
        self.shown = True               # the toolbar's legend toggle
        self.collapsed = False
        self.user_set = False           # the user clicked: the automatic rule no longer decides
        self.setVisible(False)

    def set_palette(self, pal: dict, theme: Optional[str] = None):
        self.pal = pal
        if theme:
            self.theme = theme
        self.update()

    def set_entries(self, entries: Sequence[tuple[str, str, str]]):
        from .adapters import ui_marks                 # v1.3 (H3): a core line says "(est.)", never "(ours)"
        self.entries = [tuple(e[:2]) + (ui_marks(e[2]),) + tuple(e[3:]) if len(e) >= 3 else tuple(e) for e in entries]
        self._apply()

    def set_shown(self, on: bool):
        self.shown = bool(on)
        self._apply()

    def auto_collapse(self, on: bool):
        if not self.user_set and bool(on) != self.collapsed:
            self.collapsed = bool(on)
            self._apply()

    def _apply(self):
        self.setVisible(self.shown and bool(self.entries))
        self.setToolTip("Legend — click to show" if self.collapsed else "Click to collapse the legend")
        self.setFixedSize(self.sizeHint())
        self.update()

    def expanded_size(self) -> QtCore.QSize:
        fm = QtGui.QFontMetrics(self._font)
        w = max([fm.horizontalAdvance(e[2]) for e in self.entries] or [0]) + 44
        return QtCore.QSize(w, len(self.entries) * self.ROW + 10)

    def sizeHint(self) -> QtCore.QSize:
        if self.collapsed:
            fm = QtGui.QFontMetrics(self._font)
            return QtCore.QSize(fm.horizontalAdvance(f"Legend · {len(self.entries)}") + 40, 22)
        return self.expanded_size()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self.collapsed = not self.collapsed
            self.user_set = True
            self._apply()
            self.changed.emit()
            ev.accept()

    def paintEvent(self, ev):
        if not self.entries:
            return
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        bg = QtGui.QColor(self.pal["surface_1"][:7])
        bg.setAlpha(214 if self.collapsed else 200)
        p.setPen(QtGui.QPen(QtGui.QColor(self.pal["border"][:7]), 1))
        p.setBrush(bg)
        p.drawRoundedRect(r, T.RADIUS["md"], T.RADIUS["md"])
        p.setFont(self._font)
        if self.collapsed:
            from .icons import pixmap
            dpr = max(1.0, self.devicePixelRatioF())
            p.drawPixmap(QPointF(8, 4), pixmap("list", 14, self.pal["text_muted"], device_pixel_ratio=dpr))
            p.setPen(QtGui.QColor(self.pal["text_2"][:7]))
            p.drawText(QRectF(26, 0, self.width() - 30, self.height()),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, f"Legend · {len(self.entries)}")
            p.end()
            return
        y = 5
        R = self.ROW
        for kind, color, label in self.entries:
            c = QtGui.QColor(color[:7])
            cy = y + R / 2.0
            sw = QRectF(9, cy - 5, 22, 10)
            # v1.6: a "ramp" swatch's colour is "#low>#high"
            draw_swatch(p, kind, c, sw, QtGui.QColor(color[8:15]) if kind == "ramp" and len(color) >= 15 else None)
            p.setPen(QtGui.QColor(self.pal["text_2"][:7]))
            p.drawText(QRectF(36, y, self.width() - 40, R), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                       label)
            y += R
        p.end()


def draw_swatch(p: QtGui.QPainter, kind: str, c: QtGui.QColor, r: QRectF, c2: Optional[QtGui.QColor] = None) -> None:
    cy = r.center().y()
    p.save()
    if kind == "ramp":                                   # v1.6: a colour scale, c → c2 left to right
        g = QtGui.QLinearGradient(QPointF(r.left() + 2, cy), QPointF(r.right() - 2, cy))
        g.setColorAt(0.0, c)
        g.setColorAt(1.0, c2 if c2 is not None else c)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QtGui.QBrush(g))
        p.drawRect(QRectF(r.left() + 2, cy - 3.0, r.width() - 4, 6.0))
    elif kind in ("line", "dash", "dot", "thick"):
        pen = QtGui.QPen(c, 3.0 if kind == "thick" else 1.6)
        if kind == "dash":
            pen.setDashPattern([3, 2])
        elif kind == "dot":
            pen.setDashPattern([1, 2])
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        p.setPen(pen)
        p.drawLine(QPointF(r.left(), cy), QPointF(r.right(), cy))
    elif kind in ("ring", "disc"):
        p.setPen(QtGui.QPen(c, 1.6))
        if kind == "disc":
            cc = QtGui.QColor(c)
            cc.setAlpha(110)
            p.setBrush(cc)
        else:
            p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(r.center().x(), cy), 4.5, 4.5)
    elif kind == "x":
        p.setPen(QtGui.QPen(c, 1.8))
        x = r.center().x()
        p.drawLine(QPointF(x - 4, cy - 4), QPointF(x + 4, cy + 4))
        p.drawLine(QPointF(x - 4, cy + 4), QPointF(x + 4, cy - 4))
    elif kind in ("fill", "square"):
        cc = QtGui.QColor(c)
        if kind == "fill":
            cc.setAlpha(120)
        p.setPen(QtGui.QPen(c, 1.0))
        p.setBrush(cc)
        p.drawRect(QRectF(r.left() + 4, cy - 4.5, r.width() - 8, 9))
    elif kind == "badge":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c)
        p.drawEllipse(QPointF(r.center().x(), cy), 5.5, 5.5)
    p.restore()


Seg = tuple   # (text, role): role = title | body | mono | ok | warn | fail | info | travel | accent


class Caption(QtWidgets.QWidget):
    """The pane caption (bottom-left): lines of (text, role) segments painted on a faint veil.  A line that does not
    fit is elided ("…"), never clipped; the tooltip holds the full text.  In a narrow pane (`set_compact`) only the
    first line shows, with "+N" — a click shows / hides the rest."""

    changed = QtCore.Signal()
    LINE_H = 17
    PAD_X, PAD_Y = 7, 4

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("wsCaption")
        self.lines: list[list[Seg]] = []
        self.pal = T.palette(T.DEFAULT_THEME)
        self.colors = VD.view_colors(T.DEFAULT_THEME)
        self.max_w = 600
        self.compact = False
        self.expanded = False
        self._fonts = {"body": T.qfont("small"), "mono": T.qfont("numeric_s")}
        f = T.qfont("small")
        f.setWeight(QtGui.QFont.Weight.DemiBold)
        self._fonts["title"] = f
        self.setVisible(False)

    # data ----------------------------------------------------------------
    def set_palette(self, pal: dict, colors: dict):
        self.pal, self.colors = pal, colors
        self.update()

    def set_lines(self, lines: Sequence[Sequence[Seg]]):
        from .adapters import ui_marks                 # v1.3 (H3): a core line says "(est.)", never "(ours)"
        self.lines = [[(ui_marks(sg[0]),) + tuple(sg[1:]) for sg in l] for l in lines if l]
        self.setToolTip("\n".join(self.plain_lines()))
        self._resize()

    def plain_lines(self) -> list[str]:
        return ["".join(t for t, _ in line) for line in self.lines]

    def text(self) -> str:
        """The caption as plain text (tests, tooltips)."""
        return "\n".join(self.plain_lines())

    def set_max_width(self, w: int):
        self.max_w = max(60, int(w))
        self._resize()

    def set_compact(self, on: bool):
        on = bool(on)
        if on != self.compact:
            self.compact = on
            self.expanded = False
            self._resize()

    def shown_lines(self) -> list[list[Seg]]:
        return self.lines[:1] if (self.compact and not self.expanded) else self.lines

    # geometry ----------------------------------------------------------------
    def _font(self, role: str) -> QtGui.QFont:
        return self._fonts.get(role, self._fonts["mono"] if role == "mono" else self._fonts["body"])

    def _line_w(self, line) -> float:
        return sum(QtGui.QFontMetricsF(self._font(r)).horizontalAdvance(t) for t, r in line)

    def _more(self) -> str:
        n = len(self.lines) - 1
        return f"  +{n}" if self.compact and not self.expanded and n > 0 else ""

    def _resize(self):
        shown = self.shown_lines()
        self.setVisible(bool(shown))
        if not shown:
            return
        more_w = QtGui.QFontMetricsF(self._fonts["body"]).horizontalAdvance(self._more()) if self._more() else 0
        nat = max(self._line_w(l) for l in shown) + more_w + 2 * self.PAD_X + 2
        w = int(min(nat, self.max_w))
        h = len(shown) * self.LINE_H + 2 * self.PAD_Y
        self.setFixedSize(max(40, w), h)
        self.setCursor(Qt.CursorShape.PointingHandCursor if self.compact and len(self.lines) > 1
                       else Qt.CursorShape.ArrowCursor)
        self.update()
        self.changed.emit()

    def mousePressEvent(self, ev):
        if self.compact and len(self.lines) > 1 and ev.button() == Qt.MouseButton.LeftButton:
            self.expanded = not self.expanded
            self._resize()
            ev.accept()
            return
        ev.ignore()

    # paint -------------------------------------------------------------------
    def _color(self, role: str) -> QtGui.QColor:
        pal, c = self.pal, self.colors
        name = {"title": pal["text"], "body": pal["text_muted"], "mono": pal["text_2"], "ok": pal["ok_text"],
                "warn": pal["warn_text"], "fail": pal["fail_text"], "info": pal["info_text"], "travel": c["travel"],
                "accent": pal["accent_text"]}.get(role, pal["text_muted"])
        return QtGui.QColor(name[:7])

    def paintEvent(self, ev):
        shown = self.shown_lines()
        if not shown:
            return
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        veil = QtGui.QColor(self.pal["viewport_bottom"][:7])
        veil.setAlphaF(0.74)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(veil)
        p.drawRoundedRect(QRectF(self.rect()), T.RADIUS["sm"], T.RADIUS["sm"])
        more = self._more()
        more_w = QtGui.QFontMetricsF(self._fonts["body"]).horizontalAdvance(more) if more else 0.0
        right = self.width() - self.PAD_X - more_w
        y = float(self.PAD_Y)
        for i, line in enumerate(shown):
            x = float(self.PAD_X)
            for t, role in line:
                f = self._font(role)
                fm = QtGui.QFontMetricsF(f)
                w = fm.horizontalAdvance(t)
                p.setFont(f)
                p.setPen(self._color(role))
                if x + w > right + 0.5:
                    t = fm.elidedText(t, Qt.TextElideMode.ElideRight, max(0.0, right - x))
                    p.drawText(QRectF(x, y, right - x + 2, self.LINE_H), Qt.AlignmentFlag.AlignVCenter, t)
                    break
                p.drawText(QRectF(x, y, w + 2, self.LINE_H), Qt.AlignmentFlag.AlignVCenter, t)
                x += w
            if i == 0 and more:
                p.setFont(self._fonts["body"])
                p.setPen(QtGui.QColor(self.pal["accent_text"][:7]))
                p.drawText(QRectF(right, y, more_w + 2, self.LINE_H), Qt.AlignmentFlag.AlignVCenter, more)
            y += self.LINE_H
        p.end()


def seg_status(sev: str, text: Optional[str] = None) -> Seg:
    """A status segment: icon glyph + word (+ text), in the status colour — never colour alone."""
    sp = T.status_parts(sev)
    return (f"{sp['glyph']} {text if text is not None else sp['word']}", sev if sev in ("ok", "warn", "fail") else "info")


class Chip(QtWidgets.QLabel):
    """The pane title (top-right): 'LAYER 2D', 'BUILD-UP 3D', 'MODEL'."""

    def __init__(self, text: str, parent=None):
        super().__init__(text.upper(), parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setObjectName("wsChip")


def html_esc(s: str) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def status_html(sev: str, pal: dict, text: Optional[str] = None) -> str:
    sp = T.status_parts(sev)
    col = pal[{"ok": "ok_text", "warn": "warn_text", "fail": "fail_text"}.get(sev, "info_text")][:7]
    return f"<span style='color:{col}'>{sp['glyph']} {html_esc(text if text is not None else sp['word'])}</span>"


# --------------------------------------------------------------------------- #
# the GL view base
# --------------------------------------------------------------------------- #
def _gl_view_base():
    from pyqtgraph.opengl import GLViewWidget
    return GLViewWidget


class GLViewBase:
    """Mixin body for the 3D views (the class is assembled at run time on top of pyqtgraph's GLViewWidget)."""


class _Overlay(QtWidgets.QWidget):
    """Transparent child of a GL view that paints its labels and the axis triad."""

    def __init__(self, view):
        super().__init__(view)
        self.view = view
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing, True)
        self.view.paint_overlay_all(p)
        p.end()


def make_gl_view_class():
    GLViewWidget = _gl_view_base()
    LineItem, MeshItem, BackgroundItem = items()

    class GLView(GLViewWidget):
        """GLViewWidget + gradient background, z display scale, fit / presets, painted overlays, HUD widgets."""
        fitRequested = QtCore.Signal()
        glFailed = QtCore.Signal(str)
        clicked = QtCore.Signal(float, float)    # 1.9 (C4): a left click without a drag (x, y in logical px)

        def __init__(self, title: str, parent=None, samples: int = 4):
            super().__init__(parent)
            fmt = QtGui.QSurfaceFormat.defaultFormat()
            fmt.setSamples(int(samples))
            fmt.setDepthBufferSize(24)
            self.setFormat(fmt)
            self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
            self.setMouseTracking(False)
            self.zscale = 1.0
            self.opts["fov"] = FOV_DEG
            self.theme = T.DEFAULT_THEME
            self.pal = T.palette(self.theme)
            self.colors = VD.view_colors(self.theme)
            self.bounds = (np.array([-500.0, -500.0, 0.0]), np.array([500.0, 500.0, 500.0]))
            self.preset = "iso"
            self.bg = BackgroundItem()
            self.addItem(self.bg)
            self.overlay = _Overlay(self)
            self.chip = Chip(title, self)
            self.caption = Caption(self)
            self.legend = Legend(self)
            self.legend.changed.connect(self.layout_hud)
            self.caption.changed.connect(self._caption_moved)
            self.labels: list[tuple] = []           # (xyz world µm, text, role) painted after GL
            self._press = None
            self._auto_fit = True             # refit on resize until the user moves the camera
            self._gl_dead = False
            self.gl_error: Optional[str] = None
            self._valid_checks = 0
            self._paint_error: Optional[str] = None
            self.frame_ms = 0.0
            self.set_camera("iso", fit=False)

        # ---------------------------------------------------------- matrices
        def viewMatrix(self):
            m = super().viewMatrix()
            if self.zscale != 1.0:
                m.scale(1.0, 1.0, float(self.zscale))
            return m

        def mvp_numpy(self) -> np.ndarray:
            w, h = max(1, self.width()), max(1, self.height())
            pm = self.projectionMatrix((0, 0, w, h), (0, 0, w, h))
            m = pm * self.viewMatrix()
            return np.array(m.data(), dtype=np.float64).reshape(4, 4).T

        def project(self, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            """Screen (logical px) of world points (N, 3) and a visible mask (in front of the camera)."""
            xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
            M = self.mvp_numpy()
            hom = np.c_[xyz, np.ones(len(xyz))] @ M.T
            w = hom[:, 3]
            ok = w > 1e-9
            ndc = hom[:, :3] / np.where(ok, w, 1.0)[:, None]
            sx = (ndc[:, 0] + 1.0) * 0.5 * self.width()
            sy = (1.0 - ndc[:, 1]) * 0.5 * self.height()
            return np.c_[sx, sy], ok

        # ------------------------------------------------------------ camera
        def set_bounds(self, lo: Sequence[float], hi: Sequence[float]):
            self.bounds = (np.asarray(lo, dtype=float), np.asarray(hi, dtype=float))

        def set_camera(self, preset: str, fit: bool = True):
            el, az = CAMERA_PRESETS.get(preset, CAMERA_PRESETS["iso"])
            self.preset = preset
            self.opts["elevation"], self.opts["azimuth"] = el, az
            self.camera_turned()
            if fit:
                self.fit()
            else:
                self.update()

        def orbit(self, azim, elev):
            super().orbit(azim, elev)
            self.camera_turned()

        def camera_turned(self):
            """v1.5 (B2): the camera's azimuth changed — a view with a plate moves its Z dimension line to the corner
            nearest the camera (`_Plate.face`)."""
            plate = self.__dict__.get("plate")
            if plate is not None and plate.face(self.opts["azimuth"]):
                upd = getattr(self, "_update_text", None)
                if upd is not None:
                    upd()

        def fit(self):
            """Centre on the bounds and set the distance so their box fills ~85 % of the view at this angle."""
            lo, hi = self.bounds
            lo = lo.astype(float).copy()
            hi = hi.astype(float).copy()
            lo[2] *= self.zscale
            hi[2] *= self.zscale
            c = (lo + hi) / 2.0
            corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            el, az = math.radians(self.opts["elevation"]), math.radians(self.opts["azimuth"])
            # view-space basis of the euler camera (pyqtgraph): right, up, back
            back = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
            right = np.array([-math.sin(az), math.cos(az), 0.0])
            up = np.cross(back, right)
            rel = corners - c
            hw = float(np.abs(rel @ right).max())
            hh = float(np.abs(rel @ up).max())
            hd = float(np.abs(rel @ back).max())
            w, h = max(1, self.width()), max(1, self.height())
            th = math.tan(math.radians(self.opts["fov"]) / 2.0)
            tv = th * h / w
            dist = max(hw / max(th, 1e-6), hh / max(tv, 1e-6)) / 0.84 + hd
            dist = max(dist, 1e-3)
            self.opts["center"] = QtGui.QVector3D(float(c[0]), float(c[1]), float(c[2]))
            self.opts["distance"] = dist
            self._auto_fit = True
            self.update()

        def set_zscale(self, zs: float, refit: bool = True):
            self.zscale = float(zs)
            if refit:
                self.fit()
            self.update()

        # ------------------------------------------------------------- mouse
        def mousePressEvent(self, ev):
            self._press = ev.position()
            self.mousePos = ev.position()
            ev.accept()

        def mouseMoveEvent(self, ev):
            lpos = ev.position()
            if not hasattr(self, "mousePos"):
                self.mousePos = lpos
            d = lpos - self.mousePos
            self.mousePos = lpos
            b = ev.buttons()
            shift = bool(ev.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            if b & Qt.MouseButton.MiddleButton or (b & Qt.MouseButton.LeftButton and shift) or \
                    b & Qt.MouseButton.RightButton:
                self.pan(d.x(), d.y(), 0, relative="view")
                self._auto_fit = False
            elif b & Qt.MouseButton.LeftButton:
                self.orbit(-d.x() * 0.5, d.y() * 0.5)
                self._auto_fit = False
            ev.accept()

        def mouseReleaseEvent(self, ev):
            """1.9 (C4): a left click that did not move the camera (at most `CLICK_SLOP_PX` between press and
            release) is a click: `clicked(x, y)`."""
            p0, p1 = self._press, ev.position()
            self._press = None
            if p0 is not None and ev.button() == Qt.MouseButton.LeftButton and \
                    not (ev.modifiers() & Qt.KeyboardModifier.ShiftModifier) and \
                    abs(p1.x() - p0.x()) <= CLICK_SLOP_PX and abs(p1.y() - p0.y()) <= CLICK_SLOP_PX:
                self.clicked.emit(float(p1.x()), float(p1.y()))
            ev.accept()

        def mouseDoubleClickEvent(self, ev):
            self.fit()
            self.fitRequested.emit()
            ev.accept()

        def wheelEvent(self, ev):
            delta = ev.angleDelta().y() or ev.angleDelta().x()
            self.opts["distance"] *= 0.999 ** delta
            self._auto_fit = False
            self.update()
            ev.accept()

        def keyPressEvent(self, ev):          # the workspace owns the keys
            ev.ignore()

        def keyReleaseEvent(self, ev):
            ev.ignore()

        # ------------------------------------------------------------ theme
        def set_theme(self, theme: str):
            self.theme = theme
            self.pal = T.palette(theme)
            self.colors = VD.view_colors(theme)
            self.bg.set_colors(self.pal["viewport_top"], self.pal["viewport_bottom"])
            self.legend.set_palette(self.pal, theme)
            self.caption.set_palette(self.pal, self.colors)
            self.retint()
            self.update()

        def retint(self):                       # subclasses re-colour their buffers
            pass

        # ------------------------------------------------------------ paint
        def gl_failed(self, exc: BaseException, where: str):
            """A GL call raised (or no context): log once, stop drawing, tell the workspace (queued — never from
            inside paintGL)."""
            if self._gl_dead:
                return
            self._gl_dead = True
            self.gl_error = f"{exc.__class__.__name__}: {exc}"
            log.error("3D view (%s) failed in %s: %s", self.chip.text(), where, self.gl_error,
                      exc_info=(type(exc), exc, exc.__traceback__))
            msg = f"3D view failed ({where}: {self.gl_error})"
            QtCore.QTimer.singleShot(0, lambda: self.glFailed.emit(msg))

        def initializeGL(self):
            try:
                super().initializeGL()
            except Exception as exc:
                self.gl_failed(exc, "initializeGL")

        def paintGL(self):
            import time
            if self._gl_dead:
                return
            t0 = time.perf_counter()
            try:
                super().paintGL()
                self._paint_error = None
            except Exception as exc:            # never let a driver problem escape into Qt
                self.gl_failed(exc, "paintGL")
            self.frame_ms = (time.perf_counter() - t0) * 1000.0
            # v1.1 A4: what the last frame drew (the 2D / 3D sync test reads it)
            self.painted_k = getattr(self, "k", None)
            self.paints = getattr(self, "paints", 0) + 1

        def showEvent(self, ev):
            super().showEvent(ev)
            if not self._gl_dead:
                QtCore.QTimer.singleShot(400, self._check_valid)

        def _check_valid(self):
            """No context after the widget was shown (QOpenGLWidget could not create one): fail like a GL error."""
            if self._gl_dead or not self.isVisible():
                return
            if self.isValid():
                self._valid_checks = 0
                return
            self._valid_checks += 1
            if self._valid_checks < 3:
                QtCore.QTimer.singleShot(800, self._check_valid)
                return
            self.gl_failed(RuntimeError("the widget has no OpenGL context"), "context creation")

        def update(self):
            super().update()
            ov = self.__dict__.get("overlay")
            if ov is not None:
                ov.update()

        def paint_overlay_all(self, p: QtGui.QPainter):
            """Painted by the transparent overlay child (a QPainter opened in paintGL is redirected by
            QWidget.grab(), so labels drawn there never reach a screenshot)."""
            try:
                self.paint_overlay(p)
                self.paint_triad(p)
                if self._paint_error:
                    p.setPen(QtGui.QColor(self.pal["fail_text"][:7]))
                    p.drawText(QRectF(0, 0, self.width(), self.height()), Qt.AlignmentFlag.AlignCenter,
                               f"3D drawing failed: {self._paint_error}")
            except Exception as exc:              # an overlay problem must not stop the 3D view
                if getattr(self, "_overlay_error", None) is None:
                    log.warning("3D view overlay failed: %s", exc, exc_info=True)
                self._overlay_error = f"{exc.__class__.__name__}: {exc}"

        def paint_overlay(self, p: QtGui.QPainter):
            """Text labels at world points (the k marker, spot numbers, dimension values): kept inside the pane, never
            on top of each other, the caption, the legend or the triad — a label that cannot be placed is left out
            (the k marker and the spots first, the dimensions last)."""
            if not self.labels:
                return
            pts = np.array([l[0] for l in self.labels], dtype=float)
            scr, ok = self.project(pts)
            f = T.qfont("numeric_s")
            p.setFont(f)
            fm = QtGui.QFontMetricsF(f)
            W, H = float(self.width()), float(self.height())
            placed = [QRectF(w.geometry()) for w in (self.caption, self.legend, self.chip) if w.isVisible()]
            tx, ty = getattr(self, "_triad_at", (34.0, H - 34.0))
            placed.append(QRectF(tx - 34, ty - 34, 70, 70))                # the triad
            prio = {"marker": 0, "spot": 1, "dim": 2}
            order = sorted(range(len(self.labels)), key=lambda i: prio.get(self.labels[i][2], 3))
            self.placed_labels = []                                        # (text, rect) drawn — tests
            for i in order:
                (xyz, text, role), (sx, sy), vis = self.labels[i], scr[i], ok[i]
                if not vis or not (-50 < sx < W + 50 and -50 < sy < H + 50):
                    continue
                r = self.place_label(fm, sx, sy, text, role, placed, W, H)
                if r is None:
                    continue
                placed.append(r.adjusted(-2, -2, 2, 2))
                self.placed_labels.append((text, QRectF(r)))
                self.draw_label(p, fm, sx, sy, text, role, r)

        def label_rect(self, fm, sx, sy, text, role, dx: float = 0.0, dy: float = 0.0) -> QRectF:
            if role == "spot":
                tw = fm.horizontalAdvance(text) + 8
                return QRectF(sx + 7 + dx, sy - 19 + dy, max(tw, 16), 15)
            if role == "marker":
                tw = fm.horizontalAdvance(text) + 10
                return QRectF(sx + 9 + dx, sy - 9 + dy, tw, 18)
            tw = fm.horizontalAdvance(text) + 10
            return QRectF(sx - tw / 2 + dx, sy - 9 + dy, tw, 18)

        def place_label(self, fm, sx, sy, text, role, placed, W, H) -> Optional[QRectF]:
            """The first of a few candidate positions that stays inside the pane and clear of `placed`."""
            if role == "marker":
                tries = [(0, 0), (-(fm.horizontalAdvance(text) + 28), 0), (0, -20), (0, 20)]
            elif role == "spot":
                tries = [(0, 0), (-(fm.horizontalAdvance(text) + 24), 0), (0, 24)]
            else:
                tries = [(0, 0), (0, -20), (0, 20), (0, -40), (0, 40)]
            for dx, dy in tries:
                r = self.label_rect(fm, sx, sy, text, role, dx, dy)
                # keep inside the pane (shift, never clip)
                if r.left() < 4:
                    r.moveLeft(4)
                if r.right() > W - 4:
                    r.moveRight(W - 4)
                if r.top() < 4:
                    r.moveTop(4)
                if r.bottom() > H - 4:
                    r.moveBottom(H - 4)
                if not any(r.intersects(o) for o in placed):
                    return r
            return None

        def draw_label(self, p, fm, sx, sy, text, role, r: Optional[QRectF] = None):
            pal = self.pal
            r = r if r is not None else self.label_rect(fm, sx, sy, text, role)
            if role == "spot":
                c = QtGui.QColor(self.colors["fail"])
                p.setPen(QtGui.QPen(c, 1.6))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(sx, sy), 7.5, 7.5)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(c)
                p.drawRoundedRect(r, 3, 3)
                p.setPen(QtGui.QColor(pal["on_accent"][:7]))
                p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)
                return
            if role == "marker":
                c = QtGui.QColor(self.colors["layer_current"])
                p.setPen(QtGui.QPen(QtGui.QColor(self.colors["viewport_bottom"]), 1.0))
                p.setBrush(c)
                path = QtGui.QPainterPath()
                path.moveTo(sx, sy - 5)
                path.lineTo(sx + 5, sy)
                path.lineTo(sx, sy + 5)
                path.lineTo(sx - 5, sy)
                path.closeSubpath()
                p.drawPath(path)
                bg = QtGui.QColor(pal["surface_1"][:7])
                bg.setAlpha(225)
                p.setPen(QtGui.QPen(QtGui.QColor(pal["border_strong"][:7]), 1))
                p.setBrush(bg)
                p.drawRoundedRect(r, 3, 3)
                p.setPen(QtGui.QColor(pal["text"][:7]))
                p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)
                return
            bg = QtGui.QColor(pal["surface_1"][:7])
            bg.setAlpha(200)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(bg)
            p.drawRoundedRect(r, 3, 3)
            p.setPen(QtGui.QColor(pal["text_2"][:7]))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)

        def paint_triad(self, p: QtGui.QPainter):
            """The axis triad, bottom-left: x / y / z directions of the camera, in the axis colours."""
            m = super().viewMatrix()
            R = np.array(m.data(), dtype=np.float64).reshape(4, 4).T[:3, :3]
            o = QPointF(*getattr(self, "_triad_at", (34.0, self.height() - 34.0)))
            L = 22.0
            axes = []
            for name, vec, role in (("X", (1, 0, 0), "axis_x"), ("Y", (0, 1, 0), "axis_y"), ("Z", (0, 0, 1), "axis_z")):
                d = R @ np.array(vec, dtype=float)
                axes.append((d[2], name, d, role))
            axes.sort(key=lambda a: a[0])
            f = T.qfont("caption")
            f.setWeight(QtGui.QFont.Weight.DemiBold)
            p.setFont(f)
            bg = QtGui.QColor(self.pal["surface_1"][:7])
            bg.setAlpha(150)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(bg)
            p.drawEllipse(o, L + 9, L + 9)
            for _, name, d, role in axes:
                c = QtGui.QColor(self.colors[role])
                end = QPointF(o.x() + d[0] * L, o.y() - d[1] * L)
                pen = QtGui.QPen(c, 2.0)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                p.setPen(pen)
                p.drawLine(o, end)
                lab = QPointF(o.x() + d[0] * (L + 7), o.y() - d[1] * (L + 7))
                p.drawText(QRectF(lab.x() - 6, lab.y() - 7, 12, 14), Qt.AlignmentFlag.AlignCenter, name)

        # -------------------------------------------------------------- HUD
        def resizeEvent(self, ev):
            super().resizeEvent(ev)
            if self._auto_fit:
                self.fit()
            self.layout_hud()

        def layout_hud(self):
            m = 12
            self.overlay.setGeometry(self.rect())
            self.chip.adjustSize()
            self.chip.move(self.width() - self.chip.width() - m, m)
            narrow = self.width() < NARROW_PANE_PX
            ex = self.legend.expanded_size()
            self.legend.auto_collapse(narrow or ex.width() * ex.height() > LEGEND_MAX_FRAC * self.width() * self.height())
            # isHidden, not isVisible: a view laid out before its window shows (a candidate pane) keeps the legend
            # under the pane title instead of over it
            top = max(m + self.chip.height() + 8 if not self.chip.isHidden() else m,
                      int(getattr(self, "top_reserved", 0)))
            self.legend.move(self.width() - self.legend.width() - m, top)
            self.caption.set_compact(narrow or not CAPTION_DETAIL["on"])
            # wide pane: the triad bottom-left, the caption beside it; narrow pane: the caption takes the full width
            # and the triad sits above it
            cx = m if narrow else 80
            self.caption.set_max_width(self.width() - cx - m)
            self.caption.move(cx, self.height() - self.caption.height() - m)
            self._triad_at = ((34.0, float(self.caption.y() - 40)) if narrow and self.caption.isVisible()
                              else (34.0, self.height() - 34.0))
            self.overlay.update()

        def _caption_moved(self):
            if not getattr(self, "_hud_busy", False):
                self._hud_busy = True
                try:
                    self.layout_hud()
                finally:
                    self._hud_busy = False

        def set_caption(self, lines):
            """Lines of (text, role) segments (see Caption)."""
            self.caption.set_lines(lines or [])
            self.layout_hud()

        def set_legend(self, entries):
            self.legend.set_entries(entries)
            self.layout_hud()

    return GLView


_GLVIEW = None


def gl_view_class():
    global _GLVIEW
    if _GLVIEW is None:
        _GLVIEW = make_gl_view_class()
    return _GLVIEW


# --------------------------------------------------------------------------- #
# plate + dimensions (shared by both views)
# --------------------------------------------------------------------------- #
class _Plate:
    """The build plate under bounds: a filled square, minor / major grid lines, dimension lines + labels."""

    def __init__(self, view):
        LineItem, MeshItem, _ = items()
        self.view = view
        self.fill = MeshItem(alpha=1.0, lit=0.0, depth_value=-200, depth_test=False, depth_write=False)
        self.minor = LineItem(width=1.0, depth=False, depth_value=-190)
        self.major = LineItem(width=1.0, depth=False, depth_value=-189)
        self.dims = LineItem(width=1.0, depth=True, blend=False, depth_value=5)
        for it in (self.fill, self.minor, self.major, self.dims):
            view.addItem(it)
        self.grid: Optional[dict] = None
        self.dim_labels: list = []
        self._dims: Optional[dict] = None
        self.corner = self.nearest_corner(CAMERA_PRESETS["iso"][1])     # (sx, sy) of the Z line's corner

    def set_bounds(self, x0, x1, y0, y1, z1, *, z_plate: float = 0.0, dims: bool = True, nd: int = 1):
        g = VD.plate_grid(x0, x1, y0, y1)
        self.grid = g
        z = float(z_plate)
        quad = np.array([[g["x0"], g["y0"], z], [g["x1"], g["y0"], z], [g["x1"], g["y1"], z],
                         [g["x0"], g["y0"], z], [g["x1"], g["y1"], z], [g["x0"], g["y1"], z]], dtype=np.float32)
        self._quad = quad
        self.minor.set_data(VD.grid_segments(g, g["minor"], z, skip=g["major"]))
        self.major.set_data(VD.grid_segments(g, g["major"], z))
        self.dim_labels = []
        self._dims = None
        if dims:
            span = max(x1 - x0, y1 - y0, 1e-3)
            self._dims = dict(x0=float(x0), x1=float(x1), y0=float(y0), y1=float(y1), z1=float(z1), z=z,
                              o=0.07 * span, t=0.025 * span,
                              texts=[VD.fmt_um(x1 - x0, nd), VD.fmt_um(y1 - y0, nd), VD.fmt_um(z1, nd)])
            self._build_dims()
        else:
            self.dims.set_data(None)
        self.retint()

    def set_texts(self, texts) -> None:
        """The three dimension values (x, y, z) shown — the model view labels the FULL mesh's extents."""
        if self._dims is not None:
            self._dims["texts"] = list(texts)
            self._build_dims()

    @staticmethod
    def nearest_corner(azimuth_deg: float) -> tuple[int, int]:
        """v1.5 (B2): (sx, sy) ∈ {−1, +1}² of the plate corner nearest the camera — the euler camera sits along
        (cos az, sin az) from the centre (`GLView.fit`'s "back" vector), so the Z dimension line drawn there stands in
        front of the part and never reads as a line growing out of it."""
        a = math.radians(float(azimuth_deg))
        return (1 if math.cos(a) >= 0.0 else -1), (1 if math.sin(a) >= 0.0 else -1)

    def face(self, azimuth_deg: float) -> bool:
        """Move the Z dimension line to the corner nearest a camera at this azimuth; True when it moved."""
        c = self.nearest_corner(azimuth_deg)
        if self._dims is None or c == self.corner:
            return False
        self.corner = c
        self._build_dims()
        return True

    def _build_dims(self) -> None:
        d = self._dims
        x0, x1, y0, y1, z1, z, o, t = (d[k] for k in ("x0", "x1", "y0", "y1", "z1", "z", "o", "t"))
        sx, sy = self.corner
        cx = x1 + o if sx > 0 else x0 - o
        cy = y1 + o if sy > 0 else y0 - o
        segs = [
            # X along the front edge
            (x0, y0 - o, z), (x1, y0 - o, z), (x0, y0 - o - t, z), (x0, y0 - o + t, z),
            (x1, y0 - o - t, z), (x1, y0 - o + t, z),
            # Y along the right edge
            (x1 + o, y0, z), (x1 + o, y1, z), (x1 + o - t, y0, z), (x1 + o + t, y0, z),
            (x1 + o - t, y1, z), (x1 + o + t, y1, z),
            # Z up the plate corner nearest the camera (v1.5: it turns with the view)
            (cx, cy, 0.0), (cx, cy, z1), (cx - t, cy, z1), (cx + t, cy, z1),
        ]
        self.dims.set_data(np.array(segs, dtype=np.float32))
        tx, ty, tz = d["texts"]
        self.dim_labels = [((0.5 * (x0 + x1), y0 - o, z), tx, "dim"),
                           ((x1 + o, 0.5 * (y0 + y1), z), ty, "dim"),
                           ((cx, cy, 0.5 * z1), tz, "dim")]

    def retint(self):
        c = self.view.colors
        if self.grid is not None:
            col = np.array([T.rgbaf(c["plate"], 1.0)] * 6, dtype=np.float32)
            nrm = np.array([[0, 0, 1]] * 6, dtype=np.float32)
            self.fill.set_data(self._quad, nrm, col)
        self.minor.set_color(T.rgbaf(c["grid_minor"], 1.0))
        self.major.set_color(T.rgbaf(c["grid_major"], 1.0))
        self.dims.set_color(T.rgbaf(c["text_muted"], 1.0))


# --------------------------------------------------------------------------- #
# the model view
# --------------------------------------------------------------------------- #
def make_model_view(parent=None):
    GLView = gl_view_class()
    LineItem, MeshItem, _ = items()

    class ModelView(GLView):
        """The mesh as loaded × scale on a build plate (µm), overhang faces in the fail colour."""

        def __init__(self, parent=None):
            super().__init__("Model", parent)
            self.mesh_item = MeshItem(alpha=1.0, lit=1.0, depth_value=0)
            self.addItem(self.mesh_item)
            self.plate = _Plate(self)
            self.model: Optional[VD.ModelData] = None
            self.small = False                  # v1.6: a small view (the compare's columns)
            self.set_theme(self.theme)

        def set_small(self, on: bool) -> None:
            """v1.6 (G13): a small view labels the height only (the X and Y values sat on the model and on each
            other) and its caption is the name alone — the size goes in the pane's own text line."""
            self.small = bool(on)
            self._update_text()
            self.update()

        def clear(self):
            self.model = None
            self.plate.dim_labels = []
            self.retint()
            self.update()

        def show_model(self, md: VD.ModelData):
            self.model = md
            v, f = md.vertices, md.faces
            if len(v):
                lo, hi = v.min(axis=0), v.max(axis=0)
            else:
                lo, hi = np.array([-500.0, -500.0, 0.0]), np.array([500.0, 500.0, 500.0])
            ex = md.extents_um
            nd = VD.nd_for(max(ex))
            span = max(hi[0] - lo[0], hi[1] - lo[1], 1e-3)
            self.plate.corner = _Plate.nearest_corner(self.opts["azimuth"])
            self.plate.set_bounds(lo[0], hi[0], lo[1], hi[1], hi[2], z_plate=-0.0005 * span, nd=nd)
            # label the dimension lines with the FULL mesh's extents (the display mesh may be decimated)
            self.plate.set_texts([VD.fmt_um(val, nd) for val in ex])
            self.set_bounds([lo[0], lo[1], 0.0], [hi[0], hi[1], max(hi[2], 1e-3)])
            self.retint()
            self.set_camera(self.preset, fit=True)

        def retint(self):
            c = self.colors
            self.plate.retint()
            md = self.model
            if md is None or not len(md.faces):
                self.mesh_item.set_data(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 4)))
                self._update_text()
                return
            base = np.array(T.rgbaf(c["mesh"], 1.0), dtype=np.float32)
            fc = np.repeat(base[None, :], len(md.faces), axis=0)
            if md.face_rgba is not None and len(md.face_rgba) == len(md.faces):
                fc = np.asarray(md.face_rgba, dtype=np.float32)          # v1.0: the deviation heatmap
            elif md.mask is not None and len(md.mask) == len(md.faces):
                fc[md.mask] = np.array(T.rgbaf(c["overhang"], 1.0), dtype=np.float32)
            pos, nrm, col = mesh_arrays(md.vertices, md.faces, fc)
            self.mesh_item.set_data(pos, nrm, col)
            self._update_text()

        def _update_text(self):
            md = self.model
            self.labels = list(self.plate.dim_labels)
            if self.small:                          # v1.6 (G13): the height label only
                self.labels = self.labels[2:3]
            if md is None:
                self.set_caption([])
                self.set_legend([])
                return
            ex = md.extents_um
            nd = VD.nd_for(max(ex) if len(ex) else 0.0)
            dims = " × ".join(VD.fmt_num(v, nd) for v in ex)
            sc = f" · scale × {md.scale:.4g}" if abs(md.scale - 1.0) > 1e-12 else ""
            g = self.plate.grid or {}
            lines = [[(md.name or "model", "title"), (f" · {dims} µm (x × y × z){sc}", "mono")],
                     [(f"{md.n_faces_full:,} faces"
                       + (f" · display {md.n_faces:,} (vertex clustering; every number uses all faces)"
                          if md.decimated else "")
                       + (f" · grid {VD.fmt_num(g['major'], 0 if g['major'] >= 1 else 2)} µm" if g else ""), "body")]]
            if len(ex) == 3 and max(ex) > 0 and ex[2] == 0.0:
                lines.append([("zero height: nothing to slice", "warn")])
            if self.small:                          # v1.6 (G13): the name; the size is the pane's text line
                lines = [[(md.name or "model", "title")]]
            self.set_caption(lines)
            leg = []
            if md.legend is not None:
                self.set_legend(list(md.legend))
                return
            if md.mask is not None:
                n_below = md.n_overhang_full or 0
                leg.append(("square", self.colors["overhang"], f"below the critical angle ({n_below:,} faces)"))
                leg.append(("square", self.colors["mesh"], "supported / up-facing"))
            self.set_legend(leg)

    return ModelView(parent)


# --------------------------------------------------------------------------- #
# the build-up view
# --------------------------------------------------------------------------- #
def make_buildup_view(parent=None):
    GLView = gl_view_class()
    LineItem, MeshItem, _ = items()

    SolidItem = solid_item_class()

    class BuildupView(GLView):
        """The planned deposits of layers 0 … k (µm), layer k thick, the ghost, the status bar, the spots."""

        #: 1.9: a solid mesh of the plan has arrived (and is drawn when the switch says Solid)
        solidReady = QtCore.Signal()

        def __init__(self, parent=None):
            super().__init__("Build-up 3D", parent)
            # 1.9: the layers below k as solid slabs (one mesh per plan, drawn first: it is opaque)
            self.solid = SolidItem(depth_value=0)
            self.solid.setVisible(False)
            self.addItem(self.solid)
            self.solid_on = True                  # the workspace's Solid / Lines switch
            self.sm = None                        # buildup_solid.SolidMesh of this plan (None until built)
            self._solid_key = None                # (plan, budget, ink generation) of `sm`
            self._solid_job = None                # the tasks.ThreadJob building it
            self._solid_job_key = None
            self._solid_prog = [0, 1]             # layers done, layers (written by the job's thread)
            self._solid_err: Optional[str] = None
            self._solid_t0 = 0.0
            self.solid_build_s: Optional[float] = None    # wall seconds of the last build (the workspace's perf)
            self._ink = None                      # the colour hook: ink(k, feature) -> '#RRGGBB' | None
            self._ink_gen = 0
            self._stimer = QtCore.QTimer(self)
            self._stimer.setInterval(50)
            self._stimer.timeout.connect(self._solid_poll)
            self.below = LineItem(width=1.0, depth_value=1)
            self.current = LineItem(width=2.6, depth_value=2)
            self.track = LineItem(width=5.0, depth_value=3)
            self.runs = LineItem(width=7.0, depth_value=4)
            self.ghost = MeshItem(alpha=0.13, lit=0.55, depth_write=False, depth_value=100)
            # v1.6: what prints outside the ghost, its outline coloured by the distance from the model
            self.outside = LineItem(width=2.0, depth_value=5)
            # the reference pillar and wall beside the part, layers 0 … k, in their own colour
            self.refset = LineItem(width=1.6, depth_value=2)
            self._ref_offs = None
            for it in (self.below, self.current, self.track, self.runs, self.ghost, self.outside, self.refset):
                self.addItem(it)
            self.omap: Optional[VD.OutsideMap] = None
            self._obuild: Optional[VD.OutsideBuilder] = None
            self._otimer = QtCore.QTimer(self)
            self._otimer.setSingleShot(True)
            self._otimer.timeout.connect(self._outside_step)
            self.plate = _Plate(self)
            self.pd: Optional[VD.PlanData] = None
            self.bb: Optional[VD.BuildupBuffers] = None
            self.k = 0
            self.stride = 1
            self.show_ghost = True
            self.spots: list = []
            self.info: dict = {}
            self._stride_loaded: Optional[int] = None
            self._ghost_ok = False
            self._partial = None              # v1.0 print playback: layer k printed so far (GL_LINES, µm) or None
            self._nozzle = None
            rend = (gl_status().renderer or "").lower()
            self.budget = (VD.SOFT_GL_MAX_VERTICES if any(r in rend for r in VD.SOFT_RENDERERS)
                           else VD.GL_MAX_VERTICES)
            from . import buildup_solid as BS
            self.solid_budget = (BS.SOFT_SOLID_MAX_VERTICES if any(r in rend for r in VD.SOFT_RENDERERS)
                                 else BS.SOLID_MAX_VERTICES)
            self.set_theme(self.theme)

        # ------------------------------------------------------------- data
        def clear(self):
            self._solid_drop()
            self.pd = self.bb = None
            self._partial, self._nozzle = None, None
            self.spots, self.info, self.labels = [], {}, []
            for it in (self.below, self.current, self.track, self.runs, self.outside, self.refset):
                it.set_data(None)
            self._ref_offs = None
            self.ghost.setVisible(False)
            self._outside_reset()
            self._stride_loaded = None
            self.set_caption([])
            self.set_legend([])
            self.update()

        def set_plan(self, pd: VD.PlanData, keep_camera: bool = False):
            """A plan to build up (keep_camera: the same plan re-shown — the user's camera stays)."""
            if self.pd is None or pd.plan is not self.pd.plan:
                self._solid_drop()                       # 1.9: a new plan, a new solid (the same plan keeps its own)
            self.pd = pd
            self.bb = pd.buildup()
            d = self.bb.data
            x0, x1, y0, y1 = d.bounds_um
            rg = pd.ref_gl()
            if rg is not None:                           # the reference set: drawn, and inside the plate
                self.refset.set_data(rg[0], T.rgbaf(self.colors["ref_set"], 1.0))
                self._ref_offs = rg[1]
                bx = pd.ref["box_um"]
                x0, x1, y0, y1 = min(x0, bx[0]), max(x1, bx[1]), min(y0, bx[2]), max(y1, bx[3])
            else:
                self.refset.set_data(None)
                self._ref_offs = None
            span = max(x1 - x0, y1 - y0, 1e-3)
            self._pad = 0.06 * span
            self._bar_xy = (x1 + self._pad, y1 + self._pad)
            ztop = max(d.z_top_um, d.n_layers * d.dz_um, 1e-3)
            self.plate.corner = _Plate.nearest_corner(self.opts["azimuth"])
            self.plate.set_bounds(x0, x1, y0, y1, ztop, z_plate=-0.5 * d.dz_um, nd=VD.nd_for(span))
            self.set_bounds([x0, y0, 0.0], [x1 + self._pad, y1 + self._pad, ztop])
            self._stride_loaded = None
            g = d.ghost
            self._ghost_ok = g is not None
            self._ghost_geom = None
            if g is not None:
                v = np.column_stack([g["x"], g["y"], g["z"]]).astype(np.float64)
                f = np.column_stack([g["i"], g["j"], g["k"]]).astype(np.int64)
                self._ghost_geom = (v, f)
            self.ghost.setVisible(self.show_ghost and self._ghost_ok)
            self._outside_reset()
            self.retint()
            self.set_layer(0, force=True)
            self._outside_start()
            if self.solid_on:
                self._solid_start()
            if keep_camera and not self._auto_fit:
                self.update()
            else:
                self.set_camera(self.preset, fit=True)

        def set_layer(self, k: int, force: bool = False):
            if self.bb is None:
                return
            k = int(min(max(k, 0), max(self.bb.n - 1, 0)))
            if k == self.k and not force:
                return
            self.k = k
            s = self.bb.pick_stride(k, self.budget)
            if s != self._stride_loaded:
                v, _, _ = self.bb.buffer(s)
                self.below.set_data(v, self.bb.colors(s, self.colors))
                self._stride_loaded = s
            self.stride = s
            _, _, offs = self.bb.buffer(s)
            self.below.count = int(offs[k])
            sev = self.bb.data.status[k] if self.bb.n else "ok"
            col = self.colors[sev] if sev in ("warn", "fail") else self.colors["layer_current"]
            ink = getattr(self.pd, "ink", None)
            if ink is not None:                          # 1.9 (C2 / C3): layer k in the colour of its ink
                col = ink.color_at(k, self.colors) or col
            self._cur_col = T.rgbaf(col, 1.0)
            segs = self._partial if self._partial is not None else self.bb.layer_segments(k)
            self.current.set_data(segs, self._cur_col)
            self._partial_k = k if self._partial is not None else None
            if self.omap is not None:                    # v1.6: the measured layers up to k (a prefix)
                self.outside.count = self.omap.count(k)
            if self._ref_offs is not None:               # the reference set of layers 0 … k
                self.refset.count = int(self._ref_offs[min(k + 1, len(self._ref_offs) - 1)])
            self._solid_apply()                          # 1.9: the solid's prefix and cut follow k
            self._status_bar()
            self.info = self.bb.info(k, s)
            self._update_text()
            self.update()

        def set_zscale(self, zs: float, refit: bool = True):
            super().set_zscale(zs, refit)
            self._update_text()

        def set_partial(self, segs, nozzle=None):
            """v1.0 print playback: layer k shows only what is printed so far (`segs`, GL_LINES µm) and the nozzle;
            None = the whole layer again.  v1.1 A4: on the same layer only layer k's vertices and the nozzle label
            change (the layers below, the status bar and the captions are not rebuilt per frame)."""
            self._partial = None if segs is None else np.asarray(segs, dtype=np.float32).reshape(-1, 3)
            self._nozzle = nozzle if segs is not None else None
            if self.bb is None:
                return
            if segs is not None and getattr(self, "_partial_k", None) == self.k and hasattr(self, "_cur_col"):
                self.current.set_data(self._partial, self._cur_col)
                labels = [lb for lb in self.labels if lb[1] != "nozzle"]
                if self._nozzle is not None:
                    labels.append((tuple(self._nozzle), "nozzle", "marker"))
                self.labels = labels
                self.update()
                return
            self.set_layer(self.k, force=True)

        def set_spots(self, spots: Sequence):
            self.spots = list(spots or [])
            self._update_text()
            self.update()

        def set_ghost(self, on: bool):
            self.show_ghost = bool(on)
            self.ghost.setVisible(self.show_ghost and self._ghost_ok)
            self.outside.setVisible(self.show_ghost and self.omap is not None)
            self._outside_start()
            self._update_text()
            self.update()

        # ------------------------------------------------- 1.9: the layers below k as one solid
        def solid_shown(self) -> bool:
            """True when the layers below k are drawn as the solid (the switch says Solid and the mesh is there)."""
            return bool(self.solid_on and self.sm is not None and self.bb is not None)

        def solid_building(self) -> bool:
            return self._solid_job is not None and self._solid_job.running

        def set_solid(self, on: bool):
            """The Solid / Lines switch: Solid draws the layers below k as solid slabs (built once per plan, in the
            background — the lines stand in until it is there); Lines draws them as tool-path lines."""
            self.solid_on = bool(on)
            if self.solid_on:
                self._solid_start()
            self._solid_apply()
            self._update_text()
            self.update()

        def set_ink_colors(self, ink=None):
            """The solid's colour hook: `ink(k, feature)` → '#RRGGBB' (that feature's ink on layer k) or None (today's
            colour); feature = the plan's `Column` or `PathFeature`.  None = today's colours everywhere.  Parts of
            different colours never merge, so a new hook builds the solid again (in the background)."""
            self._ink = ink
            self._ink_gen += 1
            self._solid_drop()
            if self.solid_on and self.pd is not None:
                self._solid_start()
            self._solid_apply()
            self._update_text()
            self.update()

        def _solid_want(self):
            pd = self.pd
            return None if pd is None else (id(pd.plan), int(self.solid_budget), self._ink_gen)

        def _solid_start(self):
            """Build the solid of this plan on a thread of its own (once: a mesh for this plan is kept)."""
            key = self._solid_want()
            if key is None or self.bb is None or self.bb.n == 0:
                return
            if self.sm is not None and self._solid_key == key:
                return
            if self._solid_job is not None and self._solid_job_key == key and self._solid_job.running:
                return
            self._solid_cancel()
            import time
            from .buildup_solid import build_solid
            from .tasks import ThreadJob
            prog = [0, max(1, int(self.bb.n))]

            def progress(done, total, prog=prog):
                prog[0], prog[1] = int(done), int(total)
            self._solid_prog = prog
            self._solid_err = None
            self._solid_t0 = time.perf_counter()
            self._solid_job = ThreadJob(build_solid, self.pd.plan, list(self.bb.data.status), ink=self._ink,
                                        budget=int(self.solid_budget), progress=progress, name="ajslice-gui-solid")
            self._solid_job_key = key
            self._stimer.start()

        def _solid_cancel(self):
            job, self._solid_job = self._solid_job, None
            self._stimer.stop()
            if job is not None and job.running:
                job.cancel()
            return job

        def _solid_drop(self):
            """Forget the solid (a new plan or a new colour hook): the build stops, the mesh is let go."""
            self._solid_cancel()
            self.sm, self._solid_key, self._solid_err = None, None, None
            z3 = np.zeros((0, 3), dtype=np.float32)
            self.solid.set_data(z3, z3, np.zeros((0, 4), dtype=np.float32))
            self.solid.setVisible(False)

        def shutdown_solid(self, wait_s: Optional[float] = None):
            """The window closes: the build is cancelled and waited for (at most `tasks.SHUTDOWN_WAIT_S`)."""
            from .tasks import SHUTDOWN_WAIT_S
            job = self._solid_cancel()
            if job is not None:
                job.join(SHUTDOWN_WAIT_S if wait_s is None else float(wait_s))

        def _solid_poll(self):
            job = self._solid_job
            if job is None:
                self._stimer.stop()
                return
            if job.running:
                self._update_text()                      # the caption's "building the solid … %"
                return
            import time
            self._stimer.stop()
            self._solid_job = None
            sm = None
            try:
                sm = job.future.result()
            except BaseException as exc:                 # noqa: BLE001 — a cancelled build shows nothing
                from .buildup_solid import SolidCancelled
                from .tasks import JobCancelled
                if not isinstance(exc, (SolidCancelled, JobCancelled)):
                    log.warning("the build-up solid could not be built: %s", exc, exc_info=exc)
                    self._solid_err = f"{exc.__class__.__name__}: {exc}"
                    self._update_text()
            if sm is None or self._solid_job_key != self._solid_want():
                return
            from .buildup_solid import solid_colors
            self.solid_build_s = time.perf_counter() - self._solid_t0
            self.sm, self._solid_key = sm, self._solid_job_key
            self.solid.set_data(sm.pos, sm.nrm, solid_colors(sm, self.colors))
            self._solid_apply()
            self._update_text()
            self.update()
            self.solidReady.emit()

        def _solid_apply(self):
            """Solid or lines for the layers below k: the solid's prefix (prisms with a layer below k), cut at k."""
            on = self.solid_shown()
            self.solid.setVisible(on)
            self.below.setVisible(not on)
            if not on:
                return
            sm, c = self.sm, self.colors
            self.solid.count = sm.below_vertices(self.k)
            self.solid.zcut = float(self.k) * sm.dz_um
            self.solid.ztop = float(self.bb.data.z_top_um)            # the lines' grade, over the same top
            self.solid.lo = T.rgbaf(c["deposit_low"], 1.0)
            self.solid.hi = T.rgbaf(c["deposit"], 1.0)

        def solid_line(self) -> tuple[str, str]:
            """The caption's line for the solid: (text, role); ("", "") with Lines or before a plan."""
            if not self.solid_on or self.bb is None or self.bb.n == 0:
                return "", ""
            if self.sm is not None:
                sm = self.sm
                txt = (f"solid: {sm.n_prisms:,} prisms from {sm.n_parts:,} layer footprints at the bead width"
                       f" ({sm.n_merged:,} merged into the layer below), {sm.n_vertices:,} vertices")
                if sm.stride > 1:
                    return txt + " · display simplified: " + "; ".join(sm.notes), "warn"
                return txt, "body"
            if self.solid_building():
                done, total = self._solid_prog
                return (f"building the solid … {100.0 * done / max(total, 1):.0f} % (lines meanwhile)", "body")
            if self._solid_err:
                return f"the solid could not be built, lines shown ({self._solid_err})", "warn"
            return "", ""

        # ------------------------------------------------- v1.6: outside the model
        def _outside_reset(self):
            self._otimer.stop()
            self.omap, self._obuild = None, None
            self.outside.set_data(None)
            self.outside.setVisible(False)

        def _outside_start(self):
            """Measure what prints outside the model's skin, between frames (only while the ghost is shown)."""
            if self.pd is None or not self.show_ghost or not self._ghost_ok or self.omap is not None:
                return
            if self._obuild is None:
                self._obuild = self.pd.outside_builder()
            if not self._otimer.isActive():
                self._otimer.start(0)

        def _outside_step(self):
            b = self._obuild
            if b is None or self.pd is None:
                return
            try:
                done = b.step(VD.OUTSIDE_STEP_S)
            except Exception as exc:                     # never fatal: the build-up stands without the map
                log.warning("outside map failed: %s", exc, exc_info=True)
                self._obuild = None
                return
            if not done:
                if self.show_ghost:
                    self._otimer.start(0)
                self._update_text()
                return
            self.omap = b.result()
            self.outside.set_data(self.omap.pts, self.omap.colors(self.colors))
            self.outside.count = self.omap.count(self.k)
            self.outside.setVisible(self.show_ghost)
            self._update_text()
            self.update()

        def _status_bar(self):
            d = self.bb.data
            from ..preview.buildup import status_runs
            rx, ry = self._bar_xy
            ztop = max(d.n_layers * d.dz_um, float(d.z_top_um) if getattr(d, "z_layer_um", None) is not None
                       else 0.0, 1e-3)
            self.track.set_data(np.array([[rx, ry, 0.0], [rx, ry, ztop]], dtype=np.float32),
                                T.rgbaf(self.colors["status_track"], 1.0))
            segs, cols = [], []
            for (a, b, s) in status_runs(d.status, self.k):
                segs += [(rx, ry, VD.layer_z_um(d, a)), (rx, ry, VD.layer_z_um(d, b) + d.dz_um)]
                c = T.rgbaf(self.colors[s], 1.0)
                cols += [c, c]
            if segs:
                self.runs.set_data(np.array(segs, dtype=np.float32), np.array(cols, dtype=np.float32))
            else:
                self.runs.set_data(None)

        def retint(self):
            c = self.colors
            self.plate.retint()
            if self.bb is not None and self._stride_loaded is not None:
                self.below.set_color(self.bb.colors(self._stride_loaded, c))
            if self._ghost_ok and self._ghost_geom is not None:
                v, f = self._ghost_geom
                fc = np.repeat(np.array(T.rgbaf(c["ghost"], 1.0), dtype=np.float32)[None, :], len(f), axis=0)
                pos, nrm, col = mesh_arrays(v, f, fc, crease_deg=50.0)
                self.ghost.set_data(pos, nrm, col)
            if getattr(self, "omap", None) is not None:
                self.outside.set_color(self.omap.colors(c))
            if getattr(self, "_ref_offs", None) is not None:
                self.refset.set_color(T.rgbaf(c["ref_set"], 1.0))
            if getattr(self, "sm", None) is not None:
                from .buildup_solid import solid_colors
                self.solid.set_colors(solid_colors(self.sm, c))
            if self.bb is not None:
                self.set_layer(self.k, force=True)

        def set_theme(self, theme: str):
            super().set_theme(theme)

        def _update_text(self):
            pal = self.pal
            if self.bb is None:
                self.set_caption([])
                self.set_legend([])
                return
            d = self.bb.data
            info = self.info or {}
            k = self.k
            zt = d.dz_um
            labels = list(self.plate.dim_labels)
            cc = self.colors
            if self.bb.n == 0:
                # a plan with no layers (a zero-height mesh): say so, draw the plate (and the ghost) only
                self.labels = labels
                lines = [[("Nothing to print", "title"), (" — the plan has no layers", "body")],
                         [("a zero-height model gives no layer to slice", "body")]]
                if self.show_ghost and d.ghost is not None:
                    lines.append([(f"ghost {d.ghost['n_faces']:,} faces", "body")])
                self.set_caption(lines)
                self.set_legend([("fill", cc["ghost"], "ghost: the scaled STL")]
                                if self.show_ghost and d.ghost is not None else [])
                return
            rx, ry = self._bar_xy
            zk = VD.layer_z_um(d, k)
            labels.append(((rx, ry, zk), f"layer {k:,}", "marker"))   # v1.6 (G14)
            if self._nozzle is not None:
                labels.append((tuple(self._nozzle), "nozzle", "marker"))
            for i, sp in enumerate(self.spots, 1):
                x, y = sp.xy_mm
                labels.append(((x * 1000.0, y * 1000.0, zk), str(i), "spot"))
            self.labels = labels
            c = info.get("counts", {"ok": 0, "warn": 0, "fail": 0})
            line1 = [(f"Layers 0–{k:,}", "title"), (f" · {zt:g} µm layers (est.)", "body")]   # v1.3
            if self.zscale != 1:
                line1.append((f" · Z × {self.zscale:g} (display only)", "accent"))
            shade = ("each in its ink's colour" if getattr(self.pd, "ink", None) is not None else "grey")
            lines = [line1,
                     [(f"layers 0–{k:,}: ", "body"), seg_status("fail", f"FAIL {c['fail']:,}"), (" · ", "body"),
                      seg_status("warn", f"WARN {c['warn']:,}"), (f" · ok {c['ok']:,} ({shade}, darker = lower)",
                                                                   "body")]]
            note = info.get("note") or ""
            extra = []
            if info.get("thinned"):
                extra.append((note, "warn"))
            elif note:
                extra.append((note, "body"))
            if self.show_ghost and d.ghost is not None:
                g = d.ghost
                gtxt = (f"ghost {g['n_faces']:,} of {g['n_faces_full']:,} faces" if g["n_faces"] < g["n_faces_full"]
                        else f"ghost {g['n_faces']:,} faces")
                extra.append(((" · " if extra else "") + gtxt, "body"))
            if extra:
                lines.append(extra)
            ol = self.outside_line()                     # v1.6: what prints outside the model (est.)
            if ol:
                lines.append([(ol, "body")])
            ink = getattr(self.pd, "ink", None)
            if ink is not None:                          # 1.9 (C2 / C3): the run of layer k, the order in words
                lines.insert(1, [(ink.run_line(k), "accent")])
                lines.append([(ink.order_line(), "body")])
            sl, srole = self.solid_line()                # 1.9 (B5): the solid (or its build)
            if sl:
                lines.append([(sl, srole)])
            self.set_caption(lines)
            sk = d.status[k] if 0 <= k < len(d.status) else "ok"
            solid = self.solid_shown()
            below = ("fill", "printed layers below this one (solid, bead width)") if solid else \
                ("line", "printable layers below this one")
            if ink is not None:
                leg = [("thick", ink.color_at(k, cc) or cc["layer_current"], f"layer {k:,} (on the slider)")]
                leg += ink.legend(cc, k)
            else:
                leg = [("thick", cc["layer_current"] if sk not in ("warn", "fail") else cc[sk],
                        f"layer {k:,} (on the slider)"),
                       (below[0], cc["deposit"], below[1])]
            if ink is None and any(d.status[j] == "warn" for j in range(min(k, len(d.status)))):
                leg.append((below[0], cc["warn_below"], "WARN layers below this one"))
            if ink is None and any(d.status[j] == "fail" for j in range(min(k, len(d.status)))):
                leg.append((below[0], cc["fail_below"], "FAIL layers below this one"))
            leg.append(("thick", cc["status_track"], "status bar: WARN / FAIL runs up to this layer"))
            if self._ref_offs is not None and self.refset.drawn():
                leg.append(("line", cc["ref_set"], "reference set"))
            if self.show_ghost and d.ghost is not None:
                leg.append(("fill", cc["ghost"], "ghost: the scaled STL"))
            om = self.omap
            if self.show_ghost and om is not None and len(om.pts):
                leg.append(("ramp", f"{cc['outside_low']}>{cc['outside_high']}",
                            f"printed outside the ghost, 0–{om.scale_um:,.0f} µm out (est.)"))
            if self.spots:
                leg.append(("badge", cc["fail"], f"overhang spots of layer {k:,} (numbered)"))
            self.set_legend(leg)

        def outside_line(self) -> str:
            """v1.6: the caption's line for what prints outside the model's skin ("" with the ghost off)."""
            if not self.show_ghost or self.pd is None:
                return ""
            om = self.omap
            if om is None:
                b = self._obuild
                if b is None:
                    return ""
                done, total = b.progress
                return f"measuring what prints outside the model … {100.0 * done / max(total, 1):.0f} %"
            po, lu = om.printed_outside, om.left_unprinted
            if po is None:
                return ""
            every = f", every {VD.ordinal(om.stride)} layer" if om.stride > 1 else ""
            if not len(om.pts):
                return (f"nothing prints outside the model · {VD.fmt_num(100.0 * lu, 0)} % of it unprinted "
                        f"(est.{every})")
            # 1.9: the share of what prints (at most 100 %); was the area outside ÷ the model's ("1698 %" on a
            # thickened lattice)
            return (f"{VD.fmt_num(100.0 * om.outside_share, 0)} % of the print lies outside the model, up to "
                    f"{om.largest_um:,.0f} µm · {VD.fmt_num(100.0 * lu, 0)} % unprinted (est.{every})")

    return BuildupView(parent)


# --------------------------------------------------------------------------- #
# no OpenGL
# --------------------------------------------------------------------------- #
class GLFallback(QtWidgets.QFrame):
    """What a 3D pane shows when no OpenGL context can be made: one plain sentence, the reason, no crash."""

    def __init__(self, title: str, reason: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("wsFallback")
        self.title = title
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(24, 24, 24, 24)
        lay.addStretch(1)
        self.icon = QtWidgets.QLabel(self)
        self.icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.icon)
        self.msg = QtWidgets.QLabel("3D views need OpenGL 2.1 — the 2D layer view still works", self)
        self.msg.setObjectName("wsFallbackTitle")
        self.msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.msg.setWordWrap(True)
        lay.addWidget(self.msg)
        self.detail = QtWidgets.QLabel(reason or "", self)
        self.detail.setProperty("role", "caption")
        self.detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detail.setWordWrap(True)
        lay.addWidget(self.detail)
        lay.addStretch(1)
        self.chip = Chip(title, self)
        self.set_theme(T.DEFAULT_THEME)

    def set_theme(self, theme: str):
        from .icons import pixmap
        pal = T.palette(theme)
        self.icon.setPixmap(pixmap("monitor", 32, pal["text_muted"]))

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.chip.adjustSize()
        self.chip.move(self.width() - self.chip.width() - 12, 12)


__all__ = ["gl_status", "set_gl_status", "GLStatus", "make_model_view", "make_buildup_view", "GLFallback",
           "CAMERA_PRESETS", "Z_SCALES", "Legend", "Caption", "Chip", "draw_swatch", "status_html", "html_esc",
           "seg_status", "NARROW_PANE_PX"]
