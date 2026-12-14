"""
ajslice.gui.buildup_solid — the build-up view's printed layers as ONE solid mesh per plan (Tartnik 1.9).

What the mesh is (display only: the plan, every count and every export are unchanged):

* each printed layer's footprint, drawn the way the 2D view's *Bead width* and the print playback draw a bead: a path
  as its polyline (bulges expanded, `frames.path_polyline`) buffered to half its bead width at the stack height under
  it (`model.bead_width_at_mm` at `coverage.bead_layers`; without a width table the one line width), a pillar Arc as
  the disc it prints (`model.printed_arc_radius_for`, the radius the checks and the playback use); a drop that growth
  matching leaves out is not drawn, a repeat of a path on its own layer adds nothing;
* a layer's footprint is the union of its beads (one union per ink colour, below), cut into its separate parts; each
  part stands from the layer's bottom (k × layer height, where the line build-up draws layer k) to its top;
* a part repeated unchanged on consecutive layers — the same outline on a 10 nm grid, the same layer status, the same
  ink colour — is ONE prism from the first layer's bottom to the last layer's top (a straight pillar is one cylinder);
* caps are triangulated (shapely's constrained Delaunay); the sides are shaded smooth across a ring corner that turns
  by less than `CREASE_DEG` (discs read round) and flat at sharper corners.

The triangles are ordered by each prism's first layer, so the prisms that hold a layer below k are a prefix of the
buffer (`offs[k]` vertices).  The view draws that prefix and its shader lowers every vertex above k × layer height to
that height: a prism the slider cuts through ends at the cut, with its cap.  One mesh per plan, built once off the GUI
thread, nothing rebuilt when the slider moves.

When the prisms would hold more vertices than the view's budget, every s-th layer's footprint stands for the s layers
from it (s = the smallest of `viewdata.STRIDES` that fits) and the mesh says so in `notes`.

Colours: a hook gives each feature on a layer an ink colour, ``ink(k, feature) -> '#RRGGBB' | None`` (feature = the
`model.Column` or `model.PathFeature`); parts of different colours never merge.  None (the default) = today's colours:
printable layers graded from `deposit_low` (bottom) to `deposit` (top) like the lines, WARN / FAIL layers in their
below-k shades.  `solid_colors` turns them into per-vertex RGBA.

Qt-free (numpy + shapely).  `cancel_token` (anything with ``is_set()``, e.g. `gui.tasks.CancelToken`) is looked at
between layers and between the stages; a set token raises `SolidCancelled`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np

from . import tokens as T
from .viewdata import STRIDES

#: vertices of the solid on a hardware OpenGL / on a software one (Mesa llvmpipe, …): above it every s-th layer's
#: footprint stands for s layers (display budget, ours [ASSUMED]; a line build-up of 1.5 M / 300,000 vertices is the
#: neighbour's budget, `viewdata.GL_MAX_VERTICES`)
SOLID_MAX_VERTICES = 3_000_000
SOFT_SOLID_MAX_VERTICES = 600_000
#: sides of a printed disc: as many as keep its sagitta within the display tolerance, between these bounds (display
#: only, ours [ASSUMED])
DISC_SIDES_MIN = 8
DISC_SIDES_MAX = 24
#: a ring corner that turns by less than this is shaded smooth (display only, ours [ASSUMED]; `viewdata.shading_normals`
#: uses 40°)
CREASE_DEG = 40.0
#: outlines are compared on this grid (mm): equal on it = the same part (10 nm, far below any bead; display only,
#: ours [ASSUMED])
GRID_MM = 1e-5
#: display tolerance = the plan's span / this, at least 0.05 µm (the line build-up uses span / 3000; display only,
#: ours [ASSUMED])
TOL_DIVISOR = 1500.0

_SEV = ("ok", "warn", "fail")


class SolidCancelled(BaseException):
    """The build was cancelled (its cancel token was set): no mesh.  A BaseException, as `gui.tasks.JobCancelled`, so
    an ``except Exception`` in the work never swallows it."""


@dataclass
class SolidMesh:
    """One plan's printed layers as unindexed triangles (µm), ordered by each prism's first layer."""
    name: str
    n_layers: int
    dz_um: float
    stride: int                     # 1 = every layer; s = every s-th layer's footprint stands for s layers
    pos: np.ndarray                 # (V, 3) float32 µm
    nrm: np.ndarray                 # (V, 3) float32 unit normals
    tri_prism: np.ndarray           # (V // 3,) int32: the prism of each triangle
    k0: np.ndarray                  # (P,) int32: the prism's first layer
    k1: np.ndarray                  # (P,) int32: one past the last layer it stands for
    status: list                    # (P,) 'ok' | 'warn' | 'fail' (the layer status of its layers)
    ink: list                       # (P,) the hook's colour, None = today's colour
    offs: np.ndarray                # (n_layers + 1,) int64: the prisms with a layer below k = pos[:offs[k]]
    n_parts: int                    # footprint parts over the drawn layers before merging (= prisms if none merged)
    n_parts_all: int                # footprint parts over every layer
    tol_um: float                   # display tolerance of the outlines
    disc_sides: int
    z_top_um: float
    notes: list = field(default_factory=list)

    @property
    def n_vertices(self) -> int:
        return int(len(self.pos))

    @property
    def n_prisms(self) -> int:
        return int(len(self.k0))

    @property
    def n_merged(self) -> int:
        """Footprint parts that went into a prism below them instead of a prism of their own."""
        return int(self.n_parts - self.n_prisms)

    def below_vertices(self, k: int) -> int:
        """Vertices the view draws for layers 0 … k − 1."""
        return int(self.offs[int(min(max(k, 0), self.n_layers))])


def _status_list(status: Optional[Sequence], n: int) -> list:
    out = ["ok"] * n
    for k, s in enumerate(list(status or [])[:n]):
        v = str(getattr(s, "value", s) or "ok").lower()
        out[k] = v if v in _SEV else "ok"
    return out


def _stop(token: Any) -> None:
    if token is not None and token.is_set():
        raise SolidCancelled()


def _features(plan: Any, n: int) -> tuple[list, list]:
    """(printed drops by layer: (x, y, printed radius mm, column), paths by layer: path features) of `plan`."""
    from ..model import printed_arc_radius_for
    p = plan.profile
    discs: list = [[] for _ in range(n)]
    for c in plan.columns:
        r0 = float(c.radius_mm)
        for (k, x, y) in c.centers:
            # a drop growth matching leaves out (extra_drops[k] = -1) is not printed (buildup.build_buildup_data)
            if 0 <= k < n and int(c.extra_drops.get(k, 0)) > -1:
                r = c.radius_at(k) if c.radii else r0
                discs[k].append((float(x), float(y), float(printed_arc_radius_for(p, r)), c))
    paths: list = [[] for _ in range(n)]
    for pf in plan.paths:
        if 0 <= pf.k < n and int(getattr(pf, "repeat", 0) or 0) == 0:
            paths[pf.k].append(pf)
    return discs, paths


def _disc_sides(radii: np.ndarray, tol_mm: float) -> int:
    """Sides of a disc of the median printed radius whose sagitta stays within `tol_mm` (a multiple of 4)."""
    if not len(radii):
        return DISC_SIDES_MIN
    r = float(np.median(radii))
    if r <= tol_mm or r <= 0:
        return DISC_SIDES_MIN
    n = math.pi / math.acos(max(-1.0, 1.0 - tol_mm / r))
    n = int(min(max(math.ceil(n), DISC_SIDES_MIN), DISC_SIDES_MAX))
    return int(4 * math.ceil(n / 4))


def _union_parts(g: np.ndarray) -> np.ndarray:
    """The separate parts of the union of `g` (polygons): only the groups that touch are united (an STRtree finds them,
    their connected groups are united one by one); a polygon that touches no other is a part as it is."""
    import shapely
    n = len(g)
    if n <= 1:
        return np.asarray(g, dtype=object)
    a, b = shapely.STRtree(g).query(g, predicate="intersects")
    m = a != b
    if not m.any():
        return np.asarray(g, dtype=object)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    nc, lab = connected_components(coo_matrix((np.ones(int(m.sum())), (a[m], b[m])), shape=(n, n)), directed=False)
    cnt = np.bincount(lab, minlength=nc)
    out = list(g[cnt[lab] == 1])
    for c in np.flatnonzero(cnt > 1):
        out.extend(shapely.get_parts(shapely.union_all(g[lab == c])))
    return np.array(out, dtype=object)


def layer_parts(plan: Any, *, ink: Optional[Callable[[int, Any], Optional[str]]] = None,
                tol_um: Optional[float] = None, cancel_token: Any = None,
                progress: Optional[Callable[[int, int], None]] = None) -> dict:
    """Every layer's footprint parts: {'parts': per layer [(key, polygon (mm), vertices, holes, ink)], 'tol_um',
    'disc_sides'}.  The key is the part's outline on the `GRID_MM` grid (holes, coordinate bytes): equal keys =
    the same part."""
    import shapely
    from ..model import bead_width_at_mm
    from ..preview.coverage import bead_layers
    from ..preview.frames import path_polyline
    p = plan.profile
    n = max(int(plan.n_layers), 0)
    discs, paths = _features(plan, n)
    _stop(cancel_token)
    lines: list = [[] for _ in range(n)]
    xs, ys = [], []
    for k in range(n):
        for (x, y, r, _c) in discs[k]:
            xs += [x - r, x + r]
            ys += [y - r, y + r]
        for pf in paths[k]:
            a = np.asarray(path_polyline(pf), dtype=float)
            lines[k].append(a)
            if len(a):
                xs += [float(a[:, 0].min()), float(a[:, 0].max())]
                ys += [float(a[:, 1].min()), float(a[:, 1].max())]
    span_mm = max((max(xs) - min(xs)) if xs else 0.0, (max(ys) - min(ys)) if ys else 0.0, 1e-6)
    if tol_um is None:
        tol_um = max(0.05, 1000.0 * span_mm / TOL_DIVISOR)
    tol = float(tol_um) / 1000.0
    radii = np.array([d[2] for L in discs for d in L], dtype=float)
    sides = _disc_sides(radii, tol)
    q_disc = max(1, sides // 4)
    q_path = max(2, q_disc // 2)
    tab = bool(p.width_table())
    lw = float(p.line_width_mm)
    memo: dict = {}                 # the stack heights of a plan built directly (this thread's own)
    out: list = []
    for k in range(n):
        _stop(cancel_token)
        geoms, cols = [], []
        if discs[k]:
            d = discs[k]
            pts = shapely.points(np.array([[x, y] for (x, y, _r, _c) in d], dtype=float))
            geoms += list(shapely.buffer(pts, np.array([r for (_x, _y, r, _c) in d], dtype=float), quad_segs=q_disc))
            cols += [ink(k, c) if ink is not None else None for (_x, _y, _r, c) in d]
        for pf, a in zip(paths[k], lines[k]):
            if len(a) < 2:
                continue
            w = float(bead_width_at_mm(p, bead_layers(plan, pf, k, memo=memo))) if tab else lw
            ln = shapely.simplify(shapely.linestrings(a), tol, preserve_topology=False)
            geoms.append(shapely.buffer(ln, w / 2.0, quad_segs=q_path, cap_style="round", join_style="round"))
            cols.append(ink(k, pf) if ink is not None else None)
        parts: list = []
        garr = np.array(geoms, dtype=object)
        for col in sorted(set(cols), key=lambda c: "" if c is None else str(c)):
            g = garr[np.array([cc == col for cc in cols], dtype=bool)] if len(garr) else garr
            g = g[~shapely.is_empty(g)] if len(g) else g
            if not len(g):
                continue
            pieces = _union_parts(g)
            pieces = pieces[(shapely.get_type_id(pieces) == 3) & (shapely.area(pieces) > 0.0)]
            if not len(pieces):
                continue
            pieces = shapely.normalize(shapely.simplify(pieces, tol, preserve_topology=True))
            nh = shapely.get_num_interior_rings(pieces)
            nc = shapely.get_num_coordinates(pieces)
            q = np.round(shapely.get_coordinates(pieces) / GRID_MM).astype(np.int64)
            for poly, qq, h, c in zip(pieces, np.split(q, np.cumsum(nc)[:-1]), nh, nc):
                parts.append(((int(h), qq.tobytes()), poly, int(c) - 1 - int(h), int(h), col))
        out.append(parts)
        if progress is not None:
            progress(k + 1, n)
    return {"parts": out, "tol_um": float(tol_um), "disc_sides": int(sides)}


def merge_runs(parts: Sequence[Sequence], status: Sequence[str], stride: int = 1) -> list:
    """Prisms from the layers' parts: [k0, k1, layer, index of the part on it] — one per run of consecutive drawn
    layers (every `stride`-th) whose part has the same key, status and ink; k1 = one past the last layer it stands for."""
    n = len(parts)
    s = max(1, int(stride))
    runs: list = []
    open_: dict = {}
    for k in range(0, n, s):
        nxt: dict = {}
        top = min(n, k + s)
        for i, (key, _poly, _nv, _nh, col) in enumerate(parts[k]):
            rk = (key, status[k], col)
            if rk in nxt:                                # the same part twice on one layer (cannot after a union)
                continue
            j = open_.get(rk)
            if j is not None:
                runs[j][1] = top
            else:
                runs.append([k, top, k, i])
                j = len(runs) - 1
            nxt[rk] = j
        open_ = nxt
    return runs


def _estimate(parts: Sequence[Sequence], runs: Sequence) -> int:
    """Vertices of `runs` as prisms: 6 per side edge + 2 caps of (vertices + 2·holes − 2) triangles."""
    v = 0
    for (_k0, _k1, k, i) in runs:
        _key, _poly, nv, nh, _c = parts[k][i]
        v += 6 * nv + 6 * max(nv + 2 * nh - 2, 1)
    return v


def pick_stride(parts: Sequence[Sequence], status: Sequence[str], budget: int) -> tuple[int, list]:
    """The smallest stride of `viewdata.STRIDES` whose prisms fit `budget` vertices, and those prisms."""
    runs: list = []
    for s in STRIDES:
        runs = merge_runs(parts, status, s)
        if _estimate(parts, runs) <= budget or s >= max(1, len(parts)):
            return s, runs
    return STRIDES[-1], runs


def _sides(polys: np.ndarray, z0: np.ndarray, z1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Side walls of the prisms (exteriors counter-clockwise, holes clockwise): (positions (T, 3, 3), normals
    (T, 3, 3), prism of each triangle (T,))."""
    import shapely
    rings, ring_poly = shapely.get_rings(polys, return_index=True)
    pts, pt_ring = shapely.get_coordinates(rings, return_index=True)
    if len(pts) < 2:
        z = np.zeros((0, 3, 3), dtype=np.float32)
        return z, z, np.zeros(0, dtype=np.int64)
    e = np.flatnonzero(pt_ring[:-1] == pt_ring[1:])
    a, b = pts[e], pts[e + 1]
    d = b - a
    L = np.hypot(d[:, 0], d[:, 1])
    keep = L > 0
    a, b, d, L, er = a[keep], b[keep], d[keep], L[keep], pt_ring[e][keep]
    m = len(a)
    if m == 0:
        z = np.zeros((0, 3, 3), dtype=np.float32)
        return z, z, np.zeros(0, dtype=np.int64)
    nf = np.column_stack([d[:, 1] / L, -d[:, 0] / L])            # outward: right of the travel direction
    first = np.r_[True, er[1:] != er[:-1]]
    last = np.r_[er[1:] != er[:-1], True]
    idx = np.arange(m)
    start_of = np.maximum.accumulate(np.where(first, idx, 0))
    end_of = np.flatnonzero(last)[np.cumsum(first) - 1]
    prev = np.where(first, end_of, idx - 1)
    nxt = np.where(last, start_of, idx + 1)
    cos_c = math.cos(math.radians(CREASE_DEG))

    def smooth(other: np.ndarray) -> np.ndarray:
        s = nf + nf[other]
        ln = np.hypot(s[:, 0], s[:, 1])
        ok = ((nf * nf[other]).sum(axis=1) > cos_c) & (ln > 1e-12)
        out = nf.copy()
        out[ok] = s[ok] / ln[ok, None]
        return out

    na, nb = smooth(prev), smooth(nxt)
    pr = ring_poly[er]
    za, zb = z0[pr], z1[pr]
    P = np.empty((m, 2, 3, 3), dtype=np.float32)
    N = np.zeros((m, 2, 3, 3), dtype=np.float32)
    a0 = np.column_stack([a, za])
    b0 = np.column_stack([b, za])
    b1 = np.column_stack([b, zb])
    a1 = np.column_stack([a, zb])
    P[:, 0, 0], P[:, 0, 1], P[:, 0, 2] = a0, b0, b1                 # counter-clockwise seen from outside
    P[:, 1, 0], P[:, 1, 1], P[:, 1, 2] = a0, b1, a1
    N[:, 0, 0, :2], N[:, 0, 1, :2], N[:, 0, 2, :2] = na, nb, nb
    N[:, 1, 0, :2], N[:, 1, 1, :2], N[:, 1, 2, :2] = na, nb, na
    return P.reshape(-1, 3, 3), N.reshape(-1, 3, 3), np.repeat(pr, 2)


def _caps(polys: np.ndarray, z0: np.ndarray, z1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top caps (normal +z, counter-clockwise from above) and bottom caps (normal −z): positions, normals, prisms."""
    import shapely
    tri = shapely.constrained_delaunay_triangles(polys)
    cnt = shapely.get_num_geometries(tri)
    parts = shapely.get_parts(tri)
    if not len(parts):
        z = np.zeros((0, 3, 3), dtype=np.float32)
        return z, z, np.zeros(0, dtype=np.int64)
    c = shapely.get_coordinates(parts).reshape(-1, 4, 2)[:, :3, :]
    owner = np.repeat(np.arange(len(polys)), cnt)
    cr = ((c[:, 1, 0] - c[:, 0, 0]) * (c[:, 2, 1] - c[:, 0, 1]) - (c[:, 1, 1] - c[:, 0, 1]) * (c[:, 2, 0] - c[:, 0, 0]))
    ok = np.abs(cr) > 0
    c, owner, cr = c[ok], owner[ok], cr[ok]
    cw = cr < 0
    c[cw] = c[cw][:, [0, 2, 1], :]
    t = len(c)
    top = np.empty((t, 3, 3), dtype=np.float32)
    top[:, :, :2] = c
    top[:, :, 2] = z1[owner][:, None]
    bot = np.empty((t, 3, 3), dtype=np.float32)
    bot[:, :, :2] = c[:, [0, 2, 1], :]
    bot[:, :, 2] = z0[owner][:, None]
    nt = np.zeros((t, 3, 3), dtype=np.float32)
    nt[:, :, 2] = 1.0
    P = np.concatenate([top, bot])
    N = np.concatenate([nt, -nt])
    return P, N, np.concatenate([owner, owner])


def build_solid(plan: Any, status: Optional[Sequence] = None, *,
                ink: Optional[Callable[[int, Any], Optional[str]]] = None, budget: int = SOLID_MAX_VERTICES,
                tol_um: Optional[float] = None, cancel_token: Any = None,
                progress: Optional[Callable[[int, int], None]] = None) -> SolidMesh:
    """The solid of `plan`'s printed layers (module notes).  `status`: per layer 'ok' | 'warn' | 'fail' (None = all
    ok); `ink(k, feature)`: the colour hook; `budget`: the most vertices before layers are thinned; `progress(done,
    total)` after each layer; `cancel_token.is_set()` → `SolidCancelled`."""
    import shapely
    n = max(int(plan.n_layers), 0)
    dz = float(plan.profile.layer_height_um)
    st = _status_list(status, n)
    lp = layer_parts(plan, ink=ink, tol_um=tol_um, cancel_token=cancel_token, progress=progress)
    parts = lp["parts"]
    _stop(cancel_token)
    stride, runs = pick_stride(parts, st, int(budget))
    runs.sort(key=lambda r: (r[0], r[2], r[3]))                  # by first layer: the layers below k = a prefix
    R = len(runs)
    k0 = np.array([r[0] for r in runs], dtype=np.int32)
    k1 = np.array([r[1] for r in runs], dtype=np.int32)
    notes: list = []
    if stride > 1:
        notes.append(f"every {_ordinal(stride)} layer's footprint stands for {stride} layers (display only)")
    if R:
        polys = shapely.orient_polygons(np.array([parts[r[2]][r[3]][1] for r in runs], dtype=object),
                                        exterior_cw=False)
        polys = shapely.transform(polys, lambda xy: xy * 1000.0)               # mm → µm
        z0 = k0.astype(np.float64) * dz
        z1 = k1.astype(np.float64) * dz
        _stop(cancel_token)
        Pc, Nc, Oc = _caps(polys, z0, z1)
        _stop(cancel_token)
        Ps, Ns, Os = _sides(polys, z0, z1)
        P = np.concatenate([Pc, Ps])
        N = np.concatenate([Nc, Ns])
        O = np.concatenate([Oc, Os]).astype(np.int64)
        order = np.argsort(O, kind="stable")                        # runs are sorted: prism order = layer order
        P, N, O = P[order], N[order], O[order]
        pos = np.ascontiguousarray(P.reshape(-1, 3), dtype=np.float32)
        nrm = np.ascontiguousarray(N.reshape(-1, 3), dtype=np.float32)
        per = np.bincount(O, minlength=R) * 3
    else:
        pos = np.zeros((0, 3), dtype=np.float32)
        nrm = np.zeros((0, 3), dtype=np.float32)
        O = np.zeros(0, dtype=np.int64)
        per = np.zeros(0, dtype=np.int64)
    cum = np.zeros(R + 1, dtype=np.int64)
    if R:
        cum[1:] = np.cumsum(per)
    offs = cum[np.searchsorted(k0, np.arange(n + 1), side="left")] if R else np.zeros(n + 1, dtype=np.int64)
    n_drawn = sum(len(parts[k]) for k in range(0, n, stride))
    return SolidMesh(name=str(getattr(plan, "name", "")), n_layers=n, dz_um=dz, stride=int(stride), pos=pos, nrm=nrm,
                     tri_prism=O.astype(np.int32), k0=k0, k1=k1, status=[st[r[2]] for r in runs],
                     ink=[parts[r[2]][r[3]][4] for r in runs], offs=offs.astype(np.int64), n_parts=int(n_drawn),
                     n_parts_all=int(sum(len(x) for x in parts)), tol_um=float(lp["tol_um"]),
                     disc_sides=int(lp["disc_sides"]), z_top_um=float(max(n * dz, 1e-3)), notes=notes)


def _ordinal(n: int) -> str:
    n = int(n)
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def solid_colors(sm: SolidMesh, colors: dict, *, graded_in_shader: bool = True, z_top_um: Optional[float] = None
                 ) -> np.ndarray:
    """Per-vertex RGBA (float32) of `sm`: the ink colour where the hook gave one, else today's colours — WARN / FAIL
    layers in `warn_below` / `fail_below`, printable layers graded `deposit_low` → `deposit` by height over
    `z_top_um` (default the plan's top).  `graded_in_shader`: a graded vertex carries alpha −1 and the view's shader
    grades it at the height it is drawn (a prism cut by the slider ends in the colour of the cut); False grades here,
    at the vertex's own height (tests, pictures)."""
    P = sm.n_prisms
    if P == 0:
        return np.zeros((0, 4), dtype=np.float32)
    lo = np.array(T.rgbaf(colors["deposit_low"], 1.0), dtype=np.float32)
    hi = np.array(T.rgbaf(colors["deposit"], 1.0), dtype=np.float32)
    run = np.empty((P, 4), dtype=np.float32)
    graded = np.zeros(P, dtype=bool)
    cache: dict = {}

    def rgba(c: str) -> tuple:
        if c not in cache:
            cache[c] = T.rgbaf(c, 1.0)
        return cache[c]

    for i, (s, c) in enumerate(zip(sm.status, sm.ink)):
        if c:
            run[i] = rgba(str(c))
        elif s in ("warn", "fail"):
            run[i] = rgba(colors[f"{s}_below"])
        else:
            run[i] = hi
            graded[i] = True
    col = np.repeat(run[sm.tri_prism], 3, axis=0)
    g = np.repeat(graded[sm.tri_prism], 3)
    if g.any():
        if graded_in_shader:
            col[g, 3] = -1.0
        else:
            zt = max(float(z_top_um if z_top_um is not None else sm.z_top_um), 1e-3)
            t = np.clip(sm.pos[g, 2] / zt, 0.0, 1.0)[:, None]
            col[g] = lo + (hi - lo) * t
    return col


def side_silhouette(sm: SolidMesh, k: Optional[int] = None, *, axis: int = 0, res_um: float = 2.0
                    ) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """The mesh as the view draws it at layer k (the prisms below k, cut at k × layer height; None = every layer) seen
    from the side along `axis` (0: from −y, the x–z plane; 1: from +x, the y–z plane) as a boolean raster (rows = z
    from 0 up, columns = the horizontal axis from h0) at `res_um` per pixel, and its extent (h0, h1, z0, z1) µm.  A
    prism stands upright, so from the side it covers the rectangle of its horizontal extent × its height: each prism's
    rectangle is filled (display check; tests)."""
    kk = sm.n_layers if k is None else int(min(max(k, 0), sm.n_layers))
    nv = sm.below_vertices(kk)
    if nv == 0:
        return np.zeros((1, 1), dtype=bool), (0.0, 0.0, 0.0, 0.0)
    v = sm.pos[:nv].astype(np.float64)
    h = v[:, 0] if axis == 0 else v[:, 1]
    owner = np.repeat(sm.tri_prism[:nv // 3].astype(np.int64), 3)
    P = int(owner.max()) + 1
    lo = np.full(P, np.inf)
    hi = np.full(P, -np.inf)
    np.minimum.at(lo, owner, h)
    np.maximum.at(hi, owner, h)
    zcut = kk * sm.dz_um
    za = sm.k0[:P].astype(np.float64) * sm.dz_um
    zb = np.minimum(sm.k1[:P].astype(np.float64) * sm.dz_um, zcut)
    h0, h1, z0, z1 = float(lo.min()), float(hi.max()), 0.0, float(zb.max())
    W = int(math.ceil((h1 - h0) / res_um)) + 1
    H = int(math.ceil((z1 - z0) / res_um)) + 1
    img = np.zeros((H, W), dtype=bool)
    for a, b, c, d in zip((lo - h0) / res_um, (hi - h0) / res_um, za / res_um, zb / res_um):
        if d > c:
            img[int(math.floor(c)):int(math.ceil(d)), int(math.floor(a)):int(math.ceil(b)) + 1] = True
    return img, (h0, h1, z0, z1)


__all__ = ["SolidMesh", "SolidCancelled", "build_solid", "layer_parts", "merge_runs", "pick_stride", "solid_colors",
           "side_silhouette", "SOLID_MAX_VERTICES", "SOFT_SOLID_MAX_VERTICES"]
