"""
ajslice.optimize.lowpoly — G4 `lowpoly_rigid`: a low-polygon rigid body whose faces all print (design specification;
module).

process rule (articulated manta, option a): "a low polygon design with angles sufficient for printing, which are
joined instead of linked".  So the bodies are fused into one rigid part (the links closed, never deleted — user/process
"removing details should NOT be done"), the surface is reduced to a few planar faces, and every downward face is made
steep enough to build (≥ θc from the substrate).

Method (ours):
1. **fuse** — gaps narrower than the clearance for features as tall as the part (`clearance_at(n)`, the basis G5 keeps
   joints open with) are closed: per layer a closing by half of it (bodies side by side), and through the layers a fill
   where material lies both within m layers below and within m layers above (m = clearance / 2h: links stacked one over
   another).  The parts that were linked become one body.
2. **smooth surface** — the fused stack's voxels (pitch L / SURFACE_PER_L, ≤ SURFACE_MAX_VOXELS), a Gaussian blur and
   marching cubes (scikit-image): a closed surface without the layer staircase, which quadric decimation could not
   reduce.
3. **angle-constrained rounds** (≤ MAX_ITER) — decimate (`fast_simplification.simplify`) to T = T_MIN · (F / T_MIN) ^
   detail faces (F = the smooth surface's faces; ``detail`` 0 … 1, or ``target_faces``); re-cut the low-poly mesh at
   the stack's slice planes (the slicer's own `section_polygons`), each layer kept within L / 4 of the shape it came
   from; measure the downward face area shallower than θc and the layers past the step limit; make the cut build
   (`skeleton.support_below`: slopes at θc toward the material below); re-mesh that, decimate again … until a round
   adds less than SETTLED_SHARE of the volume.  The planar faces settle at ≥ θc; a last `make_printable` pass
   guarantees the result builds.
4. **openings** (``keep_holes``, QA M4) — the original's holes and see-through windows (`original_openings`) are
   carved back: a hole widened toward the clearance + one line where the wall keeps one line (`keep_openings`); the
   last supports build each roof back down at θc and leave the rest open; a link between two bodies is not an
   opening (G4 joins those).
5. **report** — faces before → after, the openings kept, the share of downward face area below θc on the low-poly mesh, the bodies
   before → after (fused into one), volume IoU against the input stack.
Units: mm in geometry, µm in text.  Our numbers are module constants marked [ASSUMED] (ours).
"""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import shapely
from shapely.geometry import Polygon

from ..progress import poll
from .contracts import OpReport, SectionStack
from .registry import register
from .skeleton import (QUAD, _cancelled, _intervals_union, clean_sections, closing, count_fail_layers,
                       make_printable, numbers, part_width, sanitize_stack, section_bodies, silhouette_openings,
                       support_below, volume_iou)
from .stack import EMPTY, as_section, bounds_xy, derive, layer_geometry, section_parts, volume_mm3

#: the coarsest low-poly body (faces) [ASSUMED]
T_MIN = 64
#: default detail (0 = coarsest, 1 = the fused stack's own faces) [ASSUMED]
DEFAULT_DETAIL = 0.35
#: angle-constrained rounds (decimate → cut → check → steeper supports) [ASSUMED]
MAX_ITER = 4
#: the rounds stop when the slopes a round adds are below this share of the part's volume [ASSUMED]
SETTLED_SHARE = 0.005
#: faces lying within this many layer heights of the bottom stand on the substrate (not overhangs) [ASSUMED]
BOTTOM_LAYERS = 1.0
#: the smooth surface the decimation starts from: voxel pitch = L / SURFACE_PER_L (coarser for big parts: ≤ 4 M voxels;
#: each round's cut stays within L / 4 of the shape it came from),
#: Gaussian blur in voxels [ASSUMED]
SURFACE_PER_L = 6.0
SURFACE_MAX_VOXELS = 4_000_000
SMOOTH_SIGMA = 0.7
#: openings kept (QA M4): a hole is widened to the clearance + this many line widths where the wall around it keeps
#: at least one line [ASSUMED]
OPENING_TARGET_L = 1.0
#: hairlines a cut leaves narrower than twice this are dropped (0.1 µm) [ASSUMED]
HAIRLINE_MM = 1e-4
#: holes smaller than (L / 2)² are not openings (the optimizer's element count uses the same floor: metrics.elements)
OPENING_MIN_AREA_L2 = 0.25


def prism_faces(stack: SectionStack) -> int:
    """The triangle count of the stack shown as layer prisms (`stack.stack_to_mesh`: one prism per run of identical
    sections, outlines simplified by MESH_TOL_MM), counted from the outlines instead of building the mesh (the manta's
    1.4 M-face union took ~20 s): per prism 2 triangles per outline edge on the sides and V − 2 + 2·holes per cap."""
    from .stack import MESH_TOL_MM, layer_runs
    tot = 0
    for k, _ in layer_runs(stack):
        sec = stack.sections[k]
        if sec is None or sec.is_empty:
            continue
        sec = shapely.simplify(sec, MESH_TOL_MM, preserve_topology=True)
        for q in section_parts(sec):
            rings = [q.exterior] + list(q.interiors)
            v = sum(len(r.coords) - 1 for r in rings)
            tot += 2 * v + 2 * max(0, v - 2 + 2 * (len(rings) - 1))
    return int(tot)


def original_openings(stack: SectionStack, profile: Any) -> tuple[list, dict]:
    """The through-openings of the original design that G4 must keep (maintainer: "removing details should NOT be done"),
    per layer one geometry: (a) its holes — a polygon's interiors ≥ (L/2)² with no other part inside (a hole another
    body passes through is a link, which G4 joins); (c) the openings through its top silhouette (a well on every
    layer, where one body surrounds it); (b) its windows — the openings of the front and side silhouettes
    closed above (`skeleton.silhouette_openings`: already pointed at the top, ≤ 0.68 δ wider per layer down), as
    strips through the part, where the parts on either side belong to the same body (a gap between two bodies is a
    link).  Returns (holes per layer, window intervals {axis: {k: [(lo, hi), …]}}, {"holes": per-layer count,
    "windows": layers})."""
    n = stack.n_layers
    L = float(profile.line_width_mm)
    amin = OPENING_MIN_AREA_L2 * L * L
    groups = section_bodies(stack.sections)
    body_of = {}
    for b, g in enumerate(groups):
        for k, i in g:
            body_of[(k, i)] = b
    parts = [section_parts(x) for x in stack.sections]
    out = [[] for _ in range(n)]
    win: dict = {0: {}, 1: {}}
    n_holes = [0] * n
    for k, ps in enumerate(parts):
        for i, p in enumerate(ps):
            for r in p.interiors:
                hole = Polygon(r)
                if hole.area < amin:
                    continue
                if any(j != i and hole.contains(q.representative_point()) for j, q in enumerate(ps)):
                    continue                                   # another body passes through: a link
                out[k].append(hole)
                n_holes[k] += 1
    # (c) the openings through the top silhouette (no original material on any layer — the manta's gill slits): one
    # see-through well on every layer, where the material around it is one body (between two bodies: a link)
    tops, eyes = [], 0
    allg = [layer_geometry(stack, k) for k in range(n)]
    allg = [g for g in allg if not g.is_empty]
    if allg:
        u = shapely.union_all(allg)
        for p in section_parts(as_section(u)):
            for r in p.interiors:
                hole = Polygon(r)
                if hole.area < amin:
                    continue
                ring = hole.buffer(L, quad_segs=4).difference(hole)
                near = {body_of.get((k, i)) for k, ps in enumerate(parts) for i, q in enumerate(ps)
                        if q.intersects(ring)}
                if len(near) == 1:
                    tops.append(hole)
                else:
                    eyes += 1                                  # a link's eye (two bodies around it): G4 joins it
    if tops:
        for k in range(n):
            for hole in tops:                          # where the layer has its own hole there already: that one
                if not any(h.intersects(hole) for h in out[k]):
                    out[k].append(hole)
    win_layers = set()
    if bounds_xy(stack) is not None:
        for axis in (0, 1):
            op = silhouette_openings(stack, profile, axis=axis)          # windows at least one line wide
            for k, ivs in op.items():
                ps = parts[k]
                for lo, hi in ivs:
                    if hi - lo <= 1e-9:
                        continue
                    left = [i for i, q in enumerate(ps) if q.bounds[axis + 2] <= lo + 1e-9]
                    right = [i for i, q in enumerate(ps) if q.bounds[axis] >= hi - 1e-9]
                    if not left or not right:
                        continue
                    il = max(left, key=lambda i: ps[i].bounds[axis + 2])
                    ir = min(right, key=lambda i: ps[i].bounds[axis])
                    if body_of.get((k, il)) != body_of.get((k, ir)):
                        continue                               # between two bodies: a link, joined by G4
                    win[axis].setdefault(k, []).append((lo, hi))
                    win_layers.add(k)
    # (near-coincident outlines from different layers would union into a vertex flood: simplified at 10 nm)
    holes = [as_section(shapely.simplify(shapely.union_all(o), 1e-5, preserve_topology=True)) if o else EMPTY
             for o in out]
    return holes, win, {"holes": n_holes, "windows": sorted(win_layers), "top": len(tops), "link_eyes": eyes}


def keep_openings(original: SectionStack, secs: list, profile: Any, *, cancel=None) -> tuple[list, list, dict]:
    """Carve the original's openings (`original_openings`) back into G4's sections.  A hole is first widened toward
    the clearance (at the part's height) + OPENING_TARGET_L lines where the wall around it keeps one line (else half
    of that, else as designed: "narrower but open").  Holes at least one min trace wide and the windows are carved
    here (no sliver of G4's fill under the min trace, no hairline left beside them); the supports that follow build
    each roof back down at θc and leave the rest open.  (Kept out of the supports instead, an opening's pointed top
    leaves slivers, sub-trace holes the slicer fills and pieces nothing can reach — tried on Benchy: FAIL layers.)
    Narrower holes are returned to be cut out at the very end (the slicer prints over a hole under the min trace, as
    on the original).  Returns (carved sections, narrow holes per layer, info)."""
    n = original.n_layers
    nb = numbers(profile, n)
    L, mt = nb["L"], float(profile.min_trace_mm)
    w_t = nb["clr_n"] + OPENING_TARGET_L * L
    geo, wins, info = original_openings(original, profile)
    wide, narrow = [EMPTY] * n, [EMPTY] * n
    n_target = n_narrower = n_design = 0
    for k in range(n):
        poll()  # a stop point per unit: the user's stop only
        if k % 16 == 0:
            _cancelled(cancel, "lowpoly_rigid")
        if geo[k].is_empty:
            continue
        c = secs[k]
        solid = as_section(shapely.union_all([Polygon(q.exterior) for q in section_parts(c)]
                                             + [Polygon(q.exterior) for q in section_parts(original.sections[k])]))
        room = solid.buffer(-L, quad_segs=QUAD) if not solid.is_empty else EMPTY
        kept_w, kept_n = [], []
        ops = section_parts(geo[k])
        for i, o in enumerate(ops):
            w = part_width(o, tol=mt / 20.0)
            best = o
            if w < w_t and not room.is_empty:
                others = [q for j, q in enumerate(ops) if j != i]
                for e in ((w_t - w) / 2.0, (w_t - w) / 4.0):
                    big = o.buffer(e, quad_segs=QUAD)
                    if big.difference(room).area <= 1e-12 and not any(big.buffer(L).intersects(q) for q in others):
                        best = big
                        break
            bw = part_width(best, tol=mt / 20.0)
            if bw >= w_t * 0.999:
                n_target += 1
            elif best is not o:
                n_narrower += 1
            else:
                n_design += 1
            (kept_w if bw >= mt else kept_n).append(best)
        wide[k] = as_section(shapely.union_all(kept_w)) if kept_w else EMPTY
        narrow[k] = as_section(shapely.union_all(kept_n)) if kept_n else EMPTY
    # carve: the holes (≥ one min trace) and the windows (strips through the part).  The supports that follow
    # (`make_printable`, top-down) build each opening's roof back down at θc — what can be built — and leave the rest
    # open (a door or a well stays see-through below its roof; a hole closed above is a pocket the supports may fill)
    bb = bounds_xy(original)
    pad = 1.0
    carved = list(secs)
    for k in range(n):
        poll()  # a stop point per unit: the user's stop only
        if k % 16 == 0:
            _cancelled(cancel, "lowpoly_rigid")
        strips = []
        if bb is not None:
            x0, y0, x1, y1 = bb
            for axis in (0, 1):
                for a, b in _intervals_union(wins[axis].get(k, [])):
                    strips.append(shapely.box(a, y0 - pad, b, y1 + pad) if axis == 0
                                  else shapely.box(x0 - pad, a, x1 + pad, b))
        tk = as_section(shapely.union_all([wide[k]] + strips)) if strips else wide[k]
        if tk.is_empty or secs[k].is_empty:
            continue
        # no sliver of G4's fill narrower than the min trace left beside an opening (the slicer would widen it to a
        # whole line standing in the opening): it goes with the opening — never the original's own material
        c = as_section(secs[k].difference(tk))
        core = c.buffer(-0.49 * mt, quad_segs=4).buffer(0.49 * mt, quad_segs=4) if not c.is_empty else EMPTY
        thin = as_section(c.difference(core)) if not core.is_empty else c
        if not thin.is_empty:
            thin = as_section(thin.intersection(tk.buffer(mt, quad_segs=4)))
            orig_k = original.sections[k]
            if not thin.is_empty and orig_k is not None and not orig_k.is_empty:
                thin = as_section(thin.difference(orig_k.buffer(0.5 * mt, quad_segs=4)))
            if not thin.is_empty and thin.area > (0.1 * mt) ** 2:
                tk = as_section(shapely.union(tk, thin))
        c = as_section(secs[k].difference(tk))
        # no hairline left by the cut (a zero-width spike along a strip's edge encloses a sub-trace "hole" the slicer
        # fills, standing on nothing)
        carved[k] = as_section(c.buffer(-HAIRLINE_MM, quad_segs=2).buffer(HAIRLINE_MM, quad_segs=2)) if not c.is_empty \
            else c
    info.update({"target_um": round(w_t * 1000, 1), "at_target": n_target, "narrower": n_narrower,
                 "as_designed": n_design})
    return carved, narrow, info


class _WindowUnion:
    """Unions of runs of at most `m` consecutive sections in O(1) unions each (block prefix / suffix unions)."""

    def __init__(self, secs: list, m: int):
        self.secs, self.m, n = secs, max(1, int(m)), len(secs)
        self.P, self.Q = [EMPTY] * n, [EMPTY] * n
        for b0 in range(0, n, self.m):
            b1 = min(n, b0 + self.m) - 1
            acc = EMPTY
            for i in range(b0, b1 + 1):
                acc = _u(acc, secs[i])
                self.P[i] = acc
            acc = EMPTY
            for i in range(b1, b0 - 1, -1):
                acc = _u(acc, secs[i])
                self.Q[i] = acc

    def union(self, a: int, b: int):
        if b < a:
            return EMPTY
        m, n = self.m, len(self.secs)
        ba, bb = a // m, b // m
        if ba != bb:
            return _u(self.Q[a], self.P[b])
        if a == ba * m:
            return self.P[b]
        if b == min(n, (ba + 1) * m) - 1:
            return self.Q[a]
        acc = EMPTY
        for i in range(a, b + 1):
            acc = _u(acc, self.secs[i])
        return acc


#: the Solid body's run unions are taken one layer at a time as before (`_WindowUnion`) unless one of them holds more
#: than this many times the coordinates of the sections it unions — a vertex flood — and then from the sections at
#: once (`_RunUnion`) [ASSUMED] (ours, work-package: the link fixtures stay at 1.0 at all three presets; QA's 194 µm ring
#: reached 90 at preset 300 and about 870 at 300-LFP, where the bridged chain then held 100 M coordinates)
FLOOD_FACTOR = 64.0


class _Flood(Exception):
    pass


class _RunUnion(_WindowUnion):
    """Unions of runs of at most `m` consecutive sections for the Solid body's two chains (`bridge.bridge_links`,
    `fuse`): `_WindowUnion`'s block prefix / suffix unions, built one section at a time — unless one of them floods
    (holds more than FLOOD_FACTOR × the coordinates of its sections); then every run of this stack is cut into aligned
    blocks of 1, 2, 4 … layers, each block's union made from its own sections at once (`shapely.union_all`, kept), and
    the run's union is the union of its few blocks (``flooded`` True).

    (Unioning the near-identical outlines of consecutive layers one by one can multiply their vertices — about ×2 every
    4 layers — so the cost grew exponentially with m, the joint gap or the clearance in layers: at 300-LFP (161 µm /
    2 µm, m = 82) the bridged chain on QA's 194 µm model held 100 M coordinates (+4.8 GB, 363 s, ours) where preset 300
    (88 µm, m = 45) held 1.9 M.  Where nothing floods the unions are `_WindowUnion`'s, bit for bit: test_v17_m.)"""

    def __init__(self, secs: list, m: int):
        self.secs, self.m = secs, max(1, int(m))
        self._block: dict = {}
        self.flooded = False
        try:
            self._build()
        except _Flood:
            self.flooded = True
            self.P = self.Q = None

    def _build(self) -> None:
        secs, n = self.secs, len(self.secs)
        nc = [int(shapely.get_num_coordinates(x)) if x is not None else 0 for x in secs]
        self.P, self.Q = [EMPTY] * n, [EMPTY] * n
        for b0 in range(0, n, self.m):                 # (as `_WindowUnion.__init__`, with the flood check)
            b1 = min(n, b0 + self.m) - 1
            acc, cin = EMPTY, 0
            for i in range(b0, b1 + 1):
                acc, cin = _u(acc, secs[i]), cin + nc[i]
                if int(shapely.get_num_coordinates(acc)) > FLOOD_FACTOR * max(1, cin):
                    raise _Flood()
                self.P[i] = acc
            acc, cin = EMPTY, 0
            for i in range(b1, b0 - 1, -1):
                acc, cin = _u(acc, secs[i]), cin + nc[i]
                if int(shapely.get_num_coordinates(acc)) > FLOOD_FACTOR * max(1, cin):
                    raise _Flood()
                self.Q[i] = acc

    @staticmethod
    def _union_all(xs: list):
        xs = [s for s in xs if s is not None and not s.is_empty]
        if not xs:
            return EMPTY
        if len(xs) == 1:
            return xs[0]
        try:
            return shapely.union_all(xs)
        except shapely.errors.GEOSException:          # (GEOS's unary union refuses a few inputs: "found two shells in
            acc = EMPTY                                # EdgeRing list" — then one at a time)
            for s in xs:
                acc = _u(acc, s)
            return acc

    def _blk(self, j: int, i: int):
        g = self._block.get((j, i))
        if g is None:
            g = self._block[(j, i)] = self._union_all(self.secs[i << j:(i + 1) << j])
        return g

    def union(self, a: int, b: int):
        if not self.flooded:
            return super().union(a, b)
        a = max(0, int(a))
        if b < a:
            return EMPTY
        parts = []
        while a <= b:                                  # the largest aligned block that starts at a and fits
            j = 0
            while a % (1 << (j + 1)) == 0 and a + (1 << (j + 1)) - 1 <= b:
                j += 1
            parts.append(self._blk(j, a >> j))
            a += 1 << j
        return self._union_all(parts)


def _u(a, b):
    if a is None or a.is_empty:
        return b if b is not None else EMPTY
    if b is None or b.is_empty:
        return a
    return shapely.union(a, b)


def fuse(stack: SectionStack, profile: Any, *, cancel=None) -> tuple[list, dict]:
    """(sections, info): gaps narrower than the clearance closed in the layer (closing) and through the layers."""
    stack = sanitize_stack(stack)
    nb = numbers(profile, stack.n_layers)
    c = nb["clr_n"]                                  # the clearance for features as tall as the part (G5's basis)
    r = c / 2.0
    h = float(stack.layer_height_mm)
    m = max(1, int(math.ceil(c / (2.0 * h))))
    secs = [closing(as_section(s), r) if s is not None and not s.is_empty else EMPTY for s in stack.sections]
    n = len(secs)
    win = _RunUnion(secs, m)
    out = []
    for k in range(n):
        poll()  # a stop point per unit: the user's stop only
        if k % 16 == 0:
            _cancelled(cancel, "lowpoly_rigid")
        s = secs[k]
        lo = win.union(max(0, k - m), k - 1) if k > 0 else EMPTY
        hi = win.union(k + 1, min(n - 1, k + m)) if k < n - 1 else EMPTY
        if not lo.is_empty and not hi.is_empty:
            fill = lo.intersection(hi)
            if not fill.is_empty:
                s = as_section(shapely.union_all([s, fill]))
        out.append(s)
    return out, {"closing_um": r * 1000.0, "vertical_layers": m}


def surface_mesh(sections: list, z_mm: list, h: float, pitch: float, sigma_vox: float = SMOOTH_SIGMA):
    """A smooth closed surface of a stack: its voxels (isotropic `pitch`; the bottom layer continued below the
    substrate so the cut starts at layer 0), a Gaussian blur of `sigma_vox` voxels and marching cubes at 0.5
    (scikit-image).  The staircase of the layer prisms would keep quadric decimation from reducing it."""
    import trimesh
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes
    from .skeleton import voxel_frame_for, voxelize_sections
    fr = voxel_frame_for(sections, z_mm, h, pitch, margin=3.0 * pitch)
    if fr is None:
        return None
    occ = voxelize_sections(sections, z_mm, fr)
    pad = 3
    vol = np.zeros((occ.shape[0] + 2 * pad, occ.shape[1], occ.shape[2]), dtype=np.float32)
    vol[pad:pad + occ.shape[0]] = occ
    vol[1:pad] = occ[0]                                   # continued below the substrate
    f = gaussian_filter(vol, sigma=float(sigma_vox))
    f[0] = 0.0
    f[-1] = 0.0
    if f.max() < 0.5:
        return None
    verts, faces, _, _ = marching_cubes(f, 0.5, spacing=(fr.pitch, fr.pitch, fr.pitch))
    xyz = np.column_stack([fr.x0 + verts[:, 2] + 0.5 * fr.pitch, fr.y0 + verts[:, 1] + 0.5 * fr.pitch,
                           fr.z0 + verts[:, 0] - pad * fr.pitch + 0.5 * fr.pitch])
    m = trimesh.Trimesh(vertices=xyz, faces=faces[:, ::-1], process=True)
    try:
        trimesh.repair.fix_normals(m)
    except Exception:
        pass
    return m


def cut_mesh(mesh, z_mm) -> list:
    """Sections of a mesh at the given slice planes (the slicer's `section_polygons`, min trace 0)."""
    from ..slicer.slice import section_polygons
    secs = section_polygons(mesh, np.asarray(z_mm, dtype=float), min_trace_mm=0.0)
    return [as_section(shapely.union_all(kept)) if kept else EMPTY for kept, _ in secs]


def decimate(mesh, target_faces: int):
    """Quadric decimation (fast-simplification) to about `target_faces`; the result is repaired with trimesh
    (merged vertices, degenerate faces removed, normals fixed)."""
    import fast_simplification
    import trimesh
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int32)
    if len(F) <= target_faces:
        return mesh.copy()
    v2, f2 = fast_simplification.simplify(V, F, target_count=int(target_faces))
    out = trimesh.Trimesh(vertices=v2, faces=f2, process=True)
    try:
        out.update_faces(out.nondegenerate_faces())
        out.remove_unreferenced_vertices()
        trimesh.repair.fix_normals(out)
    except Exception:
        pass
    return out


def downward_below_share(mesh, theta_deg: float, z_floor: float) -> float:
    """Share of the downward-facing area (normal z < 0, above the substrate) whose face is shallower than θc."""
    if mesh is None or len(mesh.faces) == 0:
        return 0.0
    n = np.asarray(mesh.face_normals, dtype=float)
    a = np.asarray(mesh.area_faces, dtype=float)
    zc = np.asarray(mesh.triangles_center, dtype=float)[:, 2]
    down = (n[:, 2] < -1e-9) & (zc > z_floor)
    if not down.any():
        return 0.0
    shallow = down & (np.abs(n[:, 2]) > math.cos(math.radians(theta_deg)) + 1e-6)
    return float(a[shallow].sum() / a[down].sum())


#: a piece of the design the low-poly surface left out is put back when it holds a disc this share of a line across
#: (thinner slivers along the outline are inside the surface's own L / 4 fit) (ours)
COVER_SHARE_L = 0.1


def cover_design(secs: list, design: list, profile: Any) -> tuple[list, dict]:
    """(sections, info): each low-poly section ∪ the design's own section wherever the design sticks out of it by more
    than COVER_SHARE_L of a line (v1.1 fix round 2, F3) — islands, a cut-off top, a shaved edge come back exactly as
    designed, attached to the body where the design attaches them.  info: the layers that got material back, how
    much (mm³), the islands (design parts the low-poly section did not touch) and the top layer before → after."""
    L = float(profile.line_width_mm)
    w = COVER_SHARE_L * L
    out = list(secs)
    layers, added, islands = [], 0.0, 0
    n = min(len(secs), len(design))
    for k in range(n):
        d = design[k]
        if d is None or d.is_empty:
            continue
        c = secs[k] if secs[k] is not None else EMPTY
        miss = as_section(d.difference(c)) if not c.is_empty else as_section(d)
        if miss.is_empty or miss.buffer(-w / 2.0, quad_segs=2).is_empty:
            continue
        islands += sum(1 for q in section_parts(d) if c.is_empty or not q.intersects(c))
        u = as_section(shapely.union(c, d)) if not c.is_empty else as_section(d)
        added += float(u.area - c.area)
        out[k] = u
        layers.append(k)
    top = lambda ss: max((k for k, s in enumerate(ss) if s is not None and not s.is_empty), default=-1)  # noqa: E731
    return out, {"layers": layers, "added_mm2": added, "islands": islands, "top_before": top(secs),
                 "top_after": top(out), "top_design": top(design)}


def _cover_line(cover: dict, h: float) -> list:
    """The plain detail line of `cover_design` (empty when nothing had to be put back)."""
    if not cover["layers"]:
        return []
    ks = cover["layers"]
    txt = (f"design material kept: the low-poly surface had cut into the design on {len(ks)} layer(s) "
           f"({ks[0]}–{ks[-1]}); the design's own sections are kept there "
           f"({cover['added_mm2'] * h * 1e9:,.0f} µm³ put back")
    if cover["islands"]:
        txt += f", {cover['islands']} island section(s) among them"
    if cover["top_before"] < cover["top_after"]:
        txt += f", the top {(cover['top_after'] - cover['top_before']) * h * 1000:.0f} µm"
    return [txt + ")"]


def solid_label(n_bridged: int) -> str:
    """The bridged Solid body's name (v1.2 B2): "Solid body (5 links bridged)"."""
    return f"Solid body ({n_bridged} link{'s' if n_bridged != 1 else ''} bridged)"


#: the low-poly remake's name (v1.2 B2: the fallback when the bridged design does not print)
LOWPOLY_LABEL = "Solid body (low-poly)"


def bridged_body(stack: SectionStack, profile: Any, *, intent: str = "preserve", r_mm: Optional[float] = None,
                 cancel=None) -> tuple[SectionStack, OpReport]:
    """v1.2 B2 (process rule: "join the outer edges, and maybe add a fillet of appropriate size so it looks
    clean"; 02:54: "filling links is fine"): the Solid body of an articulated design = its links BRIDGED
    (`bridge.bridge_links`: each link's gap filled, the join rounded with a fillet of r = max(gap, 2 line widths)
    [ASSUMED]), every part kept as designed, then made to stand (`make_printable`).  The report is a `lowpoly_rigid`
    report with params["mode"] = "bridge" (the operator name is the contract's; the app knows a Solid body by it)."""
    from .bridge import bridge_links
    stack = sanitize_stack(stack)
    nb = numbers(profile, stack.n_layers)
    h = nb["h"]
    params: dict = {"mode": "bridge", "intent": intent}
    rep = OpReport(op="lowpoly_rigid", params=params)
    if stack.n_layers == 0 or all(s is None or s.is_empty for s in stack.sections):
        rep.summary = "Nothing to bridge: the design has no layers."
        return derive(stack, op="lowpoly_rigid", params=params), rep
    bridged, info = bridge_links(stack, profile, r_mm=r_mm, cancel=cancel)
    out = derive(stack, sections=bridged.sections, op="lowpoly_rigid", params=params)
    out, notes = make_printable(out, profile, intent=intent, cancel=cancel, hole_posts=True)
    b0, b1 = int(info["bodies_before"]), len(section_bodies(out.sections))
    n_br = sum(1 for ln in info["links"] if ln["layers"] > 0)
    v0, v1 = volume_mm3(stack), volume_mm3(out)
    iou = volume_iou(stack, out)
    rep.elements_before = {"bodies": b0, "links": len(info["links"])}
    rep.elements_after = {"bodies": b1, "links_bridged": n_br}
    rep.added_mm3, rep.removed_mm3 = max(0.0, v1 - v0), max(0.0, v0 - v1)
    rep.params.update({"links_bridged": n_br, "links_total": len(info["links"]), "bridge_added_mm3":
                       round(float(info["added_mm3"]), 9), "volume_iou": None if iou is None else round(float(iou), 4),
                       "solid_label": solid_label(n_br),
                       "links": [{"bodies": [f"{a + 1}" for a in ln["bodies"]], "gap_um": ln["gap_um"],
                                  "r_um": ln["r_um"], "layers": ln["layers"],
                                  "added_um3": round(ln["added_mm3"] * 1e9, 0)} for ln in info["links"]]})
    rep.summary = (f"{solid_label(n_br)}: {b0} bodies joined into {b1}, each link's gap filled with a rounded join; "
                   f"every part kept as designed" + (f", volume match {iou:.0%}" if iou is not None else "") + ".")
    rep.details = [f"link {i + 1} (bodies {ln['bodies'][0] + 1} / {ln['bodies'][1] + 1}): the {ln['gap_um']:.0f} µm "
                   f"gap filled on {ln['layers']} layer(s), the join rounded with a {ln['r_um']:.0f} µm fillet "
                   f"(max(gap, {2:g} line widths) [ASSUMED]), +{ln['added_mm3'] * 1e9:,.0f} µm³"
                   for i, ln in enumerate(info["links"])] + notes
    if b1 > 1:
        rep.warnings.append(f"{b1} bodies after bridging (links that do not come within reach of a fillet stay "
                            "apart)")
    return out, rep


def lowpoly_rigid(stack: SectionStack, profile: Any, *, intent: str = "preserve", detail: float = DEFAULT_DETAIL,
                  target_faces: Optional[int] = None, max_iter: int = MAX_ITER, keep_holes: bool = True, cancel=None,
                  progress=None, mode: str = "lowpoly", r_mm: Optional[float] = None,
                  **_ignored) -> tuple[SectionStack, OpReport]:
    """G4 (contract `Operator`) — see the module doc.  Options: ``detail`` (0 … 1), ``target_faces`` (overrides
    detail), ``max_iter``, ``keep_holes`` (default True: the original's openings are carved back, `keep_openings`).
    v1.2 B2: ``mode="bridge"`` makes the Solid body by bridging the links instead (`bridged_body`, ``r_mm`` its
    fillet radius); the default "lowpoly" is the low-poly remake (its report names it "Solid body (low-poly)")."""
    if mode == "bridge":
        return bridged_body(stack, profile, intent=intent, r_mm=r_mm, cancel=cancel)
    if mode != "lowpoly":
        raise ValueError(f"mode must be 'lowpoly' or 'bridge' (got {mode!r})")
    stack = sanitize_stack(stack)              # degenerate input (a 3-point ring, a bow-tie) never reaches GEOS as is
    nb = numbers(profile, stack.n_layers)
    th, h = nb["theta"], nb["h"]
    detail = float(min(1.0, max(0.0, detail)))
    params = {"detail": detail, "target_faces": target_faces, "intent": intent}
    rep = OpReport(op="lowpoly_rigid", params=params)
    n = stack.n_layers
    if n == 0 or all(s is None or s.is_empty for s in stack.sections):
        rep.summary = "Nothing to simplify: the design has no layers."
        return derive(stack, op="lowpoly_rigid", params=params), rep
    bodies0 = len(section_bodies(stack.sections))
    fused, finfo = fuse(stack, profile, cancel=cancel)
    bodies1 = len(section_bodies(fused))
    F0 = prism_faces(stack)                    # the input as layer prisms (what is shown), counted from the stack
    z = list(stack.z_mm)
    bb = [s.bounds for s in fused if s is not None and not s.is_empty]
    ext = (max(b[2] for b in bb) - min(b[0] for b in bb), max(b[3] for b in bb) - min(b[1] for b in bb),
           float(z[-1] - z[0]) + h)
    pitch = max(nb["L"] / SURFACE_PER_L, (ext[0] * ext[1] * ext[2] / SURFACE_MAX_VOXELS) ** (1.0 / 3.0))
    z_floor = float(z[0]) + BOTTOM_LAYERS * h
    low = None
    cur = fused
    rounds = []
    T = None
    v_ref = max(1e-18, sum(float(g.area) for g in fused) * h)
    for it in range(max(1, int(max_iter))):
        _cancelled(cancel, "lowpoly_rigid")
        surf = surface_mesh(cur, z, h, pitch)
        if surf is None:
            break
        if T is None:
            Fs = int(len(surf.faces))
            T = int(target_faces) if target_faces else int(round(T_MIN * (max(Fs, T_MIN) / T_MIN) ** detail))
            T = max(8, min(T, Fs))
            params["target_faces"] = T
            params["surface_faces"] = Fs
        low = decimate(surf, T)
        cut = cut_mesh(low, z)
        # the decimated planes may stray outward; the slopes below only ever add — so keep each round within a
        # quarter line of the shape it was made from (no creeping growth over the rounds)
        cut = [c.intersection(p.buffer(nb["L"] / 4.0, quad_segs=QUAD)) if not c.is_empty and not p.is_empty else c
               for c, p in zip(cut, cur)]
        cut = clean_sections(cut, profile)
        bad = count_fail_layers(cut, profile)
        share = downward_below_share(low, th, z_floor)
        nxt, added = support_below(cut, profile, cancel=cancel, hole_posts=True)
        frac = sum(added) * h / v_ref
        rounds.append({"round": it + 1, "faces": int(len(low.faces)), "layers_over_limit": len(bad),
                       "downward_below_share": round(share, 4), "added_share": round(frac, 4)})
        cur = nxt
        if not bad or frac < SETTLED_SHARE:
            break
    # v1.1 fix round 2 (F3, QA2 defect 8; maintainer: "Never delete a design element"): the low-poly surface rounds off what
    # it cannot hold — the manta's wing-tip islands on layers ≈ 110–130 and its top 12 µm were gone — so every layer
    # now covers the fused design's own section (more material is fine); the openings are carved and the supports
    # built after this, as before
    cur, cover = cover_design(cur, fused, profile)
    narrow, oinfo = None, None
    if keep_holes:
        cur, narrow, oinfo = keep_openings(stack, cur, profile, cancel=cancel)
    out = derive(stack, sections=cur, pillars=list(stack.pillars or []), op="lowpoly_rigid", params=params)
    out, notes = make_printable(out, profile, intent=intent, cancel=cancel, hole_posts=True)
    if narrow is not None and any(not g.is_empty for g in narrow):
        out = derive(out, sections=[s.difference(g) if not g.is_empty and not s.is_empty else s
                                    for s, g in zip(out.sections, narrow)])
    out.meta["lowpoly_faces"] = int(len(low.faces)) if low is not None else None
    v0, v1 = volume_mm3(stack), volume_mm3(out)
    iou = volume_iou(stack, out)
    F1 = int(len(low.faces)) if low is not None else F0
    share = rounds[-1]["downward_below_share"] if rounds else 0.0
    rep.elements_before = {"bodies": int(bodies0), "faces": F0}
    rep.elements_after = {"bodies": int(len(section_bodies(out.sections))), "faces": F1}
    rep.added_mm3, rep.removed_mm3 = max(0.0, v1 - v0), max(0.0, v0 - v1)
    rep.params.update({"faces_before": F0, "faces_after": F1, "volume_iou": None if iou is None else round(float(iou), 4),
                       "rounds": len(rounds), "fused_bodies": int(bodies1)})
    rep.params["design_kept"] = {"layers": len(cover["layers"]), "put_back_mm3": round(cover["added_mm2"] * h, 9),
                                 "islands": int(cover["islands"]), "top_layer": [cover["top_before"],
                                                                                 cover["top_after"]]}
    fused_txt = (f"{bodies0} bodies joined into one, " if bodies0 > 1 and bodies1 < bodies0 else "")
    open_txt, open_det = "", []
    if oinfo is not None:
        from .metrics import holes_per_layer, openings_top
        amin = OPENING_MIN_AREA_L2 * nb["L"] ** 2
        h0, h1 = holes_per_layer(stack, amin), holes_per_layer(out, amin)
        m0, m1 = (max(h0) if h0 else 0), (max(h1) if h1 else 0)
        t0, t1 = openings_top(stack, amin), openings_top(out, amin)
        rep.elements_before["openings_top"], rep.elements_after["openings_top"] = int(t0), int(t1)
        nw = len(oinfo["windows"])
        rep.elements_before["openings"] = int(m0)
        rep.elements_after["openings"] = int(m1)
        if m0 or nw or t0:
            open_txt = (f", openings kept ({m0} → {m1} holes on the busiest layer"
                        + (f", {t0} → {t1} through the top" + (f" — {oinfo['link_eyes']} of them the links' eyes, "
                                                                     f"joined" if oinfo.get("link_eyes") else "")
                           if t0 else "") + (f", windows on {nw} layers" if nw else "") + ")")
            open_det = [f"openings kept: {m0} → {m1} holes on the busiest layer, {sum(oinfo['holes'])} hole sections "
                        f"and windows on {nw} layer(s) carved back from the original; {oinfo['at_target']} widened to "
                        f"≥ {oinfo['target_um']:.0f} µm (clearance + {OPENING_TARGET_L:g} line), {oinfo['narrower']} "
                        f"widened less (no room for a one-line wall), {oinfo['as_designed']} kept as designed (those "
                        f"under the {float(profile.min_trace_mm) * 1000:.0f} µm min trace print closed, as on the "
                        f"original); the supports build each roof back down at θc and leave the rest open"]
            if m1 < m0:
                rep.warnings.append(f"openings: {m0} → {m1} holes on the busiest layer — the others are shallow pockets "
                                    f"closed above, which the supports under their roof fill")
    rep.params["solid_label"] = LOWPOLY_LABEL              # v1.2 B2: the fallback's own name
    rep.summary = (f"Low-poly: {fused_txt}{F0:,} → {F1:,} faces"
                   + (f", volume kept {iou:.0%}" if iou is not None else "") + open_txt + ".")
    rep.details = ([f"links closed: gaps under {2 * finfo['closing_um']:.0f} µm in a layer and up to "
                    f"{2 * finfo['vertical_layers']} layers between layers (the clearance)"]
                   + [f"round {r['round']}: {r['faces']:,} faces, {r['downward_below_share']:.1%} of the downward face "
                      f"area below {th:g}°, {r['layers_over_limit']} layer(s) past the step limit → slopes added "
                      f"({r['added_share']:.1%} of the volume)" for r in rounds]
                   + open_det + _cover_line(cover, h) + notes)
    if rounds and rounds[-1]["layers_over_limit"]:
        rep.warnings.append(f"the last low-poly faces did not all build: slopes were added under them "
                            f"({rounds[-1]['added_share']:.1%} of the volume)")
    return out, rep


register("lowpoly_rigid", lowpoly_rigid)

__all__ = ["LOWPOLY_LABEL", "bridged_body", "cut_mesh", "decimate", "downward_below_share", "fuse", "keep_openings",
           "lowpoly_rigid", "original_openings", "prism_faces", "solid_label"]
