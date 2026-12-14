"""
ajslice.optimize.stack — a design as layer sections (`contracts.SectionStack`) and back to a mesh (v1.0).

The optimizer works on sections because every AJ rule is a layer rule (docs/PLAN_v1.0.md §4).

* `stack_from_mesh` — the mesh is repaired, scaled and centred exactly as `pipeline.slice_mesh_obj` does it
  (`io.stl.repair_if_needed` → `io.stl.prepare_mesh`, base at z = 0, XY centred), then cut with the slicer's own
  `slicer.slice.section_polygons` at the pipeline's slice planes (`layer_heights`, z_mm[k] = (k + 0.5)·h above the
  base, the same float32 z tolerance).  The cut uses min trace 0: EVERY contour and hole of the design is kept.  The
  min-trace filter, widening and classification happen when `pipeline.slice_sections` slices the stack — the same
  steps, in the same order, as `slice_mesh_obj` (so an unmodified stack slices like the mesh).
  Size (about 500 µm tall and at most 8 mm wide, a rule of thumb the user
  decides): a target height or a uniform scale, and with ``max_width_mm`` the factor is capped so the larger XY extent
  is at most that width (uniform: a wide model ends up lower than the target height; `meta["capped_by_width"]`).
* `stack_to_mesh` — each section extruded over its layer (z_mm ± h/2; runs of identical sections as one prism) and
  the pillars as cylinders of their drops, unioned with manifold3d (`CrossSection` → `extrude`, `batch_boolean`).
  v1.1 fix round (F2): the mesh holds the real bodies only — section noise the slicer never prints
  (islands under its noise area, holes narrower than a tenth of a trace) is left out before the extrusion, coplanar
  slab faces are merged (`Manifold.simplify` at the section tolerance), noise shells are dropped, and the vertices
  are welded on the float32 grid of a binary STL, so the exported file reopens closed, outward and in one piece per
  body (`MESH_FORMAT`, `mesh_report`).
* `stl_bytes` / `design_header` / `read_design_header` — the binary STL with an 80-byte header "ajslice <version>
  optimized design <name>"; a reopened design keeps its own XY frame in `prepare_source` (no re-centring shift).
* `voxelize` — the fast voxel form the metrics use (rasterised sections, one row per layer in Z).

Helpers for the operators (B3 / B4): `as_section`, `section_parts`, `layer_geometry` (section ∪ pillar drops),
`derive` (a new stack with the meta copied and the operator appended to ``meta["ops"]``), `volume_mm3`.

Units: mm everywhere (contracts); µm only in text.
"""
from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.geometry.polygon import orient

from .contracts import PillarSpec, SectionStack

#: the empty section (a layer with nothing on it)
EMPTY = Polygon()
#: circle segments of a pillar drop in `stack_to_mesh` / `layer_geometry` (ours)
PILLAR_SEGMENTS = 24
#: voxel pitch: one bead / 2 in XY (brief), never coarser than the larger XY extent / VOXEL_MIN_ACROSS, and the grid
#: never holds more than VOXEL_MAX cells (the pitch grows when it would) [ASSUMED] (ours)
VOXEL_MIN_ACROSS = 128
VOXEL_MAX = 40_000_000


# --------------------------------------------------------------------------- #
# section helpers
# --------------------------------------------------------------------------- #
def _polygons_of(g) -> list:
    """Every Polygon inside a geometry (any nesting of collections), non-empty, area > 0."""
    if g is None or g.is_empty:
        return []
    t = g.geom_type
    if t == "Polygon":
        return [g] if g.area > 0 else []
    if t in ("MultiPolygon", "GeometryCollection"):
        out = []
        for p in g.geoms:
            out += _polygons_of(p)
        return out
    return []


def as_section(g) -> Any:
    """Any shapely geometry → a valid section: a Polygon, a MultiPolygon of disjoint parts, or the empty Polygon.
    Lines / points are dropped (a section is an area)."""
    if g is None or g.is_empty:
        return EMPTY
    if not g.is_valid:
        g = shapely.make_valid(g)
    parts = _polygons_of(g)
    if not parts:
        return EMPTY
    if len(parts) == 1:
        return orient(parts[0], sign=1.0)
    mp = MultiPolygon([orient(p, sign=1.0) for p in parts])
    if mp.is_valid:
        return mp
    return as_section(shapely.union_all(parts))


def _from_parts(polys: Sequence) -> Any:
    """The slicer's polygon list of one layer → a section that keeps every polygon AS IS (same order, same
    coordinates) when they are disjoint — `pipeline.slice_sections` gets them back unchanged — else their union."""
    polys = [p for p in polys if p is not None and not p.is_empty and p.area > 0]
    if not polys:
        return EMPTY
    if len(polys) == 1:
        return polys[0]
    mp = MultiPolygon(list(polys))
    if mp.is_valid:
        return mp
    return as_section(shapely.union_all(list(polys)))


def section_parts(g) -> list:
    """The polygons of a section, in their stored order (exterior CCW, holes CW)."""
    return [orient(p, sign=1.0) for p in _polygons_of(g)]


def pillar_disc(xy, radius_mm: float):
    return Point(float(xy[0]), float(xy[1])).buffer(float(radius_mm), quad_segs=max(2, PILLAR_SEGMENTS // 4))


def pillar_centers_at(stack: SectionStack, k: int) -> list[tuple[float, float, float]]:
    """[(x, y, r)] of the pillar drops on layer k."""
    out = []
    for p in stack.pillars or []:
        i = int(k) - int(p.k0)
        if 0 <= i < len(p.centers) and p.centers[i] is not None:
            c = p.centers[i]
            out.append((float(c[0]), float(c[1]), float(p.radius_mm)))
    return out


def layer_geometry(stack: SectionStack, k: int):
    """What layer k deposits by design: its section ∪ its pillar drops (a valid section)."""
    sec = stack.sections[k] if 0 <= k < len(stack.sections) else EMPTY
    if sec is None:
        sec = EMPTY
    drops = pillar_centers_at(stack, k)
    if not drops:
        return sec
    return as_section(shapely.union_all([sec] + [pillar_disc((x, y), r) for x, y, r in drops]))


def plain_stack(stack: SectionStack, profile=None) -> SectionStack:
    """The design as its STL reopens (v1.1 G, the optimizer's offer gate, `candidates.stl_gate`): every layer its
    section ∪ its pillar drops (`layer_geometry`) as the mesh holds it — the noise the slicer never prints left out
    (`clean_section`) and the hairlines closed (`regularize_section`) — and NO `PillarSpec`.  An STL is cut back into
    sections, and the slicer finds its columns in them by itself (classify R1): a strut it was told about in the
    design's own slice is a plain section again.  Same z grid, name and meta (a copy)."""
    lim = noise_limits(stack, profile)
    secs = []
    for k in range(stack.n_layers):
        g = layer_geometry(stack, k)
        secs.append(EMPTY if g is None or g.is_empty else regularize_section(clean_section(g, lim)))
    return derive(stack, sections=secs, pillars=[])


def layer_area_mm2(stack: SectionStack) -> np.ndarray:
    return np.array([float(layer_geometry(stack, k).area) for k in range(stack.n_layers)])


def volume_mm3(stack: SectionStack) -> float:
    """Design volume: Σ layer area × layer height (sections ∪ pillar drops)."""
    return float(layer_area_mm2(stack).sum() * stack.layer_height_mm)


def layer_bounds_mm(stack: SectionStack) -> np.ndarray:
    """Slab boundaries b[0..n] (mm): layer k fills [b[k], b[k+1]); interior boundaries are the mid-points between slice
    planes, the ends ± h/2 — so adjacent prisms share their boundary EXACTLY (one float)."""
    z = np.asarray(stack.z_mm, dtype=float)
    h = float(stack.layer_height_mm)
    if len(z) == 0:
        return np.zeros(1)
    b = np.empty(len(z) + 1)
    b[0] = z[0] - h / 2.0
    b[-1] = z[-1] + h / 2.0
    if len(z) > 1:
        b[1:-1] = (z[:-1] + z[1:]) / 2.0
    return b


def bounds_xy(stack: SectionStack) -> Optional[tuple[float, float, float, float]]:
    """(xmin, ymin, xmax, ymax) over every layer's geometry, None when the stack is empty."""
    lo = np.array([np.inf, np.inf])
    hi = -lo
    for k in range(stack.n_layers):
        g = layer_geometry(stack, k)
        if g.is_empty:
            continue
        b = g.bounds
        lo = np.minimum(lo, b[:2])
        hi = np.maximum(hi, b[2:])
    if not np.all(np.isfinite(lo)):
        return None
    return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])


def derive(stack: SectionStack, *, sections: Optional[list] = None, pillars: Optional[list] = None,
           op: Optional[str] = None, params: Optional[dict] = None, name: Optional[str] = None) -> SectionStack:
    """A NEW stack from `stack` (never mutated): the given sections / pillars (default: copies of the old lists), the
    same z grid, a deep copy of the meta with ``{"op": op, "params": params}`` appended to ``meta["ops"]`` (the
    provenance `candidates.save_candidate` writes)."""
    meta = copy.deepcopy(stack.meta or {})
    if op is not None:
        meta.setdefault("ops", [])
        meta["ops"] = list(meta["ops"]) + [{"op": op, "params": _jsonable(params or {})}]
    return SectionStack(sections=list(stack.sections if sections is None else sections), z_mm=list(stack.z_mm),
                        layer_height_mm=float(stack.layer_height_mm), name=stack.name if name is None else name,
                        pillars=[copy.deepcopy(p) for p in (stack.pillars if pillars is None else pillars)],
                        meta=meta)


def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return str(v)


# --------------------------------------------------------------------------- #
# mesh → stack
# --------------------------------------------------------------------------- #
@dataclass
class PreparedSource:
    """The mesh as `slice_mesh_obj` would slice it, and how it got there."""
    mesh: Any                        # repaired, scaled, base at z = 0, XY centred (trimesh)
    factor: float                    # uniform scale applied to the mesh as loaded
    scale_note: str
    repairs: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    z_tol_layers: float = 1e-3       # pipeline.z_tol_layers of the source at this factor
    capped_by_width: bool = False
    source_extents_mm: tuple = ()
    target_height_mm: Optional[float] = None
    max_width_mm: Optional[float] = None
    #: v1.3: the Z factor when the height is scaled separately (a box with `separate_z`), else None
    z_factor: Optional[float] = None
    #: v1.3: the box (x, y, z mm; None = no limit on that axis) the size was fitted into, else None
    box_mm: Optional[tuple] = None


def box_fit(extents, box_mm: Sequence, layer_height_um: float, *, separate_z: bool = False):
    """v1.3: `sizing.fit_box` of a mesh of `extents` (mm, as loaded) into ``box_mm`` = (x, y, z) mm (None = no
    limit on that axis) — the Size step's *Fit in a box*, with ``separate_z`` its *Scale height separately*.  Returns
    the `sizing.FitResult` (`scale` for X / Y, `z_factor` for Z).  ValueError when no limit is given."""
    from ..sizing import FitBox, fit_box
    b = list(box_mm) + [None] * (3 - len(box_mm))
    um = [None if v is None else float(v) * 1000.0 for v in b[:3]]
    return fit_box([float(v) for v in extents], FitBox(max_width_um=um[0], max_depth_um=um[1], max_height_um=um[2]),
                   float(layer_height_um), separate_height=bool(separate_z))


def envelope_factor(extents, *, target_height_mm: Optional[float] = None, max_width_mm: Optional[float] = None,
                    scale: Optional[float] = None) -> tuple[float, bool]:
    """(uniform factor, capped_by_width) for a mesh of `extents` (as loaded): the target height or the scale (else
    1), then capped so max(X, Y) × factor ≤ max_width_mm."""
    ex = [float(v) for v in extents]
    if target_height_mm is not None and scale is not None:
        raise ValueError("give a target height or a scale, not both")
    for label, v in (("target height", target_height_mm), ("max width", max_width_mm), ("scale", scale)):
        if v is not None and not (isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) > 0):
            raise ValueError(f"{label} must be a positive number (got {v!r})")
    if target_height_mm is not None:
        if not ex[2] > 0:
            raise ValueError("mesh has zero Z extent; cannot scale to a height")
        f = float(target_height_mm) / ex[2]
    else:
        f = 1.0 if scale is None else float(scale)
    capped = False
    if max_width_mm is not None:
        w = max(ex[0], ex[1])
        if w * f > float(max_width_mm) * (1.0 + 1e-12) and w > 0:
            f = float(max_width_mm) / w
            capped = True
    return f, capped


def prepare_source(mesh, profile, *, target_height_mm: Optional[float] = None, max_width_mm: Optional[float] = None,
                   scale: Optional[float] = None, center_xy: bool = True, box_mm: Optional[Sequence] = None,
                   separate_z: bool = False) -> PreparedSource:
    """Repair, scale (with the width cap) and centre `mesh` exactly as `pipeline.slice_mesh_obj` does.  v1.3:
    ``box_mm`` = (x, y, z) mm fits the mesh into that box as the Size step's *Fit in a box* does (`box_fit`; the target
    height, max width and scale are then not used), with ``separate_z`` the height scaled on its own."""
    from ..io.stl import prepare_mesh, repair_if_needed
    from ..pipeline import z_tol_layers
    if mesh is None or len(getattr(mesh, "faces", [])) == 0:
        raise ValueError("empty mesh (no faces): nothing to cut into sections")
    notes: list[str] = []
    repairs: list[str] = []
    design = read_design_header(mesh)                 # v1.1 fix round (F2): an STL ajslice exported
    if design is not None and center_xy:
        # its XY frame IS the design's (the .lsp's): re-centring it on its bounding box moved every layer by the
        # design's own off-centre ((3.6, 2.7) µm on the link pair's solid body)
        center_xy = False
        notes.append(f"an ajslice design ({design['text']}): its own XY placement is kept")
    try:
        mesh, repairs = repair_if_needed(mesh)
    except Exception as exc:                          # best effort, as the pipeline
        notes.append(f"mesh repair failed ({exc}); cut as loaded")
    src_ext = tuple(float(v) for v in mesh.extents)
    if not src_ext[2] > 1e-12:
        raise ValueError("zero-height mesh (Z extent 0): a flat sheet has no layers")
    if box_mm is not None:                            # v1.3: the Size step's box (+ height scaled separately)
        fit = box_fit(src_ext, box_mm, float(profile.layer_height_um), separate_z=separate_z)
        f, fz = float(fit.scale), float(fit.z_factor)
        ztol = z_tol_layers(mesh, fz, profile.layer_height_mm)
        pm, note = prepare_mesh(mesh, scale=f, z_scale=fit.z_scale, center_xy=center_xy)
        note += "; " + fit.line() + "".join(f"; {n}" for n in fit.notes)
        return PreparedSource(mesh=pm, factor=f, scale_note=note, repairs=list(repairs), notes=notes,
                              z_tol_layers=float(ztol), capped_by_width=False, source_extents_mm=src_ext,
                              target_height_mm=None, max_width_mm=None,
                              z_factor=None if fit.z_scale is None else float(fit.z_scale),
                              box_mm=tuple(None if v is None else float(v) for v in list(box_mm)[:3]))
    f, capped = envelope_factor(src_ext, target_height_mm=target_height_mm, max_width_mm=max_width_mm, scale=scale)
    ztol = z_tol_layers(mesh, f, profile.layer_height_mm)
    if target_height_mm is not None and not capped:
        pm, note = prepare_mesh(mesh, target_height_mm=target_height_mm, center_xy=center_xy)   # same float path
    else:
        pm, note = prepare_mesh(mesh, scale=f, center_xy=center_xy)
    if capped:
        note += (f"; capped by the {max_width_mm * 1000:g} um max width (uniform scale: "
                 f"{float(pm.extents[2]) * 1000:.1f} um tall instead of the target)")
    return PreparedSource(mesh=pm, factor=float(f), scale_note=note, repairs=list(repairs), notes=notes,
                          z_tol_layers=float(ztol), capped_by_width=capped, source_extents_mm=src_ext,
                          target_height_mm=target_height_mm, max_width_mm=max_width_mm)


def stack_from_prepared(src: PreparedSource, profile, *, name: str = "", source: Optional[str] = None,
                        z0_mm: Optional[float] = None) -> SectionStack:
    """Cut the sections of a `prepare_source` result at the pipeline's slice planes (min trace 0: every contour)."""
    from ..slicer.slice import layer_heights, section_polygons
    m = src.mesh
    lo_z, hi_z = (float(v) for v in m.bounds[:, 2])
    zs = lo_z if z0_mm is None else float(z0_mm)
    dz = float(profile.layer_height_mm)
    heights = layer_heights(zs, hi_z, dz, src.z_tol_layers) if hi_z > zs else np.zeros(0)
    stats: dict = {}
    secs = section_polygons(m, heights, min_trace_mm=0.0, stats=stats) if len(heights) else []
    sections = [_from_parts(kept) for kept, _ in secs]
    st = {k: (float(v) if isinstance(v, float) else int(v)) for k, v in stats.items()
          if k in ("open_contours", "layers_with_open_contours", "first_open_plane")}
    meta = {"source": source or "", "scale": float(src.factor), "scale_note": src.scale_note,
            "target_height_mm": src.target_height_mm, "max_width_mm": src.max_width_mm,
            "capped_by_width": bool(src.capped_by_width),
            "source_extents_mm": [float(v) for v in src.source_extents_mm],
            "extents_mm": [float(v) for v in m.extents], "repairs": list(src.repairs), "notes": list(src.notes),
            "z_tol_layers": float(src.z_tol_layers), "slice_stats": st, "ops": [],
            "preset": getattr(profile, "preset_label", ""), "layer_height_um": float(profile.layer_height_um)}
    if getattr(src, "box_mm", None) is not None:      # v1.3: fitted into a box (+ Z scaled on its own)
        meta["box_mm"] = list(src.box_mm)
        meta["z_scale"] = src.z_factor
    meta.update(_noise_meta(profile))                 # v1.1 fix round (F2): what `stack_to_mesh` may leave out
    return SectionStack(sections=sections, z_mm=[float(z) for z in heights], layer_height_mm=dz, name=name,
                        pillars=[], meta=meta)


def stack_from_mesh(mesh, profile, *, target_height_mm: Optional[float] = None,
                    max_width_mm: Optional[float] = None, scale: Optional[float] = None,
                    name: str = "", box_mm: Optional[Sequence] = None, separate_z: bool = False) -> SectionStack:
    """The design as layer sections (contract): scaled like the pipeline (target height or scale, capped by
    ``max_width_mm``; v1.3: or fitted into ``box_mm``, `prepare_source`), cut at the slice planes with
    `slicer.slice.section_polygons` (min trace 0), keeping ``meta["scale"]`` and the source.  ValueError for an
    empty / zero-height mesh or a bad size."""
    src = prepare_source(mesh, profile, target_height_mm=target_height_mm, max_width_mm=max_width_mm, scale=scale,
                         box_mm=box_mm, separate_z=separate_z)
    return stack_from_prepared(src, profile, name=name, source=(getattr(mesh, "metadata", None) or {}).get("file_name"))


def stack_from_plan(plan, *, name: str = "") -> SectionStack:
    """A stack from a BuildPlan's layers (a SliceResult without a mesh): plan.design[k] when set, else the union of
    the layer's design polygons and what the min-trace filter dropped (the design as drawn)."""
    layers = list(plan.layers)
    dz = float(plan.profile.layer_height_mm)
    secs, zs = [], []
    for L in layers:
        g = (plan.design or {}).get(L.k)
        if g is None:
            g = shapely.union_all(list(L.polygons) + list(getattr(L, "dropped_polygons", []) or [])) \
                if (L.polygons or getattr(L, "dropped_polygons", None)) else EMPTY
        secs.append(as_section(g))
        zs.append(float(L.z_mm))
    return SectionStack(sections=secs, z_mm=zs, layer_height_mm=dz, name=name or plan.name, pillars=[],
                        meta={"source": plan.source_stl or plan.name, "scale": 1.0, "scale_note": plan.scale_note,
                              "ops": [], "from_plan": True, **_noise_meta(plan.profile)})


# --------------------------------------------------------------------------- #
# stack → mesh
# --------------------------------------------------------------------------- #
def _cross_section(polys: list):
    import manifold3d as m3
    contours = []
    for p in polys:
        p = orient(p, sign=1.0)
        ext = np.asarray(p.exterior.coords, dtype=float)[:-1]
        if len(ext) >= 3:
            contours.append(ext)
        for r in p.interiors:
            c = np.asarray(r.coords, dtype=float)[:-1]
            if len(c) >= 3:
                contours.append(c)
    return m3.CrossSection(contours, m3.FillRule.Positive) if contours else None


#: collinear vertices closer than this to the line through their neighbours are removed before a section is
#: extruded or compared (1 pm, ours): the cut of a vertical wall puts its vertices at different places along the same
#: edges on every layer (the tessellation's diagonals), so identical sections only compare equal — and coincident
#: walls only share vertices in the manifold union (21 s → 2.5 s on the mushroom) — once those are gone
CANON_TOL_MM = 1e-9
#: `stack_to_mesh` simplifies each section by this much before extruding (10 nm, ours): the manifold union slows
#: to a crawl on nearly coincident walls subdivided differently (offset arcs whose chords are nanometres apart)
MESH_TOL_MM = 1e-5
#: a stack with more section coordinates than this is meshed at a coarser tolerance (MESH_TOL_COARSE_MM, in turn) until
#: it fits: the manta (1.44 M faces, 250 distinct layers) took 1.76 GB in the manifold union at 10 nm.  The mesh is
#: the 3D view, the heat map and the saved STL; the print plan is sliced from the stack itself (ours; at 1 µm the manta
#: meshes in 15 s and 578 MB, volume within 0.03 %)
MESH_MAX_COORDS = 120_000
MESH_TOL_COARSE_MM = (2.5e-4, 1e-3)


def _canon(g):
    """Collinear vertices removed, rings normalised (start vertex, orientation, part order): equal shapes → equal
    coordinates."""
    if g is None or g.is_empty:
        return EMPTY
    # normalise FIRST: each ring then starts at its lexicographic minimum, a true corner (Douglas-Peucker never drops a
    # ring's start point, so a collinear start would survive and differ from layer to layer)
    c = shapely.simplify(shapely.normalize(g), CANON_TOL_MM, preserve_topology=True)
    if c.is_empty or not c.is_valid:
        c = as_section(c) if not c.is_empty else g
    return shapely.normalize(c)


#: two consecutive layers whose shapes differ by less than this (Hausdorff, mm) are ONE run for the mesh, the voxels
#: and the metrics (0.1 µm, ours [ASSUMED] — 1/560 of a 56 µm bead): a curved wall is cut into a slightly different
#: polyline on every layer, which would otherwise make every layer its own prism (and the manifold union of hundreds
#: of nearly coincident walls slow) — the stack itself is never changed
RUN_TOL_MM = 1e-4


def same_shape(a, b, tol_mm: float = RUN_TOL_MM, *, ca=None, cb=None) -> bool:
    """True when `a` and `b` are the same shape within `tol_mm`: the same part / hole counts, bounds within tol, then
    an exact match after `_canon` (`ca` / `cb` = their `_canon` forms when already known) or the Hausdorff distance
    ≤ tol."""
    if a is b:
        return True
    ea, eb = (a is None or a.is_empty), (b is None or b.is_empty)
    if ea or eb:
        return ea and eb
    if np.max(np.abs(np.asarray(a.bounds) - np.asarray(b.bounds))) > tol_mm:
        return False
    pa, pb = _polygons_of(a), _polygons_of(b)
    if len(pa) != len(pb) or sum(len(p.interiors) for p in pa) != sum(len(p.interiors) for p in pb):
        return False
    if abs(a.area - b.area) > 2.0 * tol_mm * max(a.length, b.length) + 1e-15:
        return False
    try:
        if shapely.equals_exact(_canon(a) if ca is None else ca, _canon(b) if cb is None else cb, tolerance=1e-12):
            return True
        # what differs must be slivers thinner than tol (O(n log n); the vertex-to-outline test this replaced took
        # over a second per pair on supports with many arc vertices)
        dif = shapely.symmetric_difference(a, b)
        if dif.is_empty:
            return True
        if dif.area > tol_mm * max(a.length, b.length):
            return False
        return bool(dif.buffer(-tol_mm / 2.0, quad_segs=2).is_empty)
    except Exception:
        return False


def layer_runs(stack: SectionStack, tol_mm: float = RUN_TOL_MM) -> list[tuple[int, int]]:
    """[(k0, k1)): consecutive layers whose geometry (section ∪ pillar drops) is the same as the run's FIRST layer
    within `tol_mm` (so the error never accumulates).  Cached on the stack object while its section and pillar
    lists hold the same objects (operators build new stacks; they never mutate one)."""
    n = stack.n_layers
    sig = (float(tol_mm), n, tuple(map(id, stack.sections)), tuple(map(id, stack.pillars or [])))
    hit = getattr(stack, "_runs_cache", None)
    if hit is not None and hit[0] == sig:
        return list(hit[1])
    out: list[tuple[int, int]] = []
    k = 0
    while k < n:
        g0 = layer_geometry(stack, k)
        c0 = _canon(g0)
        j = k + 1
        while j < n:
            gj = layer_geometry(stack, j)
            if not (gj is g0 or (gj.wkb == g0.wkb) or same_shape(gj, g0, tol_mm, cb=c0)):
                break
            j += 1
        out.append((k, j))
        k = j
    try:
        stack._runs_cache = (sig, list(out))
    except Exception:                                  # a frozen / slotted stand-in: no cache
        pass
    return out


def _same(a, b) -> bool:
    """Same shape (after `_canon`, within 1e-12 mm per vertex)."""
    if a is b:
        return True
    if a is None or b is None:
        return False
    if a.is_empty and b.is_empty:
        return True
    if a.is_empty != b.is_empty:
        return False
    try:
        return bool(shapely.equals_exact(_canon(a), _canon(b), tolerance=1e-12))
    except Exception:
        return False


#: v1.6: a leaning prism's axis goes through each drop's centre at its own slice plane (see `_pillar_solids`).
#: False builds the v1.1 axis (first drop's centre on the bottom slab face to the last one's on the top face) — kept
#: only so `test_v11_p2` can rebuild the pinch defect its repair (PINCH_GROW_MM) answers; that fixture no longer pinches
PRISM_THROUGH_DROPS = True


def _pillar_solids(m3, p, b, n: int, segs: int, grow_mm: float = 0.0, info: Optional[dict] = None) -> list:
    """A pillar's drops as solids: each run of drops whose centre moves by the same step every layer (a straight strut,
    G3's re-angled braces; a vertical run has step 0) is ONE prism — the hull of its bottom and top discs — instead of a
    cylinder per layer (the Eiffel's 337 G3 struts: 30,000 cylinders, 48 s and 350 MB in the union).  Same volume; the
    2 µm staircase of the drops becomes a straight side.  ``grow_mm`` > 0 widens the leaning prisms (only those) by that
    much — `_stack_mesh`'s pinch repair (PINCH_GROW_MM); ``info["hulls"]`` counts the leaning prisms."""
    out = []
    r = float(p.radius_mm)
    rh = r if not grow_mm else r + float(grow_mm)
    cents = [None if c is None else (float(c[0]), float(c[1])) for c in p.centers]
    k0 = int(p.k0)
    i = 0
    tol = 1e-7                                          # 0.1 nm: the steps of a linear interpolation, float noise
    while i < len(cents):
        if cents[i] is None or not 0 <= k0 + i < n:
            i += 1
            continue
        j = i + 1
        step = None
        while j < len(cents) and cents[j] is not None and k0 + j < n:
            s = (cents[j][0] - cents[j - 1][0], cents[j][1] - cents[j - 1][1])
            if step is None:
                step = s
            elif abs(s[0] - step[0]) > tol or abs(s[1] - step[1]) > tol:
                break
            j += 1
        ka, kb = k0 + i, min(k0 + j, n)                 # drops i … j-1 on layers ka … kb-1
        za, zb = float(b[ka]), float(b[kb])
        c0, c1 = cents[i], cents[j - 1]
        if c0 == c1 or j - i == 1:
            out.append(m3.Manifold.cylinder(zb - za, r, circular_segments=segs).translate((c0[0], c0[1], za)))
        else:
            # v1.6 (F3: the SYNTH table's STL reopened with 9 FAIL layers its design does not have): the prism's
            # axis goes through every drop's centre at its own slice plane (mid-slab) — its end discs half a step
            # beyond the first and last drop, on the slab faces.  It used to run from the first drop's centre on the
            # bottom face to the last one's on the top face, so each re-cut drop sat up to half a step off its centre
            # and the step where two runs meet grew by half of each run's step: a strut leaning near the critical
            # angle then failed ANGLE on reopen (2.19 → 4.1 µm at a 2.38 µm limit, preset 300; ours)
            h = (zb - za) / (j - i)
            sx, sy = (c1[0] - c0[0]) / (j - i - 1), (c1[1] - c0[1]) / (j - i - 1)
            if not PRISM_THROUGH_DROPS:                 # (the v1.1 axis: test_v11_p2 rebuilds its pinch defect)
                sx = sy = 0.0
            lo = m3.Manifold.cylinder(h * 1e-3, rh, circular_segments=segs).translate(
                (c0[0] - 0.5 * sx, c0[1] - 0.5 * sy, za))
            hi = m3.Manifold.cylinder(h * 1e-3, rh, circular_segments=segs).translate(
                (c1[0] + 0.5 * sx, c1[1] + 0.5 * sy, zb - h * 1e-3))
            out.append(m3.Manifold.batch_hull([lo, hi]))
            if info is not None:
                info["hulls"] = info.get("hulls", 0) + 1
        i = j
    return out


#: v1.1 fix round (F2: the jointed manta's STL was 69.5 MB with 782 zero-volume shells, the link pair's
#: solid body 1 body + 210–292).  What the STL leaves out of a section — only what the slicer itself never prints, so
#: a reopened design slices the same (ours):
#: * an island smaller than the slicer's own noise area, (droplet × `slicer.widen.NOISE_SIDE_DROPLETS`)² (1 µm² at a
#:   30 µm droplet): `widen` keeps such a piece dropped even when thin features are widened;
#: * a hole that a tenth of a trace (line width × HOLE_FILL_TRACE_SHARE, 5.6 µm at 300-LFP) cannot get into — its
#:   inscribed circle is narrower — or that is smaller than the noise area: the slicer prints over every hole narrower
#:   than the min trace (`slicer.slice.close_subtrace_holes`), and filling it moves no outline by more than half that
#:   width.  The link pair's fused links had 2 such holes per layer (≈ 7 nm², and 14 of 0.3–1.4 µm), each an inward
#:   void shell in the STL [ASSUMED share, ours].
HOLE_FILL_TRACE_SHARE = 0.1
#: the droplet / printed line width used for those limits when neither a profile nor the stack's meta gives them: the
#: presets 300 and 300-LFP both print a 30 µm droplet; 56.3 µm is 300-LFP's line [ASSUMED fallback for old stacks]
DEFAULT_DROPLET_UM = 30.0
DEFAULT_LINE_WIDTH_UM = 56.3
#: `Manifold.simplify` tolerance after the union, mm: no surface moves by more than this — coplanar slab faces merge,
#: collinear seams and sub-nanometre edges collapse; the section tolerance in use, between this and MESH_TOL_MM (ours)
MESH_MERGE_TOL_MM = 1e-6
#: v1.1 fix round 2 (F3: Benchy's 300 solid #1 reopened with a FAIL at layer 203).  The slicer joins the
#: cut points of a mesh that round to the same 10 nm cell (trimesh `tol_path.merge_digits` = 5) before it builds its
#: loops.  Two walls of one section closer than that — a hairline crack or spike the repair's offsets leave, 3.5 nm
#: wide and 0.6 µm long twice on that design's layer 204 — become one point, the loops cross, and the re-cut layer came
#: back 45 % short (25,505 µm² of 44,576; the mesh itself was right: cut with exact end points it gives 44,575).  Every
#: section is opened, then closed, by this radius (mitre joins, so the outline elsewhere stays where it is) before it
#: is extruded: no neck and no gap narrower than twice it is left — 50 nm, 3.5 × the 14 nm a 10 nm cell spans
#: diagonally (ours)
MESH_HAIRLINE_MM = 2.5e-5
#: … and consecutive vertices closer than this are merged (an edge shorter than a cell pinches the loop the same way;
#: Benchy's layer 204 had a 6.4 nm edge) (ours)
MESH_MIN_EDGE_MM = 2e-5
#: a part of a section no larger than this many printed lines across (its bounding box) is meshed at MESH_TOL_MM
#: whatever the coarse tolerance: the slicer prints a compact part as a drop column and checks the lean of its centre
#: layer to layer, and a simplified small blob moves its centre by more than the 2 % slack of the step (the LFP
#: jointed manta at 1 µm: columns P001 / P005 FAILed ANGLE at 52.0–54.9° < 55° on 9 layers) (ours)
SMALL_PART_LINES = 4.0
#: the stronger radii a layer is rebuilt with when its re-cut still comes back wrong (`verified_mesh`'s repair; each
#: ≤ 1/50 of the narrowest trace an AJ300 preset prints) (ours)
MESH_REPAIR_HAIRLINE_MM = (2.5e-4, 1e-3)
#: v1.1 P2 (the truss tower's preserve candidate: its STL refused "not closed", 17 edges used by 4 faces).  A leaning
#: strut's prism (`_pillar_solids`: the hull of its first and last drop) has exactly the drop's disc as its
#: cross-section once on every layer (until v1.6 at z = za + m·h·n/(n−1), drop m of n, the truss's 89-drop struts every
#: 2.023 µm; since v1.6 at the layer's own slice plane).  Where the layer's section, or a void in it, runs along
#: that same disc, the prism's
#: side faces and the section's walls cross in one line at all 24 corners at once; the manifold union resolves the tie
#: with coincident vertices (1,659 pairs on the truss), and the weld onto the STL grid joins them into pinch edges.  A
#: mesh that has such an edge is rebuilt with every leaning prism this much wider (more material, never less; 1/1100 of
#: a 56 µm trace), once per step listed here, until none is left; a mesh without one is never rebuilt.  One step: on
#: the truss at the 300 (11 pinch edges, 3 left at 50 nm and at 100 nm alike) a second rebuild only cost time, and
#: `verified_mesh`'s stronger hairlines close those (ours)
PINCH_GROW_MM = (5e-5,)
_MITRE = {"join_style": "mitre", "mitre_limit": 10.0}
#: the version of what `stack_to_mesh` returns (metadata "ajslice_mesh"): a candidate mesh carrying it is reused for
#: Export as is, older ones are rebuilt from the stack (v1.1 fix round 2, F3 — 3: the hairlines opened and closed;
#: 4: coarse meshes step-safe, their small parts exact; 5: noise shells dropped face by face, the voids kept;
#: 6 — Tartnik 1.7a row E: a void the slicer prints over on every layer, narrower than the min trace, filled)
MESH_FORMAT = 6
#: the binary STL header of a design ajslice writes (80 bytes): "ajslice <version> optimized design <name>"
DESIGN_HEADER_PREFIX = "ajslice "
_DESIGN_HEADER_RE = re.compile(r"^ajslice (\S+) optimized design ?(.*)$")


def _noise_meta(profile) -> dict:
    """The droplet and line width of the profile a stack was cut for (µm) — `stack_to_mesh`'s noise limits."""
    from ..model import record_key
    out = {}
    for key, attr in ((record_key("arc_diameter_um"), "arc_diameter_um"), ("line_width_um", "line_width_um")):
        try:
            v = float(getattr(profile, attr))
            if math.isfinite(v) and v > 0:
                out[key] = v
        except Exception:
            pass
    return out


def noise_limits(stack: Optional[SectionStack] = None, profile=None) -> dict:
    """{"noise_area_mm2", "hole_width_mm", "arc_diameter_um", "line_width_um", "basis"} — what the exported mesh leaves out
    (see HOLE_FILL_TRACE_SHARE): from the profile, else the stack's meta, else the usual 30 µm droplet [ASSUMED]."""
    from ..model import read_record_value
    from ..slicer.widen import NOISE_SIDE_DROPLETS
    src = _noise_meta(profile) if profile is not None else {}
    basis = "profile" if src else ""
    meta = (getattr(stack, "meta", None) or {}) if stack is not None else {}
    if not src and read_record_value(meta, "arc_diameter_um"):        # the meta's key: the record's (an earlier name)
        src = {"arc_diameter_um": float(read_record_value(meta, "arc_diameter_um")),
               "line_width_um": float(meta.get("line_width_um") or DEFAULT_LINE_WIDTH_UM)}
        basis = "stack meta"
    d_um = float(read_record_value(src, "arc_diameter_um") or DEFAULT_DROPLET_UM)
    w_um = float(src.get("line_width_um") or DEFAULT_LINE_WIDTH_UM)
    out = {"noise_area_mm2": (d_um / 1000.0 * NOISE_SIDE_DROPLETS) ** 2,
           "hole_width_mm": HOLE_FILL_TRACE_SHARE * w_um / 1000.0, "arc_diameter_um": d_um, "line_width_um": w_um,
           "basis": basis or "default [ASSUMED]"}
    try:                                               # 1.7a row E: cavities the slicer prints over (profile only)
        mt = float(getattr(profile, "min_trace_um")) if profile is not None else 0.0
    except Exception:
        mt = 0.0
    if math.isfinite(mt) and mt > 0:
        out["min_trace_mm"] = mt / 1000.0
    return out


def _narrower_than(poly, width_mm: float) -> bool:
    """True when no disc `width_mm` across fits in `poly` (an erosion by half of it leaves nothing).  2·area /
    perimeter is at most the inscribed diameter, so a wider mean width answers without the erosion."""
    a = float(poly.area)
    if a <= 0:
        return True
    if 2.0 * a / max(float(poly.length), 1e-30) >= width_mm:
        return False
    return bool(poly.buffer(-width_mm / 2.0, quad_segs=2).is_empty)


def clean_section(g, lim: dict, stats: Optional[dict] = None):
    """A section without the noise the slicer never prints (islands under the noise area, holes narrower than
    ``lim["hole_width_mm"]`` or under the noise area) — the mesh / STL form only; the stack is never changed."""
    if g is None or g.is_empty:
        return EMPTY
    area_min, w = float(lim["noise_area_mm2"]), float(lim["hole_width_mm"])
    out, changed = [], False
    for p in _polygons_of(g):
        if p.area < area_min:
            changed = True
            if stats is not None:
                stats["islands"] = stats.get("islands", 0) + 1
                stats["island_area_mm2"] = stats.get("island_area_mm2", 0.0) + float(p.area)
            continue
        keep = []
        for r in p.interiors:
            h = Polygon(r)
            if abs(h.area) < area_min or _narrower_than(h, w):
                changed = True
                if stats is not None:
                    stats["holes"] = stats.get("holes", 0) + 1
                    stats["hole_area_mm2"] = stats.get("hole_area_mm2", 0.0) + abs(float(h.area))
                continue
            keep.append(r)
        out.append(p if len(keep) == len(p.interiors) else Polygon(p.exterior, keep))
    if not changed:
        return g
    if not out:
        return EMPTY
    return orient(out[0], sign=1.0) if len(out) == 1 else as_section(MultiPolygon(out))


def regularize_section(g, radius_mm: Optional[float] = None, min_edge_mm: Optional[float] = None):
    """The section as the mesh holds it (v1.1 fix round 2, F3): opened, then closed, by `radius_mm` (default
    MESH_HAIRLINE_MM; mitre joins) — a neck or a gap narrower than twice it is gone, every other outline stays where it
    was — and no edge shorter than `min_edge_mm` (default MESH_MIN_EDGE_MM).  The design (the stack) is never changed
    by this."""
    radius_mm = MESH_HAIRLINE_MM if radius_mm is None else radius_mm
    min_edge_mm = MESH_MIN_EDGE_MM if min_edge_mm is None else min_edge_mm
    if g is None or g.is_empty or not radius_mm > 0:
        return g
    r = float(radius_mm)
    try:
        out = g.buffer(-r, **_MITRE).buffer(2.0 * r, **_MITRE).buffer(-r, **_MITRE)
        if min_edge_mm and min_edge_mm > 0 and not out.is_empty:
            q = shapely.remove_repeated_points(out, float(min_edge_mm))
            out = q if q.is_valid else shapely.make_valid(q)
        return as_section(out)
    except Exception:                                  # GEOS on a degenerate input: the section as it is
        return as_section(g)


def mesh_section(g, lim: dict, radius_mm: Optional[float] = None, stats: Optional[dict] = None):
    """The section as the mesh holds it: `clean_section`, then `regularize_section` — and no hole that the
    regularisation itself sealed and `clean_section` would have left out.  Closing a gap under twice the hairline
    radius can shut a notch of the outline that was open to the outside through it (chain3's loose parts at 300: four
    notches of about 4.2 µm², 4.4 × 1.9 µm, on its layer 3 — eight one-layer voids in the STL, ours); such a hole is
    noise by `clean_section`'s own rule, which ran before it existed.  A hole of the cleaned section is never one."""
    c = clean_section(g, lim, stats)
    out = regularize_section(c, radius_mm)
    if out is None or out.is_empty or out is c:
        return out
    polys = _polygons_of(out)
    if not any(p.interiors for p in polys):
        return out
    had = [Polygon(r) for p in _polygons_of(c) for r in p.interiors]
    tree = shapely.STRtree(had) if had else None
    area_min, w = float(lim["noise_area_mm2"]), float(lim["hole_width_mm"])
    res, changed = [], False
    for p in polys:
        keep = []
        for r in p.interiors:
            h = Polygon(r)
            old = tree is not None and any(h.relate_pattern(had[int(i)], "T********")
                                           for i in tree.query(h, predicate="intersects"))
            if not old and (abs(h.area) < area_min or _narrower_than(h, w)):
                changed = True
                if stats is not None:
                    stats["sealed_holes"] = stats.get("sealed_holes", 0) + 1
                continue
            keep.append(r)
        res.append(p if len(keep) == len(p.interiors) else Polygon(p.exterior, keep))
    if not changed:
        return out
    return orient(res[0], sign=1.0) if len(res) == 1 else as_section(MultiPolygon(res))


def step_limit_mm(stack: SectionStack, profile) -> Optional[float]:
    """dz / tan(θc): the step the slicer's SUPPORT check allows between two layers (`slicer.support`: "the part of
    layer k's sliced section farther than dz/tan(θc) from layer k−1's section"); None without a profile."""
    try:
        c = float(profile.critical_angle_deg)
    except Exception:
        return None
    if not 0.0 < c < 90.0:
        return None
    return float(stack.layer_height_mm) / math.tan(math.radians(c))


def step_safe(g, design, below, below_design, step_mm: float):
    """`g` (a simplified section) without what sticks out farther than `step_mm` from `below` (the simplified layer
    under it, already step-safe) where the design (`design` over `below_design`) does not stick out — v1.1 fix round 2
    (F3).  An optimized design keeps its steps within 2 % of the limit (28 nm at 55°); outlines simplified by a
    fraction of a µm tip some of them over (the LFP jointed manta: 155 layers FAILed on reopen at 1 µm, 11 at
    0.5 µm), and a layer meshed exactly over a simplified one tipped every time.  What is cut is a sliver at most as
    thick as the simplification moved the outlines; the reopen check stays the final word.  Returns `g` itself when
    nothing sticks out."""
    if g is None or g.is_empty or below is None or below.is_empty:
        return g
    try:
        over = shapely.difference(g, below.buffer(step_mm, quad_segs=4))
        if over.is_empty or over.area <= 0:
            return g
        if design is not None and not design.is_empty:
            own = design if below_design is None or below_design.is_empty else \
                shapely.difference(design, below_design.buffer(step_mm, quad_segs=4))
            if not own.is_empty:
                over = shapely.difference(over, own)
        if over.is_empty or over.area <= 1e-18:
            return g
        return as_section(shapely.difference(g, over))
    except Exception:                                  # GEOS on a degenerate pair: as it was (the check decides)
        return g


def _cuts_off(g, design) -> bool:
    """True when `g` (a simplified, step-safe section) has a part the design does not have (v1.1 G, check 4): two
    of its parts on one part of the design.  The simplification can thin a sliver's neck below what the hairline closing
    keeps (`regularize_section` opens by 25 nm) and the tip comes off as an island: the FlyinProp Jointed at 300-LFP
    had a 1 µm² one beside its first body on layers 74–83 at 1 µm, which the reopen's slicer printed (FAIL on layers
    83 and 86); Export then refined those layers one by one and refused the STL after 23 minutes.  When such a mesh
    fails its check, `verified_mesh` takes the whole mesh one step finer (a mesh that passes is written as before)."""
    gp, dp = _polygons_of(g), _polygons_of(design)
    if len(gp) <= len(dp) or not dp:
        return False
    tree = shapely.STRtree(dp)
    seen: set = set()
    for p in gp:
        hit = [int(i) for i in tree.query(p, predicate="intersects")]
        if not hit:
            continue
        j = max(hit, key=lambda i: float(p.intersection(dp[i]).area))
        if j in seen:
            return True
        seen.add(j)
    return False


def _weld_f32(V: np.ndarray, F: np.ndarray, rounds: int = 4) -> tuple[np.ndarray, np.ndarray, int]:
    """(vertices, faces, faces dropped) on the grid a binary STL stores — float32, then merged exactly as a reader
    merges them (trimesh's `merge_vertices`, the app's own `load_mesh`): a face whose corners land on one point is gone
    (an edge shorter than the float32 step collapses), repeated until nothing changes.  Writing and reading it back is
    then the identity (in a blind test the link pair's STL reopened "not watertight (471 broken faces)" and the loader's repair
    turned a hole of layer 147 inside out)."""
    import trimesh
    dropped = 0
    for _ in range(max(1, rounds)):
        m = trimesh.Trimesh(np.asarray(V, dtype=np.float32).astype(np.float64), np.asarray(F, dtype=np.int64),
                            process=True)
        V, F = np.asarray(m.vertices), np.asarray(m.faces, dtype=np.int64)
        bad = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2])
        if not bad.any():
            break
        dropped += int(bad.sum())
        F = F[~bad]
    return V, F, dropped


def _merge_tol(stats: dict) -> float:
    """The face-merge tolerance: the section tolerance in use, never below MESH_MERGE_TOL_MM and never above
    MESH_TOL_MM (a coarse section tolerance must not flatten a 2 µm step: only coplanar / collinear faces merge)."""
    return max(MESH_MERGE_TOL_MM, min(float(stats.get("section_tol_mm", MESH_TOL_MM)), MESH_TOL_MM))


def _pinch_edges(F: np.ndarray) -> int:
    """The number of edges used by more than two faces (two sheets of the surface meeting in one edge: a pinch)."""
    F = np.asarray(F, dtype=np.int64)
    if not len(F):
        return 0
    a = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    c = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    nv = int(F.max()) + 1
    _u, cnt = np.unique(np.minimum(a, c) * nv + np.maximum(a, c), return_counts=True)
    return int((cnt > 2).sum())


def _manifold_mesh(m3, man, stack: SectionStack, lim: dict, stats: dict):
    """A unioned Manifold → (V, F): simplified (MESH_MERGE_TOL_MM), its noise shells dropped (a component smaller than
    one noise-area sliver one layer tall: never a print), welded on the STL grid.  Its pinch edges (`_pinch_edges`),
    when it has any, go to ``stats["_pinch_edges"]`` (for `_stack_mesh`; counted only when a shell is open — free on a
    closed mesh)."""
    try:
        man = man.simplify(_merge_tol(stats))
    except Exception:                                  # an older manifold3d: unsimplified is still closed
        pass
    vmin = float(lim["noise_area_mm2"]) * float(stack.layer_height_mm)
    mm_ = man.to_mesh()
    V = np.asarray(mm_.vert_properties, dtype=float)[:, :3]
    F = np.asarray(mm_.tri_verts, dtype=np.int64)
    V, F, nd = _weld_f32(V, F)
    stats["collapsed_faces"] = stats.get("collapsed_faces", 0) + nd
    # the noise shells are dropped here, face by face — v1.1 fix round 2 (F3): `Manifold.compose` of the decomposed
    # parts kept (F2) silently drops every inside-out part, so one noise shell beside a hollow support filled all its
    # closed voids in the STL (Benchy 300-LFP preserve: 5 voids gone, 2 holes on layer 44 filled)
    import trimesh
    sh = mesh_shells(trimesh.Trimesh(V, F, process=False)) if len(F) else None
    if sh is not None and len(sh["shells"]) > 1:
        drop = [i for i, x in enumerate(sh["shells"]) if abs(x["volume"]) < vmin]
        if drop and len(drop) < len(sh["shells"]):
            keep = ~np.isin(sh["face_shell"], drop)
            F = F[keep]
            used = np.unique(F)
            remap = np.full(len(V), -1, dtype=np.int64)
            remap[used] = np.arange(len(used))
            V, F = V[used], remap[F]
            stats["noise_shells"] = stats.get("noise_shells", 0) + len(drop)
            if lim.get("min_trace_mm"):                # (1.7a row E reads the shells of what is left)
                sh = mesh_shells(trimesh.Trimesh(V, F, process=False))
    # Tartnik 1.7a row E (18 of 86 design STLs held more shells than bodies — closed cavities, the
    # worst 17 in one Jointed STL): a sealed cavity the print does not have is filled — its shell dropped, the mesh
    # stays closed.  The print does not have it when the slicer prints over it on every layer: each of its slices
    # narrower than the min trace (`slicer.slice.close_subtrace_holes`, the same test) or none at all (it lies between
    # two slice planes).  A cavity wider than the min trace on any layer prints hollow, and stays.
    if sh is not None and lim.get("min_trace_mm") and stack.n_layers:
        found = _subtrace_voids(V, F, sh, stack, lim)
        fill = [t[0] for t in found]
        if fill:
            keep = ~np.isin(sh["face_shell"], fill)
            vfill = -sum(float(x["volume"]) for i, x in enumerate(sh["shells"]) if i in set(fill))
            # where they were, for the reopen check (`recut_off_layers`: only these may come back filled)
            stats.setdefault("filled_voids", []).extend([[min(t[1]), max(t[1])] + t[2] for t in found if t[1]])
            F = F[keep]
            used = np.unique(F)
            remap = np.full(len(V), -1, dtype=np.int64)
            remap[used] = np.arange(len(used))
            V, F = V[used], remap[F]
            stats["subtrace_voids_filled"] = stats.get("subtrace_voids_filled", 0) + len(fill)
            stats["subtrace_voids_mm3"] = stats.get("subtrace_voids_mm3", 0.0) + vfill
            sh = mesh_shells(trimesh.Trimesh(V, F, process=False))
    # dropping whole shells never makes an edge bad: a mesh whose shells were all closed has no pinch left to count
    pinch = _pinch_edges(F) if sh is not None and not all(x["closed"] for x in sh["shells"]) else 0
    if pinch:
        stats["_pinch_edges"] = pinch
    return V, F


def _subtrace_voids(V: np.ndarray, F: np.ndarray, sh: dict, stack: SectionStack, lim: dict) -> list:
    """[(shell, the layers it spans, its xy bounds mm)]: the closed void shells of a mesh (`mesh_shells`, after its
    noise shells were dropped: ``sh`` describes V, F) that the slicer prints over on every layer (see `_manifold_mesh`, row E): on each of the stack's own slice planes
    (`z_mm`) the cavity cuts, each piece of its cut lies in a hole of the layer's design (`layer_geometry`, cleaned as
    the mesh holds it) that `slicer.slice.close_subtrace_holes` fills — narrower than the min trace by its own test.
    A cavity that is anywhere a gap between two parts, or a hole the slicer keeps open, stays."""
    import trimesh
    from ..slicer.slice import is_thinner_than, polygon_min_width
    mt = float(lim["min_trace_mm"])
    lab = sh["face_shell"]
    if len(lab) != len(F):                             # (not this mesh's shells: nothing is filled)
        return []
    zs = np.asarray(stack.z_mm, dtype=float)
    holes: dict = {}

    def subtrace_holes(k: int) -> list:
        if k not in holes:
            g = clean_section(layer_geometry(stack, k), lim)
            hs = [Polygon(r) for p in _polygons_of(g) for r in p.interiors]
            holes[k] = [x for x in hs if x.area <= 0 or polygon_min_width(x) < mt or is_thinner_than(x, mt)]
        return holes[k]

    out = []
    for i, x in enumerate(sh["shells"]):
        if x["kind"] != "void" or not x["closed"]:
            continue
        sub = trimesh.Trimesh(V, F[lab == i], process=False)
        sub.invert()                                   # a cavity's faces point inward: as a solid, the hole it leaves
        z0, z1 = float(sub.bounds[0][2]), float(sub.bounds[1][2])
        ok = True
        ks = [int(k) for k in np.nonzero((zs > z0) & (zs < z1))[0]]
        for k in ks:
            z = float(zs[k])
            path = sub.section(plane_origin=[0.0, 0.0, z], plane_normal=[0.0, 0.0, 1.0])
            if path is None:
                continue
            T = np.eye(4)
            T[2, 3] = -z
            p2, _ = path.to_2D(to_2D=T)
            hs = subtrace_holes(int(k))
            for poly in p2.polygons_full:
                if poly.area <= 0:
                    continue
                rp = poly.representative_point()
                if not any(h.contains(rp) for h in hs):
                    ok = False
                    break
            if not ok:
                break
        if ok:
            b = sub.bounds
            out.append((i, ks, [float(b[0][0]), float(b[0][1]), float(b[1][0]), float(b[1][1])]))
    return out


def stack_to_mesh(stack: SectionStack, *, circular_segments: int = PILLAR_SEGMENTS, per_body: bool = False,
                  profile=None, max_tol_mm: Optional[float] = None, layer_reg: Optional[dict] = None,
                  layer_tol: Optional[dict] = None, tol_mm: Optional[float] = None):
    """trimesh.Trimesh of the stack: each section extruded over its layer slab (runs of identical sections as one
    prism) and each pillar drop a cylinder of its radius over its layer, unioned with manifold3d.  An empty stack →
    an empty Trimesh.

    ``per_body=True`` (v1.1 A7: the chevron-optimized mantas printed as a solid manta instead of making
    the brackets): every body (`metrics.bodies` / `envelope.label_bodies`: parts joined through the layers, slivers
    with their nearest body) is meshed on its own and the closed shells are put side by side — never a union across
    bodies, so a joint's gap stays open in the STL even where two bodies' prisms would touch.  One body → the same
    mesh as ``per_body=False``.

    v1.1 fix round (F2): the real bodies only, each closed and facing outward — `clean_section` (noise the slicer never
    prints; limits from `profile`, else the stack's meta: `noise_limits`), coplanar faces merged, noise shells dropped,
    the vertices welded on the float32 grid of a binary STL.  ``max_tol_mm`` caps the coarse section tolerance
    (MESH_TOL_MM = exact; `verified_mesh` steps down with it).  v1.1 fix round 2 (F3): every section is
    `regularize_section`d first (no hairline the slicer's 10 nm merge would pinch); ``layer_tol`` {k: mm} meshes those
    layers at a finer section tolerance than the rest and ``tol_mm`` fixes the tolerance of the rest (no budget
    search) — `verified_mesh`'s refinement; ``layer_reg`` {k: radius mm} is its repair (a stronger radius on the layers
    whose re-cut came back wrong).  ``metadata``:
    "ajslice_mesh" (MESH_FORMAT), "bodies", "ajslice_header" (`design_header(stack.name)`) and "mesh_report" (what was
    left out, ours)."""
    from ..workmeter import count, count_geoms
    count("mesh_layers", int(stack.n_layers))          # the optimizer's work meter (a no-op outside a run)
    count_geoms("mesh_vertices", stack.sections)
    lim = noise_limits(stack, profile)
    if per_body:
        subs = body_stacks(stack)
        if len(subs) > 1:
            import trimesh
            # v1.1 fix round (F2): ONE coordinate budget for the whole design, as before the per-body meshing (A7) —
            # per body, each of the manta's 6 bodies got the full budget at 10 nm (1.34 M faces, 67 MB)
            cut = _design_sections(subs, max_tol_mm, layer_reg, layer_tol, tol_mm, _small_mm(lim))
            step = step_limit_mm(stack, profile) if profile is not None and cut[1] > MESH_TOL_MM * (1 + 1e-9) \
                else None                                # exact (10 nm): nothing a simplification could tip
            meshes = [_stack_mesh(b, circular_segments, lim, runs_secs=rs, tol=cut[1], step_mm=step)
                      for b, rs in zip(subs, cut[0])]
            meshes = [m for m in meshes if len(m.faces)]
            if not meshes:
                return stack_to_mesh(stack, circular_segments=circular_segments, profile=profile,
                                     max_tol_mm=max_tol_mm, layer_reg=layer_reg, layer_tol=layer_tol, tol_mm=tol_mm)
            rep: dict = {}
            for m in meshes:
                for k, v in (m.metadata.get("mesh_report") or {}).items():
                    if k in ("section_tol_mm", "pinch_grow_mm"):
                        rep[k] = max(float(rep.get(k, 0.0)), float(v))
                    elif k == "split_at":                       # v1.1 G: the layers, of every body
                        rep[k] = sorted(set(rep.get(k, [])) | set(v))
                    elif k == "filled_voids":                   # 1.7a row E: every body's
                        rep[k] = list(rep.get(k, [])) + list(v)
                    elif isinstance(v, (int, float)) and not isinstance(v, bool):
                        rep[k] = rep.get(k, 0) + v
            V = np.concatenate([np.asarray(m.vertices) for m in meshes])
            offs = np.cumsum([0] + [len(m.vertices) for m in meshes[:-1]])
            F = np.concatenate([np.asarray(m.faces, dtype=np.int64) + o for m, o in zip(meshes, offs)])
            V, F, nd = _weld_f32(V, F)                  # bodies never share a vertex unless they touch
            rep["collapsed_faces"] = rep.get("collapsed_faces", 0) + nd
            out = trimesh.Trimesh(vertices=V, faces=F, process=False)
            out.metadata.update(_mesh_meta(stack, lim, rep, bodies=len(meshes)))
            out.metadata["per_body"] = True
            out.metadata["mesh_report"]["section_tol_mm"] = float(cut[1])
            _layer_meta(out, layer_reg, layer_tol, cut[1])
            return out
    (rs,), tol = _design_sections([stack], max_tol_mm, layer_reg, layer_tol, tol_mm, _small_mm(lim))
    out = _stack_mesh(stack, circular_segments, lim, runs_secs=rs, tol=tol,
                      step_mm=step_limit_mm(stack, profile) if profile is not None and tol > MESH_TOL_MM * (1 + 1e-9)
                      else None)
    out.metadata["per_body"] = bool(per_body)             # one body: the same mesh either way
    _layer_meta(out, layer_reg, layer_tol, tol)
    return out


def _small_mm(lim: dict) -> float:
    return SMALL_PART_LINES * float(lim["line_width_um"]) / 1000.0


def _layer_meta(mesh, layer_reg: Optional[dict], layer_tol: Optional[dict], tol: float) -> None:
    """mesh_report["layer_tol_mm"] {k: tol} (the layers meshed finer than ``section_tol_mm``) and "repaired_layers"."""
    rep = mesh.metadata.setdefault("mesh_report", {})
    lt = {int(k): float(v) for k, v in (layer_tol or {}).items() if float(v) < float(tol) * (1 - 1e-9)}
    if lt:
        rep["layer_tol_mm"] = lt
    if layer_reg:
        rep["repaired_layers"] = sorted(int(k) for k in layer_reg)


def _simplify_parts(sec, tol: float, small_mm: Optional[float]):
    """`sec` simplified by `tol`, its parts no larger than `small_mm` across by MESH_TOL_MM (see SMALL_PART_LINES)."""
    if not small_mm or tol <= MESH_TOL_MM * (1 + 1e-9):
        return shapely.simplify(sec, tol, preserve_topology=True)
    parts = _polygons_of(sec)
    small = [max(p.bounds[2] - p.bounds[0], p.bounds[3] - p.bounds[1]) <= small_mm for p in parts]
    if not any(small):
        return shapely.simplify(sec, tol, preserve_topology=True)
    out = [shapely.simplify(p, MESH_TOL_MM if sm else tol, preserve_topology=True) for p, sm in zip(parts, small)]
    g = MultiPolygon([q for q in out if not q.is_empty]) if len(out) > 1 else out[0]
    return g if g.is_valid else as_section(shapely.union_all(out))


def _run_sections(stack: SectionStack, tol: float, layer_reg: Optional[dict] = None,
                  layer_tol: Optional[dict] = None, small_mm: Optional[float] = None) -> tuple[list, list, list]:
    """(runs, each run's first section simplified by `tol` — or the finest `layer_tol` {k: mm} gives a layer of the
    run — and normalised; the hairline radius of each run — MESH_HAIRLINE_MM, or the largest `layer_reg` {k: mm}
    gives a layer of the run; `_stack_mesh` applies it with `regularize_section` after `clean_section`)."""
    runs = layer_runs(stack)                     # runs of the same shape (0.1 µm): one prism each
    out, radii = [], []
    for k, j in runs:
        sec = stack.sections[k]
        if sec is not None and not sec.is_empty:
            t = tol
            if layer_tol:
                t = min([t] + [float(layer_tol[i]) for i in range(k, j) if i in layer_tol])
            sec = _simplify_parts(shapely.normalize(sec), t, small_mm)
            sec = sec if sec.is_valid else as_section(sec)
        r = MESH_HAIRLINE_MM
        if layer_reg:
            r = max([r] + [float(layer_reg[i]) for i in range(k, j) if i in layer_reg])
        out.append(sec)
        radii.append(r)
    return runs, out, radii


def _design_sections(stacks: Sequence[SectionStack], max_tol_mm: Optional[float] = None,
                     layer_reg: Optional[dict] = None, layer_tol: Optional[dict] = None,
                     tol_mm: Optional[float] = None, small_mm: Optional[float] = None) -> tuple[list, float]:
    """([(runs, sections, radii)] per stack, the tolerance): MESH_TOL_MM, else the first of MESH_TOL_COARSE_MM (up to
    `max_tol_mm`) at which ALL the stacks together hold at most MESH_MAX_COORDS section coordinates (
    budget, over the design); ``tol_mm`` given: that tolerance (`verified_mesh` keeps it while it refines layers)."""
    if tol_mm is not None:
        return [_run_sections(s, float(tol_mm), layer_reg, layer_tol, small_mm) for s in stacks], float(tol_mm)
    tol = MESH_TOL_MM
    cut = [_run_sections(s, tol, layer_reg) for s in stacks]
    for t in MESH_TOL_COARSE_MM:
        if max_tol_mm is not None and t > float(max_tol_mm) * (1 + 1e-9):
            break
        if sum(int(shapely.get_num_coordinates(x)) for _r, secs, _rad in cut for x in secs if x is not None) \
                <= MESH_MAX_COORDS:
            break
        tol = t
        cut = [_run_sections(s, tol, layer_reg) for s in stacks]
    if layer_tol or (small_mm and tol > MESH_TOL_MM * (1 + 1e-9)):
        cut = [_run_sections(s, tol, layer_reg, layer_tol, small_mm) for s in stacks]
    return cut, tol


def _stack_mesh(stack: SectionStack, circular_segments: int, lim: dict, *, runs_secs: tuple, tol: float,
                step_mm: Optional[float] = None):
    """One body's (or a whole stack's) closed mesh from its run sections (see `stack_to_mesh`)."""
    import manifold3d as m3
    import trimesh
    b = layer_bounds_mm(stack)
    parts = []
    n = stack.n_layers
    runs, secs = runs_secs[0], runs_secs[1]
    radii = runs_secs[2] if len(runs_secs) > 2 else [MESH_HAIRLINE_MM] * len(runs)
    stats: dict = {"section_tol_mm": float(tol)}
    prev = prev_d = None
    for (k, j), sec, r in zip(runs, secs, radii):
        # the noise the slicer never prints first (counted in the report), then the hairlines (v1.1 fix round 2, F3)
        g = mesh_section(sec, lim, r, stats)
        if step_mm and prev is not None:                 # v1.1 fix round 2 (F3): no step the design does not have
            # the design as the mesh is meant to hold it (its noise left out, narrow holes filled, hairlines closed):
            # only what the simplification moved is compared — never a filled hole, never a design step
            d = mesh_section(stack.sections[k], lim, r) if stack.sections[k] is not None \
                else EMPTY
            g2 = step_safe(g, d, prev, prev_d, step_mm)
            if g2 is not g:
                stats["step_clipped_layers"] = stats.get("step_clipped_layers", 0) + (j - k)
                stats["step_clipped_mm2"] = stats.get("step_clipped_mm2", 0.0) + float(g.area - g2.area)
                g = regularize_section(g2, r)
        elif step_mm:
            d = mesh_section(stack.sections[k], lim, r) if stack.sections[k] is not None \
                else EMPTY
        else:
            d = None
        if d is not None and _cuts_off(g, d):           # v1.1 G: a piece the simplification cut off the design
            stats["split_layers"] = stats.get("split_layers", 0) + (j - k)
            stats.setdefault("split_at", []).extend(range(k, j))
        prev, prev_d = g, d
        polys = section_parts(g)
        if polys:
            cs = _cross_section(polys)
            if cs is not None and not cs.is_empty():
                parts.append(m3.Manifold.extrude(cs, float(b[j] - b[k])).translate((0.0, 0.0, float(b[k]))))
    n_sec = len(parts)
    hulls: dict = {}
    for p in stack.pillars or []:
        parts += _pillar_solids(m3, p, b, n, int(circular_segments), info=hulls)
    if not parts:
        return trimesh.Trimesh(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), dtype=np.int64), process=False)
    man = m3.Manifold.batch_boolean(parts, m3.OpType.Add) if len(parts) > 1 else parts[0]
    # the section prisms are kept only while a leaning prism could need the pinch repair (PINCH_GROW_MM)
    secs_kept = parts[:n_sec] if hulls.get("hulls") else None
    parts = None
    stats0 = dict(stats)
    V, F = _manifold_mesh(m3, man, stack, lim, stats)
    pinch = stats.pop("_pinch_edges", 0)
    man = None
    if pinch and secs_kept is not None:
        V, F, stats = _repair_pinches(m3, stack, b, n, int(circular_segments), lim, secs_kept, stats0,
                                      (V, F, pinch, stats))
    elif pinch:
        stats["pinch_edges"] = pinch
    secs_kept = None
    out = trimesh.Trimesh(vertices=V, faces=F, process=False)
    out.metadata.update(_mesh_meta(stack, lim, stats, bodies=1))
    return out


def _repair_pinches(m3, stack: SectionStack, b, n: int, segs: int, lim: dict, sec_parts: list, stats0: dict,
                    first: tuple) -> tuple:
    """(V, F, stats) of a body whose mesh has pinch edges (`first` = (V, F, pinch edges, stats) as built): the union
    rebuilt from the same section prisms with every leaning pillar prism wider by PINCH_GROW_MM, in turn, until no
    pinch edge is left (see PINCH_GROW_MM).  None helps: `first`, its pinch edges in the report — `verified_mesh`
    then goes on as before (its stronger hairlines; else no STL)."""
    import time
    V0, F0, pinch0, stats_first = first
    t0 = time.perf_counter()
    for g in PINCH_GROW_MM:
        grown = []
        for p in stack.pillars or []:
            grown += _pillar_solids(m3, p, b, n, segs, grow_mm=g)
        parts = list(sec_parts) + grown
        man = m3.Manifold.batch_boolean(parts, m3.OpType.Add) if len(parts) > 1 else parts[0]
        parts = grown = None
        st = dict(stats0)
        V, F = _manifold_mesh(m3, man, stack, lim, st)
        man = None
        if not st.pop("_pinch_edges", 0):
            st["pinch_edges_repaired"] = int(pinch0)
            st["pinch_grow_mm"] = float(g)
            st["pinch_repair_s"] = round(time.perf_counter() - t0, 3)
            return V, F, st
    stats_first["pinch_edges"] = int(pinch0)
    return V0, F0, stats_first


#: the last `reopen_stack` (one mesh): `verified_mesh` cuts each mesh once for its fidelity and FAIL checks
_REOPEN_CACHE: dict = {}


def _mesh_key(mesh, profile) -> tuple:
    V = np.asarray(mesh.vertices)
    F = np.asarray(mesh.faces)
    return (id(mesh), len(V), len(F), float(V.sum()) if len(V) else 0.0, int(F.sum()) if len(F) else 0,
            float(getattr(profile, "layer_height_mm", 0.0)))


def reopen_stack(mesh, profile) -> SectionStack:
    """`mesh` read back as a binary STL reader gets it (the welded float32 vertices are already that) and cut at its
    own height with the profile (`stack_from_mesh`, its design header kept: no re-centring) — what the reopen
    slices.  The last one is cached (`clear_reopen_cache`)."""
    import trimesh
    key = _mesh_key(mesh, profile)
    hit = _REOPEN_CACHE.get("last")
    if hit is not None and hit[0] == key:
        return hit[1]
    back = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.faces), process=False)
    back.metadata["ajslice_header"] = (getattr(mesh, "metadata", None) or {}).get("ajslice_header") or design_header()
    st2 = stack_from_mesh(back, profile, target_height_mm=float(back.extents[2]))
    back = None
    _REOPEN_CACHE["last"] = (key, st2)
    return st2


def clear_reopen_cache() -> None:
    _REOPEN_CACHE.clear()


def slice_input_key(stack: SectionStack, profile) -> str:
    """sha256 of everything `pipeline.slice_sections` of `stack` with `profile` reads (1.9, W22): each section's WKB,
    the drop columns, the z grid and the layer height, the stack's name and its whole meta (arrays and geometries hashed
    in full; anything else by its repr), every field of the profile, every registered assumption's value and the
    program's version.  Two equal keys are the same input to the same computation — nothing in ajslice reads a clock —
    so one slice's FAIL layers stand for the other's.  Over-inclusion only costs a re-check, never a wrong reuse."""
    import dataclasses
    import hashlib
    import json

    from .. import __version__
    from ..assumptions import all_assumptions
    from ..model import profile_asdict
    h = hashlib.sha256()

    def part(tag: str, b: bytes) -> None:
        h.update(tag.encode("utf-8") + b"\x00" + hashlib.sha256(b).digest())

    def whole(x):                                      # arrays and geometries in full (their repr elides)
        if isinstance(x, np.ndarray):
            x = np.ascontiguousarray(x)
            return f"ndarray {x.dtype.str}{x.shape} " + hashlib.sha256(x.tobytes()).hexdigest()
        if hasattr(x, "geom_type") and hasattr(x, "wkb"):
            return "wkb " + hashlib.sha256(bytes(x.wkb)).hexdigest()
        if dataclasses.is_dataclass(x) and not isinstance(x, type):
            return dataclasses.asdict(x)
        if isinstance(x, (set, frozenset, tuple)):
            return sorted(map(repr, x)) if isinstance(x, (set, frozenset)) else list(x)
        return repr(x)
    part("version", str(__version__).encode("utf-8"))
    for g in stack.sections:
        part("section", b"none" if g is None else bytes(shapely.to_wkb(g)))
    part("pillars", json.dumps([[str(q.id), int(q.k0), float(q.radius_mm),
                                 [None if c is None else [float(c[0]), float(c[1])] for c in q.centers]]
                                for q in stack.pillars or []], default=whole).encode("utf-8"))
    part("grid", json.dumps([[float(z) for z in stack.z_mm], float(stack.layer_height_mm), str(stack.name)])
         .encode("utf-8"))
    part("meta", json.dumps(dict(stack.meta or {}), default=whole, sort_keys=True).encode("utf-8"))
    part("profile", json.dumps(profile_asdict(profile), default=whole, sort_keys=True).encode("utf-8"))
    vals = []
    for a in all_assumptions():
        try:
            v = repr(a.value())
        except Exception as exc:                       # (a constant renamed: its absence is part of the key)
            v = f"<{exc.__class__.__name__}>"
        vals.append((a.module, a.name, v))
    part("assumptions", json.dumps(vals).encode("utf-8"))
    return h.hexdigest()


def known_fail_layers(stack: SectionStack, profile, known) -> Optional[set]:
    """The FAIL layers of `stack`'s slice when ``known`` = (`slice_input_key`, FAIL layers) of a slice of exactly this
    input (the offer gate's, `candidates.stl_gate`), else None (it must be sliced)."""
    if not known:
        return None
    try:
        key, fails = known
        if slice_input_key(stack, profile) == key:
            return set(int(k) for k in fails)
    except Exception:                                  # no key: sliced as always
        import logging
        logging.getLogger(__name__).warning("known_fail_layers: no key", exc_info=True)
    return None


def reopen_fail_layers(mesh, profile, known=None) -> set:
    """The FAIL layers of `mesh` reopened (`reopen_stack`) and sliced with the profile — `stack_from_mesh` →
    `pipeline.slice_sections`, the route of *Slice the optimized shape as is* and of the blind tests' reopen test.
    1.9 (W22): ``known`` = (`slice_input_key`, FAIL layers) of a slice already made (the offer gate's) — used instead
    of a new slice only when the re-cut is exactly that input (`known_fail_layers`)."""
    from ..pipeline import slice_sections
    from ..services import helpers as H
    st2 = reopen_stack(mesh, profile)
    got = known_fail_layers(st2, profile, known)
    if got is not None:
        md = getattr(mesh, "metadata", None)
        if isinstance(md, dict):
            md.setdefault("mesh_report", {})["reopen_reused"] = ("the offer gate's slice of the very same layers "
                                                                 "(their content key is equal)")
        return got
    res = slice_sections(st2, profile)
    return fail_layers_of_statuses(H.layer_status_for(res)["statuses"])


#: v1.6 (F3: the SYNTH bracket, table and mug were offered, then every mesh of them was refused).  A hole on the
#: edge of the noise rule (`clean_section`: narrower than HOLE_FILL_TRACE_SHARE of a line) can come out open in the
#: design and filled in its mesh, or the other way round: the rule's erosion test (`_narrower_than`, 2 segments a quarter
#: circle) judges two copies of one hole a few nm apart differently.  The bracket at 300 µm, preset 300, on 1.5.0 (ours):
#: layer 19's hole of 144.5 µm², 5.45 µm across (inscribed circle), was kept in the design and filled in the mesh
#: simplified by 10 nm (5.46 µm across) — "re-cut off on 1 layer [19]" at every tolerance, so no STL; the mug at 400 µm
#: on 1.6: layer 53's 42 µm² sliver, 3.3 µm across, kept in the design (the erosion left a 0.003 µm² residue).  A piece
#: of the difference that is such a hole of either side — narrower than the rule's width + this band, measured
#: (`_width_mm`) — is not a difference (the slicer prints over every hole narrower than the min trace anyway)
#: [ASSUMED band, ours]
NOISE_HOLE_BAND_MM = 1e-3
try:                                                   # v1.6 the registry (one entry per assumed value)
    from ..assumptions import Assumption, register
    register(Assumption(
        name="NOISE_HOLE_BAND_MM", module=__name__, value=lambda: NOISE_HOLE_BAND_MM * 1000.0, unit="µm",
        decides="how much wider than a tenth of a line a hole may be and still count as noise when the design shows it "
                "open and its STL filled (or the other way round) — the STL is then still written",
        source="[ASSUMED] ours, v1.6: the SYNTH bracket's 5.45 µm hole, judged 0.1 µm apart, flipped",
        measured_by=""))
except ImportError:                                    # pragma: no cover - a build without the registry
    pass


def _width_mm(poly) -> float:
    """The width of `poly` (mm): the diameter of its largest inscribed circle, to 1 nm — not `_narrower_than`'s coarse
    erosion, which leaves a residue of a few nm² in a sliver and so calls the SYNTH mug's 3.3 µm hole (layer 53) wider
    than 6.5 µm (ours).  Without `shapely.maximum_inscribed_circle`: an erosion with 8 segments a quarter circle."""
    try:
        return 2.0 * float(shapely.maximum_inscribed_circle(poly, 1e-6).length)
    except Exception:                                  # (an older shapely)
        lo, hi = 0.0, float(max(poly.bounds[2] - poly.bounds[0], poly.bounds[3] - poly.bounds[1]))
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if not poly.buffer(-mid / 2.0, quad_segs=8).is_empty else (lo, mid)
        return lo


def _noise_hole(piece, sides, width_mm: float) -> bool:
    """True when `piece` lies in a hole of one of `sides` (the design, the re-cut) that the noise rule may fill: a hole
    narrower than `width_mm` + NOISE_HOLE_BAND_MM (see there), its width measured as such (`_width_mm`)."""
    wb = float(width_mm) + NOISE_HOLE_BAND_MM
    for g in sides:
        for p in _polygons_of(g):
            for r in p.interiors:
                h = Polygon(r)
                if h.buffer(NOISE_HOLE_BAND_MM / 2.0, quad_segs=2).contains(piece) and _width_mm(h) < wb:
                    return True
    return False


def _printed_over(piece, design, min_trace_mm: Optional[float], k: int = -1, filled: Optional[list] = None) -> bool:
    """True when `piece` is part of a closed cavity the mesh writer filled (1.7a row E: ``filled`` = the mesh report's
    "filled_voids", [k_lo, k_hi, x0, y0, x1, y1] each) on layer `k`, and lies in a hole of the design's section that
    the slicer prints over — narrower than the min trace by `slicer.slice.close_subtrace_holes`'s own test.  False
    without a min trace (no profile) or a filled cavity there: any other missing hole is still a difference."""
    if not min_trace_mm or not filled:
        return False
    bx = piece.bounds
    tol = NOISE_HOLE_BAND_MM
    if not any(int(f[0]) <= k <= int(f[1]) and bx[0] >= f[2] - tol and bx[1] >= f[3] - tol and bx[2] <= f[4] + tol
               and bx[3] <= f[5] + tol for f in filled):
        return False
    from ..slicer.slice import is_thinner_than, polygon_min_width
    mt = float(min_trace_mm)
    for p in _polygons_of(design):
        for r in p.interiors:
            h = Polygon(r)
            if h.buffer(NOISE_HOLE_BAND_MM / 2.0, quad_segs=2).contains(piece) and \
                    (polygon_min_width(h) < mt or is_thinner_than(h, mt)):
                return True
    return False


def recut_off_layers(stack: SectionStack, recut: SectionStack, profile=None, *, share: float = 0.1,
                     filled: Optional[list] = None) -> list:
    """The layers whose re-cut (`reopen_stack`) differs from the design by more than ``share`` of a trace (v1.1 fix
    round 2, F3): some piece of the difference holds a disc that wide (an erosion by half of it leaves something), or
    the layer is missing / extra.  The design side is what the mesh holds by rule (`clean_section`: noise the slicer
    never prints left out).  v1.6: a piece that is a hole on the edge of that rule, open on one side and filled on
    the other, is not a difference (NOISE_HOLE_BAND_MM)."""
    lim = noise_limits(stack, profile)
    L = float(getattr(profile, "line_width_mm", 0.0) or lim["line_width_um"] / 1000.0)
    w = float(share) * L
    n0, n1 = stack.n_layers, recut.n_layers
    off = [k for k in range(min(n0, n1), max(n0, n1))
           if not (layer_geometry(stack, k) if k < n0 else recut.sections[k]).is_empty]
    for k in range(min(n0, n1)):
        a = clean_section(layer_geometry(stack, k), lim)
        b = recut.sections[k] if recut.sections[k] is not None else EMPTY
        if a.is_empty and b.is_empty:
            continue
        try:
            d = shapely.symmetric_difference(a, b)
        except Exception:                              # GEOS on a noded mess: certainly not the design
            off.append(k)
            continue
        if d.is_empty or d.area <= 0:
            continue
        if not d.buffer(-w / 2.0, quad_segs=2).is_empty:
            big = [p for p in _polygons_of(d) if not p.buffer(-w / 2.0, quad_segs=2).is_empty]
            if not big or not all(_noise_hole(p, (a, b), lim["hole_width_mm"])
                                  or _printed_over(p, a, lim.get("min_trace_mm"), k, filled) for p in big):
                off.append(k)
    return sorted(set(off))


def _solid_angles(tri: np.ndarray, p: np.ndarray) -> float:
    """Σ signed solid angles of triangles `tri` (n, 3, 3) seen from `p` / 4π: the winding number (≈ 1 inside a closed
    outward shell, 0 outside; Van Oosterom & Strackee)."""
    a, b, c = tri[:, 0] - p, tri[:, 1] - p, tri[:, 2] - p
    la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
    num = np.einsum("ij,ij->i", a, np.cross(b, c))
    den = la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", a, c) * lb \
        + np.einsum("ij,ij->i", b, c) * la
    return float(np.sum(2.0 * np.arctan2(num, den)) / (4.0 * math.pi))


#: a shell whose |volume| is below this is noise, never a body or a void (mm³; "zero-volume shells") (ours)
SHELL_NOISE_MM3 = 1e-9


def mesh_shells(mesh) -> dict:
    """The shells of a mesh and the bodies they make (v1.1 fix round 2, F3 — one function for the Export note, the
    legend, `mesh_report` and Export's own gate).  Shells are the face components through shared edges; a shell with
    volume > 0 is a body, one < 0 a void — a closed cavity, given to the body around it (winding number of one of its
    points), never a body of its own; |volume| < SHELL_NOISE_MM3 is noise.  A body is a body however few faces it
    has.  Returns {"face_shell": per-face shell, "shells": [{faces, volume, closed, kind, body}], "face_body":
    per-face body (−1: noise), "bodies": [{volume, shells, voids}] largest first, "inside_out": voids in no body}."""
    import trimesh
    F = np.asarray(mesh.faces, dtype=np.int64)
    V = np.asarray(mesh.vertices, dtype=float)
    out = {"face_shell": np.zeros(0, dtype=np.int64), "shells": [], "face_body": np.zeros(0, dtype=np.int64),
           "bodies": [], "inside_out": []}
    if not len(F):
        return out
    adj = trimesh.graph.face_adjacency(faces=F)
    lab = np.asarray(trimesh.graph.connected_component_labels(adj, node_count=len(F)), dtype=np.int64)
    adj = None
    ns = int(lab.max()) + 1
    vol = np.zeros(ns)
    lo_b = np.full((ns, 3), np.inf)
    hi_b = np.full((ns, 3), -np.inf)
    CH = 400_000                                       # faces per chunk (a 3 M-face mesh never copies V[F] whole)
    for i0 in range(0, len(F), CH):
        tri = V[F[i0:i0 + CH]]
        li = lab[i0:i0 + CH]
        vol += np.bincount(li, weights=np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0,
                           minlength=ns)
        if ns > 1:
            np.minimum.at(lo_b, li, tri.min(axis=1))
            np.maximum.at(hi_b, li, tri.max(axis=1))
        tri = None
    nf = np.bincount(lab, minlength=ns)
    # closed: in each shell every undirected edge is used exactly twice, once in each direction (an edge belongs to
    # one shell: two faces on it are adjacent)
    nv = max(1, len(V))
    open_shell = np.zeros(ns, dtype=bool)
    d0 = F[:, [0, 1, 2]].ravel()
    d1 = F[:, [1, 2, 0]].ravel()
    key = np.minimum(d0, d1) * nv + np.maximum(d0, d1)
    sign = np.where(d0 < d1, 1.0, -1.0)
    d0 = d1 = None
    _u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    ssum = np.bincount(inv.ravel(), weights=sign, minlength=len(cnt))
    bad_e = (cnt != 2) | (np.abs(ssum) > 0.5)
    if bad_e.any():
        open_shell[np.unique(np.repeat(lab, 3)[np.isin(inv.ravel(), np.nonzero(bad_e)[0])])] = True
    key = sign = inv = _u = None
    kinds = ["noise" if abs(v) < SHELL_NOISE_MM3 else ("body" if v > 0 else "void") for v in vol]
    shells = [{"faces": int(nf[i]), "volume": float(vol[i]), "closed": not bool(open_shell[i]), "kind": kinds[i],
               "body": -1} for i in range(ns)]
    order = sorted([i for i in range(ns) if kinds[i] == "body"], key=lambda i: -vol[i])
    bid = {s: b for b, s in enumerate(order)}
    bodies = [{"volume": float(vol[s]), "shells": [s], "voids": 0} for s in order]
    inside_out = []
    for i in range(ns):
        if kinds[i] == "body":
            shells[i]["body"] = bid[i]
        elif kinds[i] == "void":
            cand = [s for s in order if np.all(lo_b[s] <= lo_b[i] + 1e-9) and np.all(hi_b[s] >= hi_b[i] - 1e-9)]
            host = None
            if len(cand) == 1:
                host = cand[0]
            elif cand:
                p = V[F[np.nonzero(lab == i)[0][0], 0]]
                for s in sorted(cand, key=lambda s: vol[s]):          # the smallest body around it
                    if abs(_solid_angles(V[F[lab == s]], p)) > 0.5:
                        host = s
                        break
            if host is None:
                inside_out.append(i)
            else:
                shells[i]["body"] = bid[host]
                bodies[bid[host]]["shells"].append(i)
                bodies[bid[host]]["voids"] += 1
    face_body = np.array([shells[i]["body"] for i in range(ns)], dtype=np.int64)[lab]
    out.update(face_shell=lab, shells=shells, face_body=face_body, bodies=bodies, inside_out=inside_out)
    return out


def bodies_note(mesh, design_bodies: Optional[int] = None) -> str:
    """What a design STL holds, in one line (`mesh_shells`: by volume and containment) — "2 bodies, each its own
    shell", "1 body, with 16 closed voids inside" — the Export note and the legend's count.

    v1.1 G (FlyinProp's Jointed at 300 said "7 bodies" where the design counts 6): ``design_bodies`` = the
    design's own count (`metrics.bodies`: a separate piece under BODY_MIN_SHARE of the largest body's volume is a
    sliver there, not a body).  When the mesh has more bodies than that, the smallest of them are named as what they
    are — "6 bodies and 1 small piece apart from them (0.94 % of the largest body's volume), each its own shell" — so
    the count agrees with the design's and no shell of the file goes unsaid."""
    sh = mesh_shells(mesh)
    vols = [float(b["volume"]) for b in sh["bodies"]]            # largest first
    n, nv = len(vols), sum(int(b["voids"]) for b in sh["bodies"])
    small = 0
    if design_bodies is not None and 0 < int(design_bodies) < n:
        small = n - int(design_bodies)
    big = n - small
    txt = f"{big} bod{'ies' if big != 1 else 'y'}"
    if small:
        share = 100.0 * max(vols[big:]) / vols[0] if vols and vols[0] > 0 else 0.0
        txt += (f" and {small} small piece{'s' if small != 1 else ''} apart from them ("
                + ("" if small == 1 else "each ≤ ") + f"{share:.2g} % of the largest body's volume), each its own "
                "shell")
    elif n > 1:
        txt += ", each its own shell"
    if nv:
        txt += f", with {nv} closed void{'s' if nv != 1 else ''} inside"
    return txt


def fail_layers_of_statuses(statuses) -> set:
    """The indices of the FAIL layers in `SliceResult.layer_status()` (status objects with a ``severity``)."""
    from ..services import helpers as H
    return {k for k, s_ in enumerate(statuses or []) if H._sev_str(getattr(s_, "severity", s_)) == "fail"}


class ExportRefused(ValueError):
    """`verified_mesh` (v1.1 fix round 2, F3): no mesh of the design reopens like the design — so no STL is written.
    ``reason`` is one plain sentence for the Export sheet / the CLI; ``tried`` what was checked."""

    def __init__(self, reason: str, tried: Optional[list] = None):
        super().__init__(reason)
        self.reason = str(reason)
        self.tried = list(tried or [])


def _layers_of_faces(mesh, mask: np.ndarray, stack: SectionStack) -> list:
    """The layers (slabs of `stack`) the faces under `mask` lie in."""
    F = np.asarray(mesh.faces, dtype=np.int64)[np.asarray(mask, dtype=bool)]
    if not len(F):
        return []
    zc = np.asarray(mesh.vertices, dtype=float)[F][:, :, 2].mean(axis=1)
    b = layer_bounds_mm(stack)
    ks = np.clip(np.searchsorted(b, zc, side="right") - 1, 0, max(0, stack.n_layers - 1))
    return sorted({int(k) for k in ks})


def _bad_edge_points(mesh, mask: np.ndarray) -> np.ndarray:
    """(m, 3) the end points of the edges of the faces under `mask` used by other than two of them (an open border or
    a pinch), each point once."""
    F = np.asarray(mesh.faces, dtype=np.int64)[np.asarray(mask, dtype=bool)]
    if not len(F):
        return np.zeros((0, 3))
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    return np.asarray(mesh.vertices, dtype=float)[np.unique(u[cnt != 2].reshape(-1))]


def _layers_of_bad_edges(mesh, mask: np.ndarray, stack: SectionStack) -> list:
    """The layers (slabs of `stack`) that hold an edge of the faces under `mask` used by other than two of them (an
    open border or a pinch) — both layers when the edge lies on the face between two slabs."""
    z = _bad_edge_points(mesh, mask)[:, 2]
    if not len(z):
        return []
    b = layer_bounds_mm(stack)
    n = stack.n_layers
    tol = 1e-3 * float(stack.layer_height_mm)
    ks: set = set()
    for zz in z:
        k = int(np.clip(np.searchsorted(b, zz, side="right") - 1, 0, max(0, n - 1)))
        ks.add(k)
        if k > 0 and abs(zz - b[k]) <= tol:
            ks.add(k - 1)
        if k + 1 < n and abs(zz - b[k + 1]) <= tol:
            ks.add(k + 1)
    return sorted(ks)


def _drop_shells(mesh, shells: dict, which: Sequence[int]):
    """`mesh` without the faces of the shells `which` (noise shells), its metadata kept."""
    import trimesh
    keep = ~np.isin(shells["face_shell"], np.asarray(list(which), dtype=np.int64))
    out = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.faces)[keep], process=False)
    out.remove_unreferenced_vertices()
    out.metadata.update(copy.deepcopy(dict(getattr(mesh, "metadata", None) or {})))
    rep = out.metadata.setdefault("mesh_report", {})
    rep["noise_shells"] = int(rep.get("noise_shells", 0)) + len(which)
    return out


def check_written_mesh(mesh, stack: SectionStack, profile, *, design_fails: Optional[set] = None,
                       known=None) -> dict:
    """Export's gate on the mesh it is about to write (v1.1 fix round 2, F3 — every mesh, the 10 nm one included):
    {"mesh": the mesh (its noise shells dropped), "shells": what is not clean (open / inside-out shells), "off": layers
    whose re-cut differs from the design by more than a tenth of a trace (`recut_off_layers`), "fails": FAIL layers
    the design does not have on reopen (`reopen_fail_layers`, only when the shells and the re-cut are right),
    "bad_layers": where to repair, "ok"}."""
    allowed = set(design_fails or ())
    out = {"shells": {}, "off": [], "fails": [], "bad_layers": [], "ok": False}
    sh = mesh_shells(mesh)
    noise = [i for i, s in enumerate(sh["shells"]) if s["kind"] == "noise"]
    if noise:
        mesh = _drop_shells(mesh, sh, noise)
        sh = mesh_shells(mesh)
    out["mesh"] = mesh
    bad_sh = [i for i, s in enumerate(sh["shells"]) if not s["closed"]] + list(sh["inside_out"])
    if not sh["bodies"]:
        out["shells"] = {"bodies": 0}
        return out
    if bad_sh:
        out["shells"] = {"open": sum(1 for s in sh["shells"] if not s["closed"]), "inside_out": len(sh["inside_out"])}
        # v1.6: an open shell is repaired where it is open (its edges not used by exactly two faces), not on every
        # layer it spans (the SYNTH table: one pinch edge where three layers' outlines meet in a point made all 104
        # layers of its body "bad", and the stronger hairline radius on all of them reopened with 9 FAIL layers; ours)
        open_ = [i for i, s in enumerate(sh["shells"]) if not s["closed"]]
        ks = set(_layers_of_bad_edges(mesh, np.isin(sh["face_shell"], open_), stack)) if open_ else set()
        if open_:                                      # where `verified_mesh` patches a pinch (PINCH_PATCH_MM)
            out["open_points"] = [tuple(float(v) for v in p) for p in
                                  _bad_edge_points(mesh, np.isin(sh["face_shell"], open_))]
        if sh["inside_out"]:
            ks |= set(_layers_of_faces(mesh, np.isin(sh["face_shell"], list(sh["inside_out"])), stack))
        out["bad_layers"] = sorted(ks) or _layers_of_faces(mesh, np.isin(sh["face_shell"], bad_sh), stack)
        return out
    recut = reopen_stack(mesh, profile)
    out["off"] = recut_off_layers(stack, recut, profile,
                                  filled=((getattr(mesh, "metadata", None) or {}).get("mesh_report") or {})
                                  .get("filled_voids"))
    if out["off"]:
        out["bad_layers"] = list(out["off"])
        return out
    out["fails"] = sorted(reopen_fail_layers(mesh, profile, known) - allowed)
    out["bad_layers"] = list(out["fails"])
    out["ok"] = not out["fails"]
    return out


#: v1.1 G: a bad layer this close to a layer whose simplification cut a piece off the design (`_cuts_off`) is rebuilt
#: exact with that layer's whole run of cut layers (FlyinProp 300-LFP: FAIL 83 and 86 beside the island on 74–83 — made
#: exact one by one, the island stayed on the others and Export refused the STL after 1,397 s) (ours)
SPLIT_NEAR_LAYERS = 3


def _split_runs_near(split: Sequence[int], bad: Sequence[int]) -> list:
    """The layers of every run of consecutive cut layers (`split`) that comes within SPLIT_NEAR_LAYERS of a bad
    layer."""
    if not split or not bad:
        return []
    runs, cur = [], [split[0]]
    for k in split[1:]:
        if k == cur[-1] + 1:
            cur.append(k)
        else:
            runs.append(cur)
            cur = [k]
    runs.append(cur)
    return sorted({k for r in runs if any(r[0] - SPLIT_NEAR_LAYERS <= b <= r[-1] + SPLIT_NEAR_LAYERS for b in bad)
                   for k in r})
#: `verified_mesh` gives up (ExportRefused) after this many checked meshes (each is a full reopen + slice) (ours)
VERIFY_MAX_ROUNDS = 8
#: the section tolerances `verified_mesh` steps through, whole mesh, while too many layers fail (coarse → fine; then
#: MESH_TOL_MM).  The LFP jointed manta (ours): 1 µm FAILs ≈ 70 layers on reopen, 0.5 µm 11 (43.8 MB),
#: 0.25 µm 2 (59.6 MB), 10 nm none (146 MB)
VERIFY_LADDER_MM = (1e-3, 5e-4, 2.5e-4, 1e-4)
#: … "too many": more than this many failing layers (or this share of them) — fewer are rebuilt exact one by one
#: instead: each exact layer of the manta costs ≈ 0.6 MB, and every boundary between an exact and a coarse layer is a
#: step that can tip over itself (1 µm, 70 layers made exact: 237 after 5 rounds, 137 MB) (ours)
REFINE_MAX_LAYERS = 12
REFINE_MAX_SHARE = 0.05


#: v1.6 (the SYNTH table at 300 µm, preset 300: its 10 nm mesh had one pinch where the outlines of layers 92 and
#: 93 meet in a point; the stronger hairline radius closed it by opening away a sub-µm sliver of layer 92 that the slicer
#: prints widened, and layer 93 then FAILed SUPPORT on reopen, a 22.6 µm jut — no STL; ours).  An exact mesh that is
#: not closed first gets a disc this wide added at each open or pinched point, on the layer below it: more material,
#: never less (≤ 0.008 µm² a point), in the mesh only — the design is never changed (ours)
PINCH_PATCH_MM = 5e-5


def _pinch_layer(stack: SectionStack, p) -> Optional[int]:
    """The layer a pinch patch at point ``p`` (x, y, z mm) goes on: the layer below when ``p`` lies on the face between
    two slabs, else its own; only a layer whose section the patch touches (it never adds an island)."""
    b = layer_bounds_mm(stack)
    n = stack.n_layers
    if not n:
        return None
    k = int(np.clip(np.searchsorted(b, float(p[2]), side="right") - 1, 0, n - 1))
    cand = [k - 1, k] if k > 0 and abs(float(p[2]) - b[k]) <= 1e-3 * float(stack.layer_height_mm) else [k]
    pt = Point(float(p[0]), float(p[1]))
    for j in cand:
        g = stack.sections[j]
        if g is not None and not g.is_empty and g.distance(pt) <= PINCH_PATCH_MM:
            return j
    return None


def _patched_stack(stack: SectionStack, patches: dict) -> SectionStack:
    """A copy of `stack` for the mesh only, a PINCH_PATCH_MM disc added at each point of ``patches`` {k: [(x, y), …]}
    to every layer of the run that holds layer k (`layer_runs`: the mesh extrudes a run's first section)."""
    runs = layer_runs(stack)
    secs = list(stack.sections)
    for k, pts in patches.items():
        blob = shapely.union_all([Point(x, y).buffer(PINCH_PATCH_MM, quad_segs=4) for x, y in pts])
        a, b_ = next(((a, b_) for a, b_ in runs if a <= k < b_), (k, k + 1))
        for j in range(a, b_):
            if secs[j] is not None and not secs[j].is_empty:
                secs[j] = as_section(shapely.union(secs[j], blob))
    return derive(stack, sections=secs)


def verified_mesh(stack: SectionStack, profile, mesh=None, *, design_fails: Optional[set] = None,
                  per_body: bool = True, log_cb=None, known=None):
    """The design's mesh for its STL, checked to reopen like the design (v1.1 fix round, F2: an optimized design
    never FAILs).  v1.1 fix round 2 (F3, defects 2 and 3): EVERY mesh is checked before it is returned — the
    10 nm one too (`check_written_mesh`: closed shells, outward, no noise shell; the re-cut within a tenth of a trace
    of the design on every layer; no FAIL layer on reopen the design does not have, `design_fails`).

    The first mesh is cut at the memory budget (MESH_TOL_COARSE_MM), step-safe (`step_safe`: no step the
    design does not have) and with its small parts exact (SMALL_PART_LINES) — the LFP jointed manta then reopens
    with 0 FAIL at 1 µm (41 MB; 155 FAIL layers without both, ours).  A step within the optimizer's 2 % slack of the
    limit can still tip over when an outline moves by a fraction of a µm: while more than REFINE_MAX_LAYERS (or
    REFINE_MAX_SHARE) layers FAIL, the whole mesh goes one step finer (VERIFY_LADDER_MM); once few do, only those
    layers and their neighbours (a step is two layers) are rebuilt exact (MESH_TOL_MM, 10 nm) — the rest stays
    coarse — and the whole file is checked again, so the file stays small (the whole ladder down to 10 nm made the
    LFP jointed manta 146 MB).  Layers already exact that still fail are rebuilt
    with a stronger hairline radius (MESH_REPAIR_HAIRLINE_MM: the section's sub-µm necks and gaps closed) and checked
    again.  When nothing passes within VERIFY_MAX_ROUNDS, `ExportRefused` (one plain sentence): no failing STL is
    ever written.  `mesh` = the candidate's own mesh (reused when it passes).  ``mesh_report["verified"]`` says what
    was checked.  v1.6: an exact mesh that is not closed is first patched at its open or pinched points
    (PINCH_PATCH_MM), before any stronger hairline radius; an open shell is repaired on the layers where it is open.
    1.9 (W22): ``known`` = the offer gate's slice (`slice_input_key`, FAIL layers) — a re-cut that is exactly that input
    is not sliced again (`reopen_fail_layers`); any other re-cut is."""
    if profile is None:
        raise ExportRefused("the design STL is not written: there is no process profile to check its reopen with")
    tried: list = []
    m = mesh
    tol0: Optional[float] = None
    layer_tol: dict = {}
    layer_reg: dict = {}
    patches: dict = {}                                   # v1.6: {k: [(x, y), …]} pinch patches (PINCH_PATCH_MM)
    n = stack.n_layers
    try:
        for _ in range(VERIFY_MAX_ROUNDS):
            if m is None:
                m = stack_to_mesh(_patched_stack(stack, patches) if patches else stack, per_body=per_body,
                                  profile=profile, tol_mm=tol0, layer_tol=dict(layer_tol) or None,
                                  layer_reg=dict(layer_reg) or None)
                if patches:
                    m.metadata.setdefault("mesh_report", {})["patched_points"] = sum(len(v) for v in patches.values())
            rep = m.metadata.setdefault("mesh_report", {})
            tol = float(rep.get("section_tol_mm", MESH_TOL_MM))
            tol0 = tol if tol0 is None else tol0
            split = sorted(int(x) for x in (rep.get("split_at") or ()))
            chk = check_written_mesh(m, stack, profile, design_fails=design_fails, known=known)
            m = chk["mesh"]
            rep = m.metadata.setdefault("mesh_report", {})
            # v1.6: plain words, the layers as numbers (the Export row and the CLI's note show this)
            what = ("its surface is not closed" if chk["shells"] else
                    f"cut again, {_layers_words(chk['off'])} would differ from the design by more than a tenth of a "
                    "line" if chk["off"] else
                    f"opened again, {_layers_words(chk['fails'])} would FAIL where the design does not"
                    if chk["fails"] else "ok")
            near = _split_runs_near(split, chk["bad_layers"])
            if near:
                what += f"; its simplification cut a piece off the design on {len(near)} layer(s) near them"
            fine = sum(1 for v in layer_tol.values() if v < tol * (1 - 1e-9))
            tried.append({"tol_um": tol * 1000.0, "exact_layers": fine, "repaired": len(layer_reg), "result": what})
            how = (f"{tol * 1000:g} µm" + (f", {fine} layer(s) at {MESH_TOL_MM * 1000:g} µm" if fine else "")
                   + (f", {sum(len(v) for v in patches.values())} pinch point(s) patched" if patches else "")
                   + (f", {len(layer_reg)} layer(s) rebuilt" if layer_reg else ""))
            if log_cb is not None:
                log_cb(f"mesh at {how}: {what}")
            if chk["ok"]:
                rep["verified"] = (f"reopened (slice_sections, the design's profile and size) at {how}: closed, "
                                   "outward, every layer within a tenth of a trace of the design, no FAIL layer the "
                                   "design does not have (ours)")
                rep["verified_tries"] = tried
                return m
            m = None
            window = sorted({j for k in chk["bad_layers"] for j in (k - 1, k, k + 1) if 0 <= j < n} | set(near))
            if not window:
                break
            coarse = [k for k in window if float(layer_tol.get(k, tol)) > MESH_TOL_MM * (1 + 1e-9)]
            many = len(chk["bad_layers"]) > max(REFINE_MAX_LAYERS, REFINE_MAX_SHARE * n)
            finer = next((t for t in VERIFY_LADDER_MM if t < tol0 * (1 - 1e-9)), MESH_TOL_MM)
            if coarse and many and not layer_tol and tol0 > MESH_TOL_MM * (1 + 1e-9):
                tol0 = finer                                 # too many: the whole mesh one step finer
                continue
            if coarse:                                       # those layers exact, the rest as it was
                layer_tol.update({k: MESH_TOL_MM for k in coarse})
                continue
            new_pts = []                                     # v1.6: exact and not closed — patch its pinch points
            for p in (chk.get("open_points") or ()) if chk["shells"] else ():
                k = _pinch_layer(stack, p)
                if k is not None and (p[0], p[1]) not in patches.get(k, []):
                    new_pts.append((k, (p[0], p[1])))
            if new_pts:
                for k, xy in new_pts:
                    patches.setdefault(k, []).append(xy)
                continue
            step = False                                     # exact and still wrong: a stronger hairline radius
            for k in window:
                cur = float(layer_reg.get(k, MESH_HAIRLINE_MM))
                nxt = next((r for r in MESH_REPAIR_HAIRLINE_MM if r > cur * (1 + 1e-9)), None)
                if nxt is not None:
                    layer_reg[k] = nxt
                    step = True
            if not step:
                break
    finally:
        clear_reopen_cache()
    last = tried[-1]["result"] if tried else "not checked"
    raise ExportRefused("the design STL is not written: no mesh of it reopens like the design (down to 0.01 µm, those "
                        f"layers rebuilt): {last} — the .lsp and the plan are the design", tried)


def _layers_words(ks: Sequence[int], most: int = 8) -> str:
    """"layer 19" / "layers 4, 7 and 9" / "12 layers (4, 7, 9, …)" — plain words for a refusal."""
    ks = sorted(int(k) for k in ks)
    if len(ks) == 1:
        return f"layer {ks[0]}"
    if len(ks) <= most:
        return "layers " + ", ".join(map(str, ks[:-1])) + f" and {ks[-1]}"
    return f"{len(ks)} layers ({', '.join(map(str, ks[:most]))}, …)"


def _mesh_meta(stack: SectionStack, lim: dict, stats: dict, *, bodies: int) -> dict:
    rep = {k: (round(float(v), 12) if isinstance(v, float) else v) for k, v in stats.items()}
    rep["basis"] = (f"left out: islands < {lim['noise_area_mm2'] * 1e6:.3g} µm² and holes a "
                    f"{lim['hole_width_mm'] * 1000:.3g} µm disc does not fit in (droplet {lim['arc_diameter_um']:g} µm, "
                    f"line {lim['line_width_um']:g} µm: {lim['basis']}), necks and gaps under "
                    f"{2 * MESH_HAIRLINE_MM * 1e6:g} nm (hairlines the slicer's 10 nm merge would pinch); faces "
                    f"merged within {_merge_tol(stats) * 1e6:g} nm, sections simplified within "
                    f"{float(stats.get('section_tol_mm', MESH_TOL_MM)) * 1e6:g} nm; vertices on the "
                    "float32 STL grid (ours)")
    if stats.get("subtrace_voids_filled"):              # 1.7a row E
        rep["basis"] = rep["basis"][:-len(" (ours)")] + (
            f"; {int(stats['subtrace_voids_filled'])} closed cavit{'ies' if int(stats['subtrace_voids_filled']) != 1 else 'y'}"
            f" the slicer prints over filled ({float(stats.get('subtrace_voids_mm3', 0.0)) * 1e9:,.0f} µm³: narrower "
            f"than the {float(lim.get('min_trace_mm', 0.0)) * 1000:g} µm min trace on every layer) (ours)")
    if stats.get("pinch_grow_mm"):
        rep["basis"] = rep["basis"][:-len(" (ours)")] + (
            f"; leaning struts {float(stats['pinch_grow_mm']) * 1e6:g} nm wider, where their straight side met the "
            f"layer's own drop outline in one line ({int(stats.get('pinch_edges_repaired', 0))} pinch edges) (ours)")
    return {"ajslice_mesh": MESH_FORMAT, "bodies": int(bodies), "ajslice_header": design_header(stack.name),
            "mesh_report": rep}


def design_header(name: str = "", version: Optional[str] = None) -> str:
    """"ajslice <version> optimized design <name>" — what a design's STL carries in its 80-byte header (ASCII, never
    starting with "solid", so no reader takes it for an ASCII STL)."""
    if version is None:
        try:
            from .. import __version__ as version
        except Exception:                              # pragma: no cover
            version = "?"
    nm = re.sub(r"[^\x20-\x7e]", "_", str(name or "")).strip()
    return f"{DESIGN_HEADER_PREFIX}{version} optimized design {nm}".strip()[:80]


def read_design_header(obj) -> Optional[dict]:
    """{"version", "name", "text"} when `obj` (STL bytes, a header string, or a trimesh whose metadata holds the
    loader's "header" / our "ajslice_header") is an ajslice design, else None."""
    text = None
    if isinstance(obj, (bytes, bytearray, memoryview)):
        text = bytes(obj[:80]).split(b"\0", 1)[0].decode("ascii", "replace")
    elif isinstance(obj, str):
        text = obj
    else:
        md = getattr(obj, "metadata", None) or {}
        for key in ("ajslice_header", "header"):
            v = md.get(key)
            if isinstance(v, (bytes, bytearray)):
                v = bytes(v).split(b"\0", 1)[0].decode("ascii", "replace")
            if isinstance(v, str) and v.startswith(DESIGN_HEADER_PREFIX):
                text = v
                break
    if not text:
        return None
    m = _DESIGN_HEADER_RE.match(text.strip("\0 \t\r\n"))
    if not m:
        return None
    return {"version": m.group(1), "name": m.group(2).strip(), "text": m.group(0).strip()}


def stl_bytes(mesh, header: Optional[str] = None) -> bytes:
    """Binary STL of a trimesh, in memory, with `header` (default: the mesh's "ajslice_header" metadata, else empty) in
    its 80 bytes.  A mesh from `stack_to_mesh` is already on the float32 grid: reading it back gives it unchanged."""
    from trimesh.exchange.stl import export_stl
    data = bytearray(export_stl(mesh))
    text = header if header is not None else (getattr(mesh, "metadata", None) or {}).get("ajslice_header")
    if text:
        raw = str(text).encode("ascii", "replace")[:80]
        data[:80] = raw + b"\0" * (80 - len(raw))
    return bytes(data)


def mesh_report(mesh) -> dict:
    """What an STL / mesh holds (ours): faces, shells, closed, winding, the bodies with volume and the shells that are
    noise (|volume| < 1e-9 mm³ — "zero-volume shells") or open.  v1.1 fix round 2 (F3): also "bodies" and
    "voids" by volume and containment (`mesh_shells`: a void inside a body is part of it) and "inside_out" (an inward
    shell inside no body)."""
    import trimesh
    parts = mesh.split(only_watertight=False) if len(getattr(mesh, "faces", ())) else []
    vols = [float(p.volume) for p in parts]
    sh = mesh_shells(mesh) if len(getattr(mesh, "faces", ())) else {"bodies": [], "inside_out": []}
    return {"faces": int(len(mesh.faces)), "shells": len(parts),
            "zero_volume_shells": sum(1 for v in vols if abs(v) < SHELL_NOISE_MM3),
            "open_shells": sum(1 for p in parts if not p.is_watertight),
            "inward_shells": sum(1 for v in vols if v < -SHELL_NOISE_MM3),
            "bodies": len(sh["bodies"]), "voids": sum(b["voids"] for b in sh["bodies"]),
            "inside_out": len(sh["inside_out"]),
            "watertight": bool(mesh.is_watertight) if len(parts) else True,
            "winding_consistent": bool(mesh.is_winding_consistent) if len(parts) else True,
            "volumes_mm3": sorted((round(v, 6) for v in vols), reverse=True)[:12],
            "bytes": 84 + 50 * int(len(mesh.faces)), "trimesh": trimesh.__version__}


def body_stacks(stack: SectionStack) -> list[SectionStack]:
    """One stack per body (`envelope.label_bodies`: 3D-connected parts, slivers with their nearest body), on the same
    layer grid; a pillar goes with the body its drops overlap most (else the nearest).  One body → [stack]."""
    from .envelope import label_bodies
    parts, ids, nb = label_bodies(stack)
    if nb < 2:
        return [stack]
    n = stack.n_layers
    secs = [[EMPTY] * n for _ in range(nb)]
    for k in range(n):
        per: dict = {}
        for q, b in zip(parts[k], ids[k]):
            per.setdefault(b, []).append(q)
        sec = stack.sections[k] if stack.sections[k] is not None else EMPTY
        for b, qs in per.items():
            g = qs[0] if len(qs) == 1 else shapely.union_all(qs)
            # the layer's parts are its geometry with the pillar drops; the body keeps its own SECTION material
            secs[b][k] = as_section(g.intersection(sec)) if not sec.is_empty else EMPTY
    pill: list = [[] for _ in range(nb)]
    for p in stack.pillars or []:
        score = np.zeros(nb)
        for i, c in enumerate(p.centers):
            k = int(p.k0) + i
            if c is None or not 0 <= k < n:
                continue
            pt = Point(float(c[0]), float(c[1]))
            for q, b in zip(parts[k], ids[k]):
                if q.distance(pt) <= float(p.radius_mm):
                    score[b] += 1.0
        if not score.any():                              # nowhere near: the nearest body on its first layer
            k = int(p.k0)
            c = next((c for c in p.centers if c is not None), None)
            if c is not None and 0 <= k < n and parts[k]:
                pt = Point(float(c[0]), float(c[1]))
                j = int(np.argmin([q.distance(pt) for q in parts[k]]))
                score[ids[k][j]] = 1.0
        pill[int(np.argmax(score))].append(p)
    out = []
    for b in range(nb):
        st = derive(stack, sections=secs[b], pillars=pill[b], name=f"{stack.name}_body{b + 1}")
        if any(not g.is_empty for g in st.sections) or st.pillars:
            out.append(st)
    return out


# --------------------------------------------------------------------------- #
# voxels (metrics)
# --------------------------------------------------------------------------- #
@dataclass
class VoxelGrid:
    """occ[j, iy, ix]: row j = z0 + (j + 0.5)·dz, pixel (ix, iy) centred at (x0 + (ix + 0.5)·pitch, y0 + …)."""
    occ: np.ndarray
    x0: float
    y0: float
    pitch: float
    z0: float
    dz: float

    @property
    def voxel_mm3(self) -> float:
        return self.pitch * self.pitch * self.dz

    def centres(self, idx: np.ndarray) -> np.ndarray:
        """(N, 3) voxel indices (j, iy, ix) → (x, y, z) mm."""
        idx = np.asarray(idx, dtype=float)
        return np.column_stack([self.x0 + (idx[:, 2] + 0.5) * self.pitch, self.y0 + (idx[:, 1] + 0.5) * self.pitch,
                                self.z0 + (idx[:, 0] + 0.5) * self.dz])


def default_pitch_mm(profile=None, extent_mm: Optional[float] = None) -> float:
    """One bead / 2 (the profile's printed line width / 2; 28 µm without one), finer for small parts so the larger
    XY extent spans at least VOXEL_MIN_ACROSS voxels."""
    bead = float(profile.line_width_mm) if profile is not None else 0.0563
    p = bead / 2.0
    if extent_mm and extent_mm > 0:
        p = min(p, float(extent_mm) / VOXEL_MIN_ACROSS)
    return max(p, 1e-6)


def raster_section(g, x0: float, y0: float, pitch: float, shape: tuple[int, int]) -> np.ndarray:
    """Boolean (ny, nx) mask of the pixels whose centres are inside `g` — a scanline fill (PIL ImageDraw: each
    polygon's exterior filled, its holes cleared, larger polygons first so an island inside a hole comes after it),
    the outline simplified to a quarter pixel first.  O(vertices + pixels): skimage's point-in-polygon fill was
    O(vertices × pixels) and took 83–200 s for B4's low-poly hull (every layer distinct, many vertices)."""
    from PIL import Image, ImageDraw
    ny, nx = int(shape[0]), int(shape[1])
    if ny <= 0 or nx <= 0:
        return np.zeros((max(ny, 0), max(nx, 0)), dtype=bool)
    polys = sorted(_polygons_of(g), key=lambda q: -q.area)
    if not polys:
        return np.zeros((ny, nx), dtype=bool)
    img = Image.new("1", (nx, ny), 0)
    dr = ImageDraw.Draw(img)

    def pts(ring) -> list:
        c = np.asarray(ring.coords, dtype=float)
        u = (c[:, 0] - x0) / pitch - 0.5
        v = (c[:, 1] - y0) / pitch - 0.5
        return list(zip(u.tolist(), v.tolist()))

    tol = 0.25 * pitch
    for p in polys:
        if len(p.exterior.coords) > 64:
            q = p.simplify(tol, preserve_topology=False)       # a raster needs no topology guarantee
            p = q if (q.geom_type == "Polygon" and not q.is_empty) else p
        if len(p.exterior.coords) < 4:
            continue
        dr.polygon(pts(p.exterior), fill=1, outline=None)
        for r in p.interiors:
            if len(r.coords) >= 4:
                dr.polygon(pts(r), fill=0, outline=None)
    return np.array(img, dtype=bool)


def voxel_frame(stacks: Sequence[SectionStack], pitch_mm: Optional[float] = None, profile=None,
                margin_px: int = 2) -> Optional[dict]:
    """A common grid for several stacks: XY over all their geometry (+ a margin), Z at the finest layer height over
    their slab range.  None when every stack is empty."""
    bb = [bounds_xy(s) for s in stacks]
    bb = [b for b in bb if b is not None]
    if not bb:
        return None
    xmin, ymin = min(b[0] for b in bb), min(b[1] for b in bb)
    xmax, ymax = max(b[2] for b in bb), max(b[3] for b in bb)
    p = float(pitch_mm) if pitch_mm else default_pitch_mm(profile, max(xmax - xmin, ymax - ymin))
    dz = min(float(s.layer_height_mm) for s in stacks)
    zlo = min(float(layer_bounds_mm(s)[0]) for s in stacks if s.n_layers)
    zhi = max(float(layer_bounds_mm(s)[-1]) for s in stacks if s.n_layers)
    nz = max(1, int(round((zhi - zlo) / dz)))
    while True:
        nx = int(math.ceil((xmax - xmin) / p)) + 2 * margin_px
        ny = int(math.ceil((ymax - ymin) / p)) + 2 * margin_px
        if nx * ny * nz <= VOXEL_MAX:
            break
        p *= math.sqrt(nx * ny * nz / VOXEL_MAX) * 1.01
    return {"x0": xmin - margin_px * p, "y0": ymin - margin_px * p, "pitch": p, "nx": nx, "ny": ny,
            "z0": zlo, "dz": dz, "nz": nz}


def voxelize(stack: SectionStack, frame: Optional[dict] = None, *, pitch_mm: Optional[float] = None,
             profile=None) -> Optional[VoxelGrid]:
    """The stack on a voxel grid (`voxel_frame`; default: its own).  A voxel row is filled from the layer whose slab
    holds the row's centre; identical consecutive sections are rasterised once."""
    if frame is None:
        frame = voxel_frame([stack], pitch_mm=pitch_mm, profile=profile)
        if frame is None:
            return None
    nx, ny, nz = frame["nx"], frame["ny"], frame["nz"]
    occ = np.zeros((nz, ny, nx), dtype=bool)
    b = layer_bounds_mm(stack)
    zc = frame["z0"] + (np.arange(nz) + 0.5) * frame["dz"]
    rows = np.searchsorted(b, zc, side="right") - 1           # layer index per row (−1 / n = outside)
    run_of = np.zeros(max(1, stack.n_layers), dtype=np.int64)
    for i, (k0, k1) in enumerate(layer_runs(stack)):
        run_of[k0:k1] = i
    last_run, mask = None, None
    for j in range(nz):
        k = int(rows[j])
        if not 0 <= k < stack.n_layers:
            continue
        if run_of[k] != last_run:
            mask = raster_section(layer_geometry(stack, k), frame["x0"], frame["y0"], frame["pitch"], (ny, nx))
            last_run = run_of[k]
        occ[j] = mask
    return VoxelGrid(occ=occ, x0=frame["x0"], y0=frame["y0"], pitch=frame["pitch"], z0=frame["z0"], dz=frame["dz"])


__all__ = ["EMPTY", "PreparedSource", "VoxelGrid", "as_section", "body_stacks", "bounds_xy", "default_pitch_mm", "derive",
           "clean_section", "design_header", "mesh_report", "noise_limits", "read_design_header", "stl_bytes",
           "verified_mesh", "reopen_fail_layers", "fail_layers_of_statuses", "slice_input_key", "known_fail_layers",
           "MESH_FORMAT", "ExportRefused", "check_written_mesh", "clear_reopen_cache", "mesh_shells",
           "recut_off_layers", "regularize_section", "reopen_stack", "step_limit_mm", "step_safe",
           "envelope_factor", "layer_area_mm2", "layer_bounds_mm", "layer_geometry", "pillar_centers_at",
           "pillar_disc", "prepare_source", "raster_section", "section_parts", "stack_from_mesh", "stack_from_plan",
           "stack_from_prepared", "stack_to_mesh", "volume_mm3", "voxel_frame", "voxelize", "PillarSpec"]
