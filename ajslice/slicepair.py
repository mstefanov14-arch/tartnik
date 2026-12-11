"""One pass for the two slices of a pose, and notes made without the print-time estimate.  Both are OFF unless a
caller asks for them; with them off `pipeline` computes exactly what it computed before.

**One pass, two results (`slice_paired`, `pipeline.slice_sections(..., pair={})`).**  The slice of an unmodified stack
with its prepared source mesh (``mesh=pm``) and the slice of the same stack without it are the same computation up to
and including SUPPORT (`pipeline._classify_stage`: the layers from the sections, widening, classify, thin walls, the
rule checks, SUPPORT) except for the one step that reads the mesh: the 3D edge fillets squared off
(`slicer.fillets.square_off`), which changes the layers it touches.  After SUPPORT (`pipeline._finish_result`) only the
mesh call runs the mesh overhang check and the mesh report; the plain call's notes start with
`pipeline.SECTIONS_NOTE`, its stats carry no open-contour counts of the cut (``stack.meta["slice_stats"]``) and it
lists no repairs (``stack.meta["repairs"]``).  So the with-mesh call is run exactly as `slice_sections` runs it, up to
SUPPORT; when no fillet changed a layer the staged work is copied once and finished a second time without the mesh,
which gives the plain result.  When a fillet changed a layer (or the fillet check failed), the call has more than one
worker, asks for ``with_mesh``, has no mesh or no layers, or is an inner call, nothing is shared: the plain result is a
second, separate slice, and ``box["why"]`` says why.  The caller gets both results: the return value (the call as
made) and ``box["plain"]``.

This is the 1.7 home of the AJentic track's routine (branch ``ajentic``, ``ajslice/ajentic/fastslice.py``, AJ-P3): the
same staged computation, without AJentic's slice cache (the plain result is handed back in ``box``, not stored) and
without anything else of AJentic (`docs/v1.7/notes/speed_port.md`).

**No print-time estimate in the notes (`without_print_time`).**  `pipeline._notes` builds `SliceResult.summary()` and
so computes the print-time estimate (`print_time_block`, the travel tour) at every slice; no note reads it.  Inside
`without_print_time()` it is not computed (`pipeline.NOTES_SKIP_PRINT_TIME`).  The notes, statuses, flags and plan are
the same; the result's lazy travel cache (and the plan's tour cache) stay empty until something asks for the travel.
"""
from __future__ import annotations

import contextlib
import copy
import io
import pickle
import time

#: the keys of the stats that a with-mesh slice of a stack takes from the cut (`pipeline.slice_sections`)
_OPEN_KEYS = ("open_contours", "layers_with_open_contours", "first_open_plane")
#: counts of the calls with a ``pair`` box since the last `clear_stats` (shared, not shared, why)
STATS: dict = {"shared": 0, "not_shared": 0, "why": {}}


def clear_stats() -> None:
    STATS.update(shared=0, not_shared=0, why={})


@contextlib.contextmanager
def without_print_time():
    """The notes of every slice inside the block are made without the print-time estimate (module doc)."""
    from . import pipeline as PL
    tok = PL.NOTES_SKIP_PRINT_TIME.set(True)
    try:
        yield
    finally:
        PL.NOTES_SKIP_PRINT_TIME.reset(tok)


def _no(box: dict, why: str) -> None:
    box["shared"], box["why"] = False, why
    STATS["not_shared"] += 1
    STATS["why"][why] = STATS["why"].get(why, 0) + 1


def _genuine(stack, profile, _reporter=None, **kw):
    """`pipeline.slice_sections` as it is (an outer call unless a reporter is given)."""
    from . import pipeline as PL
    return PL.slice_sections(stack, profile, _reporter=_reporter, **kw)


class _Pickler(pickle.Pickler):
    """Copies the staged work, keeping the profile the very same object (as a separate slice would)."""

    def __init__(self, f, keep: dict):
        super().__init__(f, protocol=pickle.HIGHEST_PROTOCOL)
        self._keep = keep

    def persistent_id(self, obj):
        return id(obj) if id(obj) in self._keep else None


class _Unpickler(pickle.Unpickler):
    def __init__(self, f, keep: dict):
        super().__init__(f)
        self._keep = keep

    def persistent_load(self, pid):
        return self._keep[pid]


def _copy_staged(st, keep: list):
    objs = {id(o): o for o in keep}
    buf = io.BytesIO()
    _Pickler(buf, objs).dump(st)
    buf.seek(0)
    return _Unpickler(buf, objs).load()


def slice_paired(stack, profile, box: dict, *, _reporter=None, **kw):
    """`pipeline.slice_sections(stack, profile, **kw)` (its result, returned), and in ``box["plain"]`` the result of
    the same call without the mesh (``mesh=None``, every other keyword as given) — from the same pass when it can be
    shared, else from a second slice (module doc).  ``box`` gets ``shared`` (bool), ``why`` (when not shared) and
    ``plain``."""
    mesh = kw.get("mesh")
    kw_plain = dict(kw, mesh=None)
    if _reporter is not None:                          # an inner call: nothing to pair
        _no(box, "an inner call")
        res = _genuine(stack, profile, _reporter=_reporter, **kw)
        box["plain"] = res if mesh is None else _genuine(stack, profile, **kw_plain)
        return res
    from . import pipeline as PL
    from .slicer.parallel import resolve_workers
    why = ("no mesh" if mesh is None else
           "more than one worker" if resolve_workers(kw.get("workers", 1)) != 1 else
           "with_mesh" if kw.get("with_mesh") else
           "no layers" if int(getattr(stack, "n_layers", 0) or 0) == 0 else
           "sections and z values differ" if len(stack.z_mm) != len(stack.sections) else "")
    if why:
        _no(box, why)
        res = _genuine(stack, profile, **kw)
        box["plain"] = res if mesh is None else _genuine(stack, profile, **kw_plain)
        return res
    rp = PL._Reporter(kw.get("progress"), kw.get("cancel"))
    rp.start_heartbeat()
    try:
        res, plain, why = _pair(stack, profile, mesh, rp, kw)
    finally:
        rp.stop_heartbeat()
    if plain is None:
        _no(box, why)
        box["plain"] = _genuine(stack, profile, **kw_plain)
        return res
    box["shared"] = True
    box["plain"] = plain
    STATS["shared"] += 1
    return res


def _pair(stack, profile, mesh, rp, kw: dict):
    """(with-mesh result, plain result or None, why not): `pipeline.slice_sections`' own body for a call with a mesh
    and one worker, line for line, with the staged work finished a second time without the mesh."""
    from . import pipeline as PL
    from .lisp.order import ORDERS
    from .optimize.stack import layer_geometry
    from .slicer.classify import EDGE_MODES
    from .slicer.growth import GROWTH_MODES
    name, fill, passes = kw.get("name"), kw.get("fill", "auto"), kw.get("passes", 1)
    cal_box_mm, source_stl = kw.get("cal_box_mm"), kw.get("source_stl")
    square_fillets = kw.get("square_fillets", True)
    thin, growth = kw.get("thin", "widen"), kw.get("growth", "auto")
    order, edge = kw.get("order", "nearest"), kw.get("edge", "auto")
    if thin not in PL.THIN_MODES:
        raise ValueError(f"thin must be one of {PL.THIN_MODES} (got {thin!r})")
    if growth not in GROWTH_MODES:
        raise ValueError(f"growth must be one of {GROWTH_MODES} (got {growth!r})")
    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS} (got {order!r})")
    if edge not in EDGE_MODES:
        raise ValueError(f"edge must be one of {EDGE_MODES} (got {edge!r})")
    meta = dict(stack.meta or {})
    name = name or stack.name or "Optimized_part"
    source_stl = source_stl if source_stl is not None else (meta.get("source") or None)
    scale_note = str(meta.get("scale_note", "") or "")
    repairs = list(meta.get("repairs", []) or [])
    ztol = float(meta.get("z_tol_layers", 1e-3) or 1e-3)
    T: dict = {}
    t_all = t0 = time.perf_counter()
    notes: list = []
    n = stack.n_layers
    stats: dict = {}
    rp.begin("slice", f"preparing {n:,} layers from the design sections at {profile.layer_height_um:g} µm "
                      "[ASSUMED layer height] (no mesh slicing)")
    layers = PL._sections_to_layers(stack, profile, stats, rp)
    rp.work.layers_from_sections = len(layers)
    stats_p = copy.deepcopy(stats)                     # the plain call's stats before classify (no cut counts)
    for key, v in (meta.get("slice_stats") or {}).items():
        if key in _OPEN_KEYS:
            stats[key] = v
    T["slice"] = time.perf_counter() - t0
    design = {}
    for k in range(n):
        g = layer_geometry(stack, k)
        if g is not None and not g.is_empty:
            design[k] = g
    st = PL._classify_stage(layers, stats, profile, rp, T, notes, mesh, None, name=name, passes=passes,
                            cal_box_mm=cal_box_mm, source_stl=source_stl, scale_note=scale_note,
                            square_fillets=square_fillets, thin=thin, growth=growth, edge=edge, fill=fill,
                            extra_columns=PL._pillar_columns(stack, profile), design=design,
                            keep_open=meta.get("keep_open"), traced=meta.get("traced"), no_strut=meta.get("no_strut"))
    fin = dict(scale_note=scale_note, thin=thin, growth=growth, order=order, w=1, pool=None, ztol=ztol, z_scale=None)
    failed = any(str(x).startswith("edge-fillet check failed") for x in notes)
    shared = not st.fillets and not failed
    plain, why = None, ""
    if shared:
        st_p = _copy_staged(st, [profile])
        for key, v in st_p.stats.items():              # the classify stage's own changes, in their order
            if key not in _OPEN_KEYS:
                stats_p[key] = v
        st_p.stats = stats_p
        rp_p = PL._Reporter(None, kw.get("cancel"), t0=t_all)
        rp_p.work = copy.deepcopy(rp.work)
        T_p = dict(T)
        notes_p = [PL.SECTIONS_NOTE] + list(notes)
    else:
        why = "an edge fillet changed a layer" if st.fillets else "the edge-fillet check failed"
    res = PL._finish_result(st, profile, rp, T, notes, repairs, mesh, mesh, t_all=t_all, **fin)
    if shared:
        plain = PL._finish_result(st_p, profile, rp_p, T_p, notes_p, [], None, None, t_all=t_all, **fin)
    return res, plain, why


# --------------------------------------------------------------------------- #
# equality of two results (the proofs: `kit/slicepair_equal.py`, `tests/test_v17_p.py`)
# --------------------------------------------------------------------------- #
def _strip(res):
    """A shallow copy of a result without what is no value of it: the clock (`timings`), the lazy caches (`_cache`,
    the plan's tour cache) and the mesh object (compared by identity, as its id)."""
    r = copy.copy(res)
    r._cache, r.timings = {}, {}
    r.mesh = None if res.mesh is None else ("mesh", id(res.mesh))
    r.plan = copy.copy(res.plan)
    r.plan.__dict__.pop("_tour_cache", None)
    return r


def _lazy(name) -> bool:
    return isinstance(name, str) and name.startswith("_") and name.endswith("cache")


def differences(a, b, limit: int = 20) -> list:
    """Where two `SliceResult`s differ: every field of the result and of its plan, recursively (layers, columns,
    paths, flags, statuses' inputs, notes, stats, work counts, the reports; geometry by its WKB bytes, arrays by
    value and dtype, dicts with their key order), but its clock, its lazy caches (any attribute ``_…cache``) and the mesh
    object (by identity).
    [] = equal.  At most ``limit`` entries (path, what)."""
    import numpy as np
    out: list = []
    seen: set = set()
    alive: list = []                                   # every pair seen stays alive: no id is reused during the walk

    def walk(x, y, path):
        if len(out) >= limit or (id(x), id(y)) in seen:
            return
        seen.add((id(x), id(y)))
        alive.append((x, y))
        if type(x) is not type(y):
            out.append((path, f"type {type(x).__name__} != {type(y).__name__}"))
        elif isinstance(x, (int, float, str, bool, bytes, complex, type(None))):
            if x != y and not (isinstance(x, float) and x != x and y != y):
                out.append((path, f"{x!r:.80} != {y!r:.80}"))
        elif isinstance(x, np.ndarray):
            if x.shape != y.shape or x.dtype != y.dtype or not np.array_equal(x, y, equal_nan=x.dtype.kind in "fc"):
                out.append((path, "array"))
        elif hasattr(x, "wkb") and hasattr(x, "geom_type"):
            if x.wkb != y.wkb:
                out.append((path, "geometry"))
        elif isinstance(x, dict):
            if list(x) != list(y):
                out.append((path, f"keys {list(x)!r:.120} != {list(y)!r:.120}"))
            for k in x:
                if k in y:
                    walk(x[k], y[k], f"{path}[{k!r}]")
        elif isinstance(x, (list, tuple)):
            if len(x) != len(y):
                out.append((path, f"length {len(x)} != {len(y)}"))
            for i, (u, v) in enumerate(zip(x, y)):
                walk(u, v, f"{path}[{i}]")
        elif isinstance(x, (set, frozenset)):
            if x != y:
                out.append((path, "set"))
        else:
            slots = [s for c in type(x).__mro__ for s in getattr(c, "__slots__", ())]
            d = getattr(x, "__dict__", None)
            if d is not None:                          # an object's lazy caches (``_…cache``, keyed by object ids)
                walk({k: v for k, v in d.items() if not _lazy(k)},
                     {k: v for k, v in y.__dict__.items() if not _lazy(k)}, path)
            for s in slots:
                if hasattr(x, s) or hasattr(y, s):
                    walk(getattr(x, s, None), getattr(y, s, None), f"{path}.{s}")
            if d is None and not slots and x != y:
                out.append((path, f"{type(x).__name__} differs"))

    walk(_strip(a), _strip(b), "result")
    return out
