"""
ajslice.optimize.find_size — *Find a size* (v1.3; docs/PLAN_v1.3.md §3, §2).

Before v1.3 the Eiffel in *Optimize for AJ* got only a yellow box of warning text suggesting a new height, so there
was nothing to show, and the suggested height failed again; the sizes are now swept for a viable one.  When none
prints: the closest attempt, and a large warning — the likely cause, and a redesign of the base model to consider when
the feature struggles at all scales.

Why the loop happened: the "Try N µm tall" height was computed from ONE failing feature (the thinnest feature's trace
count) and never tested; the other failures still failed there.  So *Find a size* offers only a height a real
optimizer run made a 0-FAIL design at.

Qt-free pieces (the sheet drives them with one worker run at a time; the tests with a fake optimizer):

* `SizeSearch` — the heights (v1.5: `size_heights`, below; 1.3–1.4: `LADDER_N` log-spaced from one layer to 4 × the
  asked height), each a real `optimize(..., probe=True)` run with a `candidates.PROBE_CHAIN_BUDGET_S` (120 s
  [ASSUMED]) chain budget; then up to `BISECT_MAX` halving steps.  `pick()` = the printable height closest to the
  asked one — only a tested height is ever offered.
* `fail_features(result, profile)` — what a failing slice fails on, feature by feature (code, kind, layers, the share
  of the height, how wide);
* `probe_row(height_um, result)` — one row of the table from a probe's `Candidates`;
* `SizeSearch.cause()` / `warning_lines()` — when nothing passes: the feature that fails at the most heights, named
  ("platforms 2–3 have nothing under them (1.4 mm wide)"), and the warning ("Cause of failure: likely platforms
  2–3, with nothing under them (1.4 mm wide)."), "at all scales" only when it failed at
  every height tried, else "at the sizes tried".

Heights in µm (what the user reads); the optimizer's keywords in mm.  Numbers are ours.

v1.5 (S1 — the Benchy asked at 470 µm "passed" at 2 and 12 µm as a single solid circle):

* **A pass keeps the shape.**  `probe_row` passes a height only when the design's outline matches the model's by at
  least `SHAPE_KEPT_MIN` (70 %, est.): the mean of the top / front / side silhouette IoU of the design's layers against
  the model scaled to that height and cut at `SHAPE_REF_ROWS` (200) fine heights (`outline_match`; the study's measure:
  Benchy 1 / 8 / 40 % at 2 / 12 / 62 µm, 89 % at 470 µm; the coasters 84 % at every height).  The table says it in
  one plain line, "Shape kept: N %".
* **"Already prints" is a pass** under the same check: a height where the model prints as it is (the optimizer
  returns no redesign — the trash bin at 2–62 µm) is measured on the model's own layers there.
* **The heights** (`size_heights`): the asked height × 0.1 / 0.5 / 1 / 1.5 / 2 (the 50 / 250 / 500 / 750 /
  1000 for 500 µm), or in a box evenly from 10 % of its Z up to Z — tried nearest the asked one first; the search
  stops once no untried height can beat the best pass; then at most `BISECT_MAX` (2) halving steps toward the asked
  height.
* **A wall-time cap per try** (`TRY_CAP_S`, 300 s [ASSUMED]): repairs and checks run outside the chain budget (the
  coasters' 150 µm try took 846 s), so the sheet ends a try at the cap; it is "not settled" (`unsettled_row`), never a
  pass.
* The probe runs `optimize` below (this module, in the worker): `candidates.optimize` + the outline match; the
  model's fine cut (`shape_reference`, scale-free) is made once per search and travels with the source
  (`ProbeSource`).

v1.6 (the deviation: the original STL's skin, scaled, and what printed outside that ghost mapped; a filled cavity does not lower a silhouette):

* **What prints, measured.**  `shape_deviation`: the model's fine rows (every n-th, `DEVIATION_ROWS`) scaled to the
  size, each against what the design's slice PRINTS at that height (`review.deposit`, the one deposit model, M1) —
  the share of the model's area printed outside it, the share left unprinted, the largest and 95th-percentile jut
  (ours).  "Prints as it is" is measured on the model's own slice there (`_as_is_plan`).  A design whose parts print
  laid apart, or a design without its slice, has none.
* **It never refuses a height 1.5 passes** (nothing in 1.6 may lose a
  1.5 capability).  `shape_passes` is 1.5's rule (outline match ≥ `SHAPE_KEPT_MIN`, or "prints as it is" there).
  A pass whose print has more than `OUTSIDE_MAX` (100 %) of the model's area outside it, or leaves more than
  `UNPRINTED_MAX` (30 %) unprinted [ASSUMED warning limits], says so on its row (`deviation_warning`): "▲ prints
  N % outside your model (est.)", the reason in its tip.  `SizeSearch.pick` (*Use this size*) prefers, of the
  passes, the one that prints least outside the model, then 1.5's order; the heights tried are 1.5's.
* The table says both: "Printable · Solid support · 12 % outside · 3 % unprinted · Shape kept: 98 %".
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

log = logging.getLogger(__name__)

#: heights tried before the halving steps (PLAN_v1.3 §3; v1.5: the five around the asked one)
LADDER_N = 5
#: v1.5 (S1): halving steps toward the asked height after the heights (was 3 bisection steps)
BISECT_MAX = 2
#: v1.5 (S1): the heights tried, as shares of the asked height (50 / 250 / 500 / 750 / 1000 for 500 µm)
HEIGHT_FACTORS = (0.1, 0.5, 1.0, 1.5, 2.0)
#: v1.5 (S1): in a box, the heights run evenly from this share of its Z up to Z
BOX_LOW_SHARE = 0.1
#: with no box, the top height is the asked height × this (v1.5: 2, the last of HEIGHT_FACTORS; was 4)
NO_BOX_FACTOR = max(HEIGHT_FACTORS)
#: v1.5 (S1): a height passes only when the design keeps at least this share of the model's outline (est.) [ASSUMED]
SHAPE_KEPT_MIN = 0.70
#: v1.6: a height whose print has more than this share of the model's area outside the model gets a WARNING
#: on its row (1.0: the print more than doubles the model's area) [ASSUMED] (ours; the thin-walled holder at 300 µm
#: prints 201 % outside, a solid block at the three presets under 20 %).  Since 2026-11-11 (nothing in 1.6
#: may lose a 1.5 capability): a warning limit, never a reason to refuse a height …
OUTSIDE_MAX = 1.0
#: … and the same for the share of the model left unprinted (the silhouette bar's 70 % kept, read on the print)
#: [ASSUMED] — a warning limit too
UNPRINTED_MAX = 0.30
#: v1.6: the model's fine rows the deviation is measured on (every n-th of `SHAPE_REF_ROWS`; ours)
DEVIATION_ROWS = 24
try:                                                   # v1.6 the registry (one entry per assumed value)
    from ..assumptions import Assumption, register
    register(Assumption(
        name="OUTSIDE_MAX", module=__name__, value=lambda: OUTSIDE_MAX * 100.0, unit="%",
        decides="Find a size: a height whose print has more of the model's area outside the model than this is marked "
                "with a warning (it is still offered when its outline matches)",
        source="[ASSUMED] ours, v1.6 (2026-11-10: closeness is the deviation from the skin)",
        measured_by=""))
    register(Assumption(
        name="UNPRINTED_MAX", module=__name__, value=lambda: UNPRINTED_MAX * 100.0, unit="%",
        decides="Find a size: a height whose print leaves more of the model unprinted than this is marked with a "
                "warning (it is still offered when its outline matches)",
        source="[ASSUMED] ours, v1.6: the 70 % outline bar of 1.5, read on what prints", measured_by=""))
except ImportError:                                    # pragma: no cover - a build without the registry
    pass
#: v1.5 (S1): the model is cut at this many heights for the outline match (the study's fine Z)
SHAPE_REF_ROWS = 200
#: v1.5 (S1): one try's wall-time cap, seconds [ASSUMED] — a try that hits it is not settled, never a pass
TRY_CAP_S = 300.0
#: v1.5 (S1): the module the sheet's worker imports for a probe (its `optimize` adds the outline match)
PROBE_MODULE = __name__
#: two failures at different heights are the same feature when their middles lie within this share of the height
#: (ours [ASSUMED])
SAME_FEATURE_SHARE = 0.06
#: a SUPPORT jut over nothing at least this many line widths across is a "platform" (else an "overhang"; ours)
PLATFORM_MIN_LINES = 3.0


def min_layers() -> int:
    from ..sizing import MIN_LAYERS
    return int(MIN_LAYERS)


def min_height_um(layer_um: float) -> float:
    """The ladder's bottom (µm): `sizing.MIN_LAYERS` layers — one since v1.3 (was 50)."""
    return float(min_layers()) * float(layer_um)


def snap_um(h_um: float, layer_um: float) -> float:
    """`h_um` on whole layers (at least one)."""
    lu = float(layer_um)
    return float(max(1, int(round(float(h_um) / lu))) * lu)


def ladder(lo_um: float, hi_um: float, layer_um: float, n: int = LADDER_N) -> list[float]:
    """`n` heights log-spaced from `lo_um` to `hi_um`, on whole layers, distinct, ascending."""
    lo, hi = float(lo_um), float(hi_um)
    if not (lo > 0 and hi > 0):
        return []
    if hi <= lo:
        return [snap_um(hi, layer_um)]
    out: list[float] = []
    for i in range(max(1, int(n))):
        t = i / max(1, int(n) - 1)
        h = snap_um(math.exp(math.log(lo) + t * (math.log(hi) - math.log(lo))), layer_um)
        if h not in out:
            out.append(h)
    return sorted(out)


# --------------------------------------------------------------------------- #
# the request (the sheet's envelope): {"mode": "height" | "scale" | "box", "height_um", "max_width_um", "scale",
# "box_um": [x, y, z] (None = no limit), "separate": bool}
# --------------------------------------------------------------------------- #
def request_height_um(extents_mm: Sequence[float], req: dict, layer_um: float) -> Optional[float]:
    """The height (µm) a request gives a model of `extents_mm` (as loaded): the box fitted as the Size step fits it,
    the target height capped by the max width (uniform), or the scale × its Z.  None when it cannot be read."""
    ex = [float(v) for v in extents_mm]
    mode = str(req.get("mode") or "height")
    try:
        if mode == "box":
            from .stack import box_fit
            b = [None if v is None else float(v) / 1000.0 for v in (list(req.get("box_um") or []) + [None] * 3)[:3]]
            return float(box_fit(ex, b, layer_um, separate_z=bool(req.get("separate"))).size_um[2])
        if mode == "scale":
            s = float(req.get("scale") or 0.0)
            return ex[2] * s * 1000.0 if s > 0 else None
        h = float(req.get("height_um") or 0.0)
        if not h > 0:
            return None
        w = req.get("max_width_um")
        if w and max(ex[0], ex[1]) > 0 and ex[2] > 0:
            f = (h / 1000.0) / ex[2]
            if max(ex[0], ex[1]) * f * 1000.0 > float(w) * (1 + 1e-12):
                f = float(w) / 1000.0 / max(ex[0], ex[1])
            return ex[2] * f * 1000.0
        return h
    except Exception:
        return None


def top_height_um(extents_mm: Sequence[float], req: dict, layer_um: float) -> Optional[float]:
    """The ladder's top (µm): in a box, the tallest the box allows (its Z, or less where its X / Y limit a uniform
    scale); else the asked height × NO_BOX_FACTOR, capped by the max width."""
    mode = str(req.get("mode") or "height")
    asked = request_height_um(extents_mm, req, layer_um)
    if mode == "box":
        return asked
    if asked is None:
        return None
    top = dict(req)
    if mode == "scale":
        top["scale"] = float(req.get("scale") or 0.0) * NO_BOX_FACTOR
    else:
        top["height_um"] = asked * NO_BOX_FACTOR
    return request_height_um(extents_mm, top, layer_um)


def size_heights(extents_mm: Sequence[float], req: dict, layer_um: float) -> tuple[Optional[float], list[float]]:
    """v1.5 (S1): (the asked height, the heights to try), µm on whole layers, ascending, distinct.  A box: `LADDER_N`
    evenly from `BOX_LOW_SHARE` of its height (the tallest the box allows this model) up to it; else the asked height ×
    `HEIGHT_FACTORS`, never above the top (`top_height_um`: × 2, capped by the max width).  (None, []) when the request
    cannot be read."""
    asked = request_height_um(extents_mm, req, layer_um)
    if not asked or not asked > 0:
        return None, []
    lu = float(layer_um)
    if str(req.get("mode") or "height") == "box":
        lo = snap_um(BOX_LOW_SHARE * asked, lu)
        n = max(2, int(LADDER_N))
        hs = [snap_um(lo + i * (asked - lo) / (n - 1), lu) for i in range(n)]
    else:
        top = top_height_um(extents_mm, req, lu) or asked
        hs = [snap_um(min(asked * f, top), lu) for f in HEIGHT_FACTORS]
    return float(asked), sorted(set(hs))


def request_at(req: dict, h_um: float, extents_mm: Sequence[float]) -> dict:
    """The same request at height `h_um`: the box's Z, the target height, or the scale that gives it."""
    out = dict(req)
    mode = str(req.get("mode") or "height")
    if mode == "box":
        b = (list(req.get("box_um") or []) + [None] * 3)[:3]
        out["box_um"] = [b[0], b[1], float(h_um)]
    elif mode == "scale":
        z = float(extents_mm[2])
        out["scale"] = float(h_um) / 1000.0 / z if z > 0 else req.get("scale")
    else:
        out["height_um"] = float(h_um)
    return out


def optimize_kwargs(req: dict, extents_mm: Optional[Sequence[float]] = None) -> dict:
    """The request as `candidates.optimize` keywords: ``box_mm`` + ``separate_z``, else ``target_height_mm`` +
    ``max_width_mm`` (a scale: its height, no width cap)."""
    mode = str(req.get("mode") or "height")
    if mode == "box":
        b = (list(req.get("box_um") or []) + [None] * 3)[:3]
        return {"box_mm": tuple(None if v is None else float(v) / 1000.0 for v in b),
                "separate_z": bool(req.get("separate"))}
    if mode == "scale":
        z = float(extents_mm[2]) if extents_mm is not None else None
        s = float(req.get("scale") or 0.0)
        if not (z and s > 0):
            raise ValueError("a scale needs the model's extents and a factor > 0")
        return {"target_height_mm": z * s, "max_width_mm": None}
    w = req.get("max_width_um")
    return {"target_height_mm": float(req["height_um"]) / 1000.0,
            "max_width_mm": None if w is None else float(w) / 1000.0}


# --------------------------------------------------------------------------- #
# v1.5 (S1): the shape check — the design's outline against the model's at that size
# --------------------------------------------------------------------------- #
@dataclass
class ShapeRef:
    """The model cut at `rows` fine heights, scale-free (made once per search, `shape_reference`): the mesh as the
    optimizer prepares it (repaired, its XY bounding box centred unless it is an ajslice design, its floor at z 0) at
    ×1; ``t`` = each row's share of the height, ``rows`` its section (mm), ``top`` the union of the rows,
    ``extents_mm`` the repaired mesh's extents (what every size is a factor of)."""
    t: list
    rows: list
    top: Any
    extents_mm: tuple
    centred: bool = True


@dataclass
class ProbeSource:
    """What the sheet hands a probe's worker: the model (a mesh, or a slice result) and the model's fine cut when this
    search already made it (None: the probe makes it and sends it back with its row)."""
    source: Any
    shape_ref: Optional[ShapeRef] = None


def _valid(g):
    import shapely
    if g is None:
        return shapely.Polygon()
    try:
        return g if g.is_valid else shapely.make_valid(g)
    except Exception:
        return g


def _mesh_of(source: Any):
    """The mesh behind a probe's source (a mesh, a slice result with its mesh), else None."""
    if isinstance(source, ProbeSource):
        source = source.source
    if hasattr(source, "faces"):
        return source
    if getattr(source, "plan", None) is not None:
        m = getattr(source, "mesh", None)
        return m if hasattr(m, "faces") else None
    return None


def shape_reference(source: Any, rows: int = SHAPE_REF_ROWS) -> Optional[ShapeRef]:
    """The model's fine cut for `outline_match` (`ShapeRef`) — once per search: uniform scaling maps the section at a
    share t of the height onto the scaled section, and a height scaled on its own only moves the rows, so one cut
    serves every size.  A slice result without a mesh (a generated design): its own layers are the rows.  None when
    there is nothing to cut."""
    import numpy as np
    mesh = _mesh_of(source)
    if mesh is None:
        plan = getattr(source.source if isinstance(source, ProbeSource) else source, "plan", None)
        if plan is None:
            return None
        from .stack import stack_from_plan
        st = stack_from_plan(plan)
        n = st.n_layers
        if not n:
            return None
        secs = [_valid(s) for s in st.sections]
        u = union_distinct(secs) if any(not s.is_empty for s in secs) else None
        if u is None or u.is_empty:
            return None
        x0, y0, x1, y1 = u.bounds
        return ShapeRef(t=[(k + 0.5) / n for k in range(n)], rows=secs, top=u,
                        extents_mm=(x1 - x0, y1 - y0, n * float(st.layer_height_mm)), centred=False)
    from ..io.stl import prepare_mesh, repair_if_needed
    from ..slicer.slice import section_polygons
    from .stack import _from_parts, read_design_header
    try:
        m, _rep = repair_if_needed(mesh)
    except Exception:
        m = mesh
    centred = read_design_header(mesh) is None      # (an ajslice design keeps its own XY placement, as the optimizer)
    pm, _note = prepare_mesh(m, center_xy=centred)
    H = float(pm.extents[2])
    if not H > 0:
        return None
    n = max(1, int(rows))
    t = [(j + 0.5) / n for j in range(n)]
    secs = section_polygons(pm, np.asarray(t) * H, min_trace_mm=0.0)
    out = [_valid(_from_parts(kept)) for kept, _ in secs]
    parts = [g for g in out if not g.is_empty]
    if not parts:
        return None
    return ShapeRef(t=t, rows=out, top=union_distinct(parts), extents_mm=tuple(float(v) for v in m.extents),
                    centred=centred)


def _shape_key(g) -> tuple:
    """Two sections that are the same shape (area, perimeter, bounds to 1e-9 of the part size)."""
    b = g.bounds
    q = 1e-9 * (max(abs(v) for v in b) or 1.0)
    return (float(f"{g.area:.9g}"), float(f"{g.length:.9g}"), *(int(round(v / q)) for v in b))


def union_distinct(geoms) -> Any:
    """The union of `geoms`, each distinct shape once — a prismatic part's 200 identical rows are one (the coasters'
    union of 200 copies took 6 GB)."""
    import shapely
    seen: dict = {}
    for g in geoms:
        if g is not None and not g.is_empty:
            seen.setdefault(_shape_key(g), g)
    if not seen:
        return shapely.Polygon()
    u = list(seen.values())
    return u[0] if len(u) == 1 else shapely.union_all(u)


def size_factors(ref: ShapeRef, kw: dict, layer_um: float) -> tuple[float, float]:
    """(XY factor, Z factor) the optimizer gives the model for these keywords (`stack.prepare_source`'s own maths):
    a box (+ the height scaled on its own), else the target height capped by the max width."""
    ex = list(ref.extents_mm)
    if kw.get("box_mm") is not None:
        from .stack import box_fit
        fit = box_fit(ex, kw["box_mm"], float(layer_um), separate_z=bool(kw.get("separate_z")))
        return float(fit.scale), float(fit.z_factor)
    from .stack import envelope_factor
    f, _capped = envelope_factor(ex, target_height_mm=kw.get("target_height_mm"), max_width_mm=kw.get("max_width_mm"))
    return float(f), float(f)


def _intervals(g, axis: int) -> list:
    """The merged [lo, hi] spans of `g`'s parts along X (axis 0) or Y (axis 1) — one row's front / side outline."""
    import shapely
    if g is None or g.is_empty:
        return []
    out: list = []
    for a, b in sorted((p.bounds[axis], p.bounds[axis + 2]) for p in shapely.get_parts(g) if not p.is_empty):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _iv_len(iv) -> float:
    return float(sum(b - a for a, b in iv))


def _iv_inter(a, b) -> float:
    i = j = 0
    t = 0.0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            t += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return t


def outline_match(ref: ShapeRef, stack: Any, f_xy: float, f_z: float) -> dict:
    """How much of the model's outline a design keeps (S1; the study's measure, est.): {"top", "front", "side" — each a
    silhouette IoU of the design's layers (section ∪ pillar drops) against the model at that size cut at the
    reference's fine rows —, "kept" (their mean)}.  Each fine row is compared with the design layer at its height."""
    import numpy as np
    import shapely.affinity as aff
    from .stack import layer_geometry, layer_runs
    n = int(stack.n_layers)
    dz = float(stack.layer_height_mm)
    zero = {"top": 0.0, "front": 0.0, "side": 0.0, "kept": 0.0}
    if not n or not dz > 0 or not f_xy > 0:
        return zero
    H = float(ref.extents_mm[2]) * float(f_z)
    ks = np.clip(np.floor(np.asarray(ref.t, dtype=float) * H / dz).astype(int), 0, n - 1)
    geo: dict = {}

    def layer(k: int):
        if k not in geo:
            geo[k] = _valid(layer_geometry(stack, int(k)))
        return geo[k]
    res = {}
    rows = [aff.scale(r, f_xy, f_xy, origin=(0.0, 0.0)) if not r.is_empty else r for r in ref.rows]
    for name, axis in (("front", 0), ("side", 1)):
        ivs: dict = {}
        inter = union = 0.0
        for j, r in enumerate(rows):
            k = int(ks[j])
            if k not in ivs:
                ivs[k] = _intervals(layer(k), axis)
            a, b = _intervals(r, axis), ivs[k]
            x = _iv_inter(a, b)
            inter += x
            union += _iv_len(a) + _iv_len(b) - x
        res[name] = inter / union if union > 0 else 1.0
    firsts = [layer(k0) for k0, _ in layer_runs(stack)]
    top_d = union_distinct(firsts)
    top_m = aff.scale(ref.top, f_xy, f_xy, origin=(0.0, 0.0))
    u = top_m.union(top_d).area
    res["top"] = top_m.intersection(top_d).area / u if u > 0 else 1.0
    res["kept"] = (res["top"] + res["front"] + res["side"]) / 3.0
    return {k: float(v) for k, v in res.items()}


def shape_deviation(ref: ShapeRef, plan: Any, f_xy: float, f_z: float, *, rows: int = DEVIATION_ROWS
                    ) -> Optional[dict]:
    """v1.6: how far what `plan` PRINTS lies from the model's skin at that size — the reference's fine rows
    (about `rows` of them, every n-th) scaled to the size, each against the deposit (`review.deposit`, M1) of the
    plan's layer at its height (as `outline_match` pairs them): `metrics.deviation_from_pairs`' numbers (ours).  A
    row the model is empty at compares with the nearest row that is not, the height between them added.  None when
    nothing can be compared."""
    import numpy as np
    import shapely.affinity as aff
    from ..review import deposit, sample_ks
    from .metrics import deviation_from_pairs
    from .stack import EMPTY
    n = int(getattr(plan, "n_layers", 0) or 0)
    if ref is None or not n or not f_xy > 0:
        return None
    dz = float(plan.profile.layer_height_mm)
    H = float(ref.extents_mm[2]) * float(f_z)
    has = {L.k for L in plan.layers if L.polygons}
    for c in plan.columns:
        has.update(int(k) for k, _, _ in c.centers)
    js = sample_ks(range(len(ref.rows)), rows)
    scaled: dict = {}

    def row(j: int):
        if j not in scaled:
            r = ref.rows[j]
            scaled[j] = aff.scale(r, f_xy, f_xy, origin=(0.0, 0.0)) if r is not None and not r.is_empty else EMPTY
        return scaled[j]
    live = [j for j, r in enumerate(ref.rows) if r is not None and not r.is_empty]

    def pairs():
        for j in js:
            k = int(np.clip(math.floor(float(ref.t[j]) * H / dz), 0, n - 1))
            D = deposit(plan, k) if k in has else EMPTY
            M = row(j)
            near, gap = None, 0.0
            if M.is_empty and not D.is_empty and live:
                i = min(live, key=lambda q: abs(float(ref.t[q]) - float(ref.t[j])))
                near, gap = row(i), abs(float(ref.t[i]) - float(ref.t[j])) * H
            yield D, M, 1.0, near, gap
    return deviation_from_pairs(pairs(), line_width_mm=float(plan.profile.line_width_mm))


def deviation_ok(dev: Optional[dict]) -> bool:
    """v1.6: the deviation stays within the warning limits (`OUTSIDE_MAX`, `UNPRINTED_MAX`)."""
    return bool(dev) and float(dev["printed_outside"]) <= OUTSIDE_MAX + 1e-9 and \
        float(dev["left_unprinted"]) <= UNPRINTED_MAX + 1e-9


def shape_passes(shape: Optional[dict]) -> bool:
    """A design keeps the model's shape — 1.5's rule (S1), unchanged: its outline matches by `SHAPE_KEPT_MIN` or more.
    v1.6 (nothing in 1.6 may lose a 1.5 capability): the
    deviation never refuses a height this rule passes; it warns (`deviation_warning`) and ranks the passes
    (`SizeSearch.pick`)."""
    if not shape or shape.get("kept") is None:
        return False
    return float(shape["kept"]) >= SHAPE_KEPT_MIN


def _share_out(dev: dict) -> Optional[float]:
    """1.9: the share of what prints that lies outside the model (`metrics.outside_share`, at most 100 %)."""
    from .metrics import outside_share
    return outside_share({"printed_outside": dev.get("printed_outside") or 0.0,
                          "left_unprinted": dev.get("left_unprinted") or 0.0})


def deviation_warning(dev: Optional[dict]) -> str:
    """v1.6: the row's warning in plain words, with the numbers (est.) — "prints N % outside your model (est.) —
    thin walls print one line wide" — when the print passes a warning limit, else "".  The reason: juts no deeper than
    one line (the 95th percentile) are lines wider than the model's parts; deeper ones are material added outside.
    1.9: the limit is the same (`OUTSIDE_MAX`, the area outside ÷ the model's area); the words give the share of what
    prints that lies outside (at most 100 %; it was the area ratio, "201 %")."""
    if not dev:
        return ""
    bits = []
    out, unp = float(dev.get("printed_outside") or 0.0), float(dev.get("left_unprinted") or 0.0)
    if out > OUTSIDE_MAX + 1e-9:
        line_um = float(dev.get("line_um") or 0.0)
        why = ("thin walls print one line wide" if line_um and float(dev.get("p95_jut_um") or 0.0) <= line_um + 1e-9
               else f"material is added outside it, up to {float(dev.get('largest_jut_um') or 0.0):,.0f} µm out")
        bits.append(f"prints {pct_text(_share_out(dev))} outside your model (est.) — {why}")
    if unp > UNPRINTED_MAX + 1e-9:
        bits.append(f"leaves {pct_text(unp)} of your model unprinted (est.)")
    return "; ".join(bits)


def _with_deviation(shape: dict, ref: ShapeRef, plan: Any, f_xy: float, f_z: float) -> dict:
    """`shape` + its "deviation" (`shape_deviation`, None when it cannot be measured; never fatal)."""
    dev = None
    if plan is not None:
        try:
            dev = shape_deviation(ref, plan, f_xy, f_z)
        except Exception:
            log.warning("find a size: the deviation failed", exc_info=True)
    shape["deviation"] = dev
    return shape


def prints_as_is(result: Any) -> bool:
    """The model prints as it is at this size: the optimizer's own slice of the original had no failing layer."""
    orig = getattr(result, "original", None)
    if not isinstance(orig, dict) or orig.get("fail_layers") is None:
        return False
    return int(orig.get("fail_layers") or 0) == 0


def probe_shape(result: Any, ref: Optional[ShapeRef], source: Any, profile: Any, kw: dict) -> Optional[dict]:
    """The outline match of a probe (S1): the first printable design's (its parts in their assembled pose); when it
    keeps less than `SHAPE_KEPT_MIN` — or there is none — and the model prints as it is, the model's own layers at
    that size ("already prints").  {"top", "front", "side", "kept", "design" (its name; "" = as it is), "as_is",
    "deviation" (v1.6: `shape_deviation` of its own slice, None when it has none)}; None when it cannot be
    measured.  The choice is 1.5's (the outline match); v1.6 only adds what the chosen one PRINTS against the
    model's skin."""
    if ref is None:
        return None
    lu = float(getattr(profile, "layer_height_um", 2.0) or 2.0)
    f_xy, f_z = size_factors(ref, kw, lu)
    best = None
    items = list(result or [])
    if items:
        c = items[0]
        st = st0 = getattr(c, "stack", None)
        if st is not None:
            try:
                from .candidates import assembled_stack
                st = assembled_stack(st, getattr(c, "ops", None) or []) or st
            except Exception:
                log.debug("find a size: assembled pose", exc_info=True)
            best = dict(outline_match(ref, st, f_xy, f_z), design=str(getattr(c, "name", "") or ""), as_is=False)
            # v1.6: what the design PRINTS against the model's skin — its own slice; a design whose parts
            # print laid apart (scored as assembled) is not moved back here, so it has none
            plan = getattr(getattr(c, "result", None), "plan", None) if st is st0 else None
            _with_deviation(best, ref, plan, f_xy, f_z)
    if (best is None or best["kept"] < SHAPE_KEPT_MIN) and prints_as_is(result):
        mesh = _mesh_of(source)
        if mesh is not None:
            from .stack import stack_from_mesh
            sk = {k: kw[k] for k in ("target_height_mm", "max_width_mm", "box_mm", "separate_z") if kw.get(k) is not None}
            if sk.get("box_mm") is not None:
                sk.pop("target_height_mm", None)
                sk.pop("max_width_mm", None)
            orig = stack_from_mesh(mesh, profile, **sk)
            m = dict(outline_match(ref, orig, f_xy, f_z), design="", as_is=True)
            if best is None or m["kept"] > best["kept"]:
                best = _with_deviation(m, ref, _as_is_plan(orig, profile, kw), f_xy, f_z)   # v1.6: its own print
    return best


def _as_is_plan(stack: Any, profile: Any, kw: dict) -> Any:
    """v1.6: the model's own slice at that size (`pipeline.slice_sections`, with the run's slice options) — what
    "prints as it is" prints; None when it cannot be made (never fatal)."""
    try:
        from .candidates import slice_options_applied
        with slice_options_applied(kw.get("slice_options")):
            from .. import pipeline as PL                  # (the block's slice_sections, with the options)
            return PL.slice_sections(stack, profile).plan
    except Exception:
        log.warning("find a size: the model's own slice failed", exc_info=True)
        return None


_UNSET = object()


def optimize(source, profile, *, intent: str, target_height_mm: Optional[float] = None,
             max_width_mm: Optional[float] = None, allow_removal: bool = False, progress: Optional[Callable] = None,
             cancel=None, name: Optional[str] = None, chain_budget_s: Any = _UNSET, other_outcome: Optional[dict] = None,
             infill: Any = None, box_mm: Optional[Sequence] = None, separate_z: bool = False,
             slice_options: Optional[dict] = None, probe: bool = False, budget: str = "time"):
    """One height of *Find a size* in the worker (the sheet starts it with ``module=PROBE_MODULE``): `candidates.optimize`
    with the same keywords, then — for a probe — the outline match (`probe_shape`) as ``result.shape``, and the model's
    fine cut as ``result.shape_ref`` when this probe had to make it.  ``source`` may be a `ProbeSource`.  1.9 (B3):
    ``budget`` is the optimizer's (passed on only when it is not the default "time")."""
    from . import candidates as C
    ref = source.shape_ref if isinstance(source, ProbeSource) else None
    src = source.source if isinstance(source, ProbeSource) else source
    kw: dict = dict(intent=intent, target_height_mm=target_height_mm, max_width_mm=max_width_mm,
                    allow_removal=allow_removal, progress=progress, cancel=cancel)
    if name is not None:
        kw["name"] = name
    if chain_budget_s is not _UNSET:
        kw["chain_budget_s"] = chain_budget_s
    for k, v in (("other_outcome", other_outcome), ("infill", infill), ("box_mm", box_mm),
                 ("slice_options", slice_options)):
        if v is not None:
            kw[k] = v
    if separate_z:
        kw["separate_z"] = True
    if probe:
        kw["probe"] = True
    if budget != "time":
        kw["budget"] = budget
    if kw.get("box_mm") is not None:
        kw.pop("target_height_mm", None)
        kw.pop("max_width_mm", None)
    made = False
    if probe and ref is None:
        try:
            ref = shape_reference(src)
            made = ref is not None
        except Exception:
            log.warning("find a size: the model's outline could not be cut", exc_info=True)
    out = C.optimize(src, profile, **kw)
    if probe:
        shape = None
        try:
            shape = probe_shape(out, ref, src, profile, kw)
        except Exception:
            log.warning("find a size: the outline match failed", exc_info=True)
        try:
            out.shape = shape
            out.shape_ref = ref if made else None
        except Exception:                              # (a plain list from a stand-in optimizer)
            log.debug("find a size: the result takes no attributes", exc_info=True)
    return out


# --------------------------------------------------------------------------- #
# v1.5 (S3): sizes for any model — True to scale (the run's own envelope), Design-optimized
# (the smallest footprint where the whole geometry prints as designed: `slicer.scale.min_designed_scale`, confirmed
# by one real slice) and two sizes in between (an even geometric spread, or the user's)
# --------------------------------------------------------------------------- #
#: the four sizes of the compare page's size row, in order
SIZE_KEYS = ("true", "mid1", "mid2", "design")
#: Design-optimized at or below this × the size asked is the size asked (it already prints as designed there)
SAME_SIZE_TOL = 1.01


def run_factors(extents_mm: Sequence[float], prm: dict, layer_um: float) -> tuple[float, float]:
    """(XY factor, Z factor) × the mesh as loaded that a run's parameters give (`params()` form: ``box_mm`` +
    ``separate_z``, else ``target_height_mm`` + ``max_width_mm``) — `stack.prepare_source`'s own maths."""
    ex = [float(v) for v in extents_mm]
    if prm.get("box_mm") is not None:
        from .stack import box_fit
        fit = box_fit(ex, prm["box_mm"], float(layer_um), separate_z=bool(prm.get("separate_z")))
        return float(fit.scale), float(fit.z_factor)
    from .stack import envelope_factor
    th = prm.get("target_height_mm")
    if th is None and prm.get("scale"):
        return float(prm["scale"]), float(prm["scale"])
    f, _capped = envelope_factor(ex, target_height_mm=th, max_width_mm=prm.get("max_width_mm"))
    return float(f), float(f)


def separate_height(prm: dict) -> bool:
    """The run scales the height on its own (*Scale height separately*): a size then changes X and Y only."""
    return prm.get("box_mm") is not None and bool(prm.get("separate_z"))


def size_prm(base: dict, extents_mm: Sequence[float], f_xy: float, layer_um: float) -> dict:
    """The run parameters of a size: X and Y × `f_xy` (× the mesh as loaded); the height scales with them unless the
    base run scales it separately (then it keeps the base's height) — `optimize`'s own keywords, nothing new."""
    ex = [float(v) for v in extents_mm]
    out = {k: v for k, v in dict(base).items() if k not in ("box_mm", "separate_z", "target_height_mm",
                                                            "max_width_mm", "scale")}
    if separate_height(base):
        _f0, fz0 = run_factors(ex, base, layer_um)
        out["box_mm"] = (ex[0] * f_xy, ex[1] * f_xy, ex[2] * fz0)
        out["separate_z"] = True
        out["target_height_mm"] = ex[2] * fz0
    else:
        out["target_height_mm"] = ex[2] * f_xy
    out["max_width_mm"] = None
    return out


def mid_factors(f_true: float, f_design: float) -> tuple[float, float]:
    """The two sizes in between, an even (geometric) spread: ×(D/T)^⅓ and ×(D/T)^⅔ of True to scale."""
    r = float(f_design) / float(f_true) if f_true > 0 else 1.0
    r = max(r, 1.0)
    return float(f_true) * r ** (1.0 / 3.0), float(f_true) * r ** (2.0 / 3.0)


def designed_size(source: Any, profile: Any, *, base_prm: dict, layer_um: float) -> dict:
    """The Design-optimized size for a run (background): {"report" (`DesignedScaleReport`), "f_true", "f_design"
    (× as loaded; never below True to scale), "same" (it already prints as designed at the size asked),
    "mids", "why" ("" or why there is none)}."""
    from ..slicer.scale import min_printable_scale
    mesh = _mesh_of(source)
    out: dict = {"report": None, "f_true": None, "f_design": None, "same": False, "mids": None, "why": "",
                 "extents": None}
    if mesh is None:
        out["why"] = "No mesh to measure (a generated design)."
        return out
    try:
        from ..io.stl import repair_if_needed
        mesh, _rep = repair_if_needed(mesh)
    except Exception:
        pass
    ex = [float(v) for v in mesh.extents]
    f0, fz0 = run_factors(ex, base_prm, layer_um)
    out["f_true"], out["extents"] = f0, ex
    z_fix = ex[2] * fz0 if separate_height(base_prm) else None
    rep = min_printable_scale(mesh, profile, as_designed=True, z_extent_mm=z_fix)
    out["report"] = rep
    if rep.scale is None:
        out["why"] = "No size found where every bar and gap prints as designed."
        return out
    fd = float(rep.scale)
    if fd <= f0 * SAME_SIZE_TOL:
        out["same"], fd = True, f0
    out["f_design"] = fd
    out["mids"] = mid_factors(f0, fd)
    return out


#: the slicer's flags that say a part of the design does not print as drawn (a bar dropped or widened, a gap closed
#: or too narrow) — `designed_check` counts them
DESIGN_LOSS_CODES = ("DROPPED", "WIDENED", "SUBTRACE", "GAP", "CLEARANCE")


def designed_check(source: Any, profile: Any, prm: dict, *, name: str = "") -> dict:
    """*Design-optimized*'s check slice (S3): the model as it is at the size `prm` gives, sliced once with the run's
    slice options — {"fail_layers", "losses" ({code: layers} of `DESIGN_LOSS_CODES` at WARN or above, WIDENED at any,
    and "BARS" / "GAPS": layers where a piece fails the search's own test, `slicer.scale.designed_layer_check`),
    "as_designed" (no failing layer and no loss), "candidate" (a `Candidate` of the model as designed — its slice, its
    mesh, scored against itself — offered only when nothing fails), "seconds"}."""
    import time as _t
    import numpy as np
    from ..model import Severity
    from ..pipeline import safe_command_name, slice_sections
    from .candidates import clean_slice_options
    from .contracts import Candidate
    from .metrics import compare
    from .stack import stack_from_mesh, stack_to_mesh
    t0 = _t.monotonic()
    mesh = _mesh_of(source)
    if mesh is None:
        raise ValueError("no mesh to slice (a generated design)")
    sk = {k: prm[k] for k in ("box_mm", "separate_z") if prm.get(k) is not None} if prm.get("box_mm") is not None \
        else {"target_height_mm": prm.get("target_height_mm"), "max_width_mm": prm.get("max_width_mm")}
    stem = safe_command_name(f"{name or 'design'}_opt1")
    st = stack_from_mesh(mesh, profile, name=stem, **sk)
    res = slice_sections(st, profile, name=stem, **clean_slice_options(prm.get("slice_options")))
    fail = sorted({int(f.k) for f in res.plan.flags if f.severity == Severity.FAIL and f.k is not None})
    losses: dict = {}
    for f in res.plan.flags:
        # 1.9: a layer of a run of the same closed gaps (one GAP warning for the run) still loses its gaps: its own
        # warning is carried as a fact (`slicer.widen._gap_flags`), so the count stays one per layer
        if f.code in DESIGN_LOSS_CODES and (f.severity != Severity.INFO or f.code == "WIDENED"
                                            or getattr(f, "ajslice_layer_warning", None)) and f.k is not None:
            losses.setdefault(f.code, set()).add(int(f.k))
    # every layer against the search's own test (the slicer does not flag a hole narrower than the clearance)
    from ..slicer.scale import designed_layer_check
    from .stack import layer_geometry
    lay = designed_layer_check([layer_geometry(st, k) for k in range(st.n_layers)], profile, st.n_layers)
    for code, key in (("BARS", "bars"), ("GAPS", "gaps")):
        if lay[key]:
            losses.setdefault(code, set()).update(lay[key])
    losses = {k: len(v) for k, v in losses.items()}
    out = {"fail_layers": len(fail), "losses": losses, "as_designed": not fail and not losses, "candidate": None,
           "n_layers": int(st.n_layers), "extents_mm": [float(v) for v in st.meta.get("extents_mm") or []]}
    if not fail:
        st.meta["intent"] = prm.get("intent", "preserve")
        st.meta["candidate"] = "As designed"
        counts = res.layer_status_counts()
        st.meta["original_result_summary"] = {"fail_layers": int(counts.get("fail", 0)),
                                              "warn_layers": int(counts.get("warn", 0)), "reasons": [], "details": []}
        m = compare(st, st, profile=profile, result=res)
        c = Candidate(name="As designed", intent=str(prm.get("intent") or "preserve"), ops=[], stack=st, metrics=m,
                      result=res)
        try:
            c.mesh = stack_to_mesh(st, per_body=True, profile=profile)
            c.heat = np.zeros(len(c.mesh.vertices))
        except Exception:
            log.warning("design-optimized: the mesh could not be made", exc_info=True)
        out["candidate"] = c
    out["seconds"] = _t.monotonic() - t0
    return out


def check_line(check: dict, times: str) -> str:
    """*Design-optimized*'s one line (≤ 100 characters) from its check slice."""
    if check.get("fail_layers"):
        n = int(check["fail_layers"])
        return f"At {times} every bar and gap fits, but {n:,} layer{'s' if n != 1 else ''} fail: it needs a redesign"
    loss = check.get("losses") or {}
    if not loss:
        return f"At {times} the whole design prints as designed (checked by a real slice)"
    worst = max(loss.items(), key=lambda kv: kv[1])
    what = {"DROPPED": "drop a part", "WIDENED": "widen a part", "SUBTRACE": "lose a thin part",
            "GAP": "close a gap", "CLEARANCE": "keep a gap too narrow", "BARS": "have a bar under one line",
            "GAPS": "have a gap under the clearance"}.get(worst[0], "change a part")
    return f"At {times} it prints; {worst[1]:,} layer{'s' if worst[1] != 1 else ''} still {what} (checked by a slice)"


def __getattr__(name: str):
    """The worker carries the optimizer's diagnosis cache from one run to the next through the module it imports
    (`worker._child_main`): for a probe that is this module, so it hands on `candidates._DIAG_CACHE`."""
    if name == "_DIAG_CACHE":
        from . import candidates as C
        return C._DIAG_CACHE
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# --------------------------------------------------------------------------- #
# what a failing slice fails on
# --------------------------------------------------------------------------- #
def _width_um(poly) -> Optional[float]:
    try:
        r = poly.minimum_rotated_rectangle
        xs, ys = r.exterior.coords.xy
        sides = [math.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i]) for i in range(len(xs) - 1)]
        return 1000.0 * max(sides) if sides else None
    except Exception:
        return None


def fail_features(result: Any, profile: Any) -> list[dict]:
    """The FAILs of a slice as features: each run of layers (gaps ≤ 2 layers) with one flag code / SUPPORT kind —
    {"code", "kind", "noun", "k0", "k1", "layers", "z0", "z1" (shares of the height), "width_um" (the widest spot,
    SUPPORT only), "xy" (mm)} — in layer order."""
    from .repair import fails_of
    try:
        fs = fails_of(result)
        n = int(result.plan.n_layers)
    except Exception:
        return []
    n = max(1, n)
    lw = float(getattr(profile, "line_width_mm", 0.0) or 0.0) * 1000.0
    groups: dict = {}
    for f in fs:
        key = (str(f.code), str(f.kind or ""))
        runs = groups.setdefault(key, [])
        w = _width_um(f.polygon) if f.polygon is not None else None
        if runs and int(f.k) - runs[-1]["k1"] <= 2:
            r = runs[-1]
            r["k1"] = max(r["k1"], int(f.k))
            r["ks"].add(int(f.k))
            if w is not None:
                r["width_um"] = max(r["width_um"] or 0.0, w)
            if f.xy is not None:
                r["pts"].append(tuple(f.xy))
        else:
            runs.append({"code": key[0], "kind": key[1], "k0": int(f.k), "k1": int(f.k), "ks": {int(f.k)},
                         "width_um": w, "pts": [tuple(f.xy)] if f.xy is not None else []})
    out = []
    for runs in groups.values():
        for r in runs:
            pts = r.pop("pts")
            ks = r.pop("ks")
            r["layers"] = len(ks)
            r["z0"], r["z1"] = r["k0"] / n, (r["k1"] + 1) / n
            r["xy"] = (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)) if pts else None
            r["noun"] = feature_noun(r["code"], r["kind"], r.get("width_um"), lw)
            out.append(r)
    out.sort(key=lambda r: (r["k0"], r["code"]))
    return out


def feature_noun(code: str, kind: str, width_um: Optional[float], line_um: float) -> str:
    """What the failing feature is, in one word or two: "platform", "overhang", "ledge", "slope", "thin pillar", …"""
    if code == "SUPPORT":
        if kind == "floating":
            return "platform" if (width_um or 0.0) >= PLATFORM_MIN_LINES * max(line_um, 1e-9) else "overhang"
        return {"flat": "ledge", "angled": "slope"}.get(kind, "overhang")
    return {"ANGLE": "thin pillar", "STEP": "thin pillar", "DROPPED": "fine detail", "OVERLAP": "layer",
            "OVERHANG": "surface", "GAP": "opening", "CLEARANCE": "gap", "CONVERGE": "wall"}.get(code, "feature")


_PLURAL = {"thin pillar": "thin pillars", "fine detail": "fine details", "overhang": "overhangs", "platform": "platforms",
           "ledge": "ledges", "slope": "slopes", "layer": "layers", "surface": "surfaces", "opening": "openings",
           "gap": "gaps", "wall": "walls", "feature": "features"}


def feature_verb(code: str, kind: str, many: bool) -> str:
    """What is wrong with it: "has nothing under it" / "have nothing under them", …"""
    if code == "SUPPORT":
        if kind == "floating":
            return "have nothing under them" if many else "has nothing under it"
        if kind == "flat":
            return "stick out flat over the layer below" if many else "sticks out flat over the layer below"
        return "lean out past the critical angle" if many else "leans out past the critical angle"
    one, several = {
        "ANGLE": ("leans too far", "lean too far"), "STEP": ("steps sideways too far", "step sideways too far"),
        "DROPPED": ("is thinner than one line", "are thinner than one line"),
        "OVERLAP": ("only half-overlaps the one below", "only half-overlap the ones below"),
        "OVERHANG": ("faces down too steeply", "face down too steeply"),
        "GAP": ("closes", "close"), "CLEARANCE": ("is too narrow", "are too narrow"),
        "CONVERGE": ("grows into the next one", "grow into the next ones")}.get(code, ("fails a check", "fail a check"))
    return several if many else one


def _cell_what(f: dict) -> str:
    """A table cell's few words for a feature: "nothing under a platform", "a thin pillar leans", …"""
    noun = f.get("noun") or "feature"
    if f.get("code") == "SUPPORT" and f.get("kind") == "floating":
        return f"nothing under {'an' if noun[0] in 'aeiou' else 'a'} {noun}"
    return f"{'an' if noun[0] in 'aeiou' else 'a'} {noun} {feature_verb(f.get('code', ''), f.get('kind', ''), False)}"


def layers_text(k0: int, k1: int) -> str:
    return f"layer {k0:,}" if k0 == k1 else f"layers {k0:,}–{k1:,}"


def width_text(um: Optional[float]) -> str:
    if not um:
        return ""
    return f"{um / 1000.0:.1f} mm wide" if um >= 1000.0 else f"{um:,.0f} µm wide"


# --------------------------------------------------------------------------- #
# a row of the table
# --------------------------------------------------------------------------- #
def pct_text(x: Optional[float]) -> str:
    """A share as the table says it: "89 %" (whole percent; "under 1 %" for a trace)."""
    if x is None:
        return "—"
    v = 100.0 * float(x)
    return "under 1 %" if 0.0 < v < 0.5 else f"{v:.0f} %"   # v1.6.0 (UI-32): never "<" in rich text


def shape_line(shape: Optional[dict]) -> str:
    """The table's one plain line for the outline match (S1): "Shape kept: 89 %"."""
    return f"Shape kept: {pct_text(shape.get('kept'))}" if shape and shape.get("kept") is not None else \
        "Shape not measured"


def deviation_line(dev: Optional[dict]) -> str:
    """v1.6: the table's words for the deviation — "11 % outside · 3 % unprinted" ("" when not measured).  1.9: the
    first is the share of what prints that lies outside the model (at most 100 %)."""
    if not dev:
        return ""
    return f"{pct_text(_share_out(dev))} outside · {pct_text(dev.get('left_unprinted'))} unprinted"


def deviation_tip(dev: Optional[dict]) -> str:
    """v1.6: the deviation in plain words, with the warning limits, for a tooltip ("" when not measured)."""
    if not dev:
        return ""
    return (f"what prints there: {pct_text(_share_out(dev))} of it lies outside the model (an area "
            f"{float(dev.get('printed_outside') or 0.0):.2g} × the model's own; the farthest "
            f"{float(dev.get('largest_jut_um') or 0.0):,.0f} µm out, 95 % within "
            f"{float(dev.get('p95_jut_um') or 0.0):,.0f} µm) and {pct_text(dev.get('left_unprinted'))} of the model is "
            f"left unprinted (est.) — a warning shows once the area outside passes {OUTSIDE_MAX:g} × the model's own or "
            f"{UNPRINTED_MAX:.0%} of the model is unprinted")


def shape_tip(shape: Optional[dict]) -> str:
    """The match's parts and the bar, for a tooltip (v1.6: what prints, when measured, then the outline)."""
    if not shape or shape.get("kept") is None:
        return "the outline match could not be measured, so this height is not offered"
    dv = deviation_tip(shape.get("deviation"))
    return ((f"{dv}; " if dv else "") +
            f"its outline matches the model's by {pct_text(shape['kept'])} (top {pct_text(shape.get('top'))}, front "
            f"{pct_text(shape.get('front'))}, side {pct_text(shape.get('side'))}; est.) — a height passes at "
            f"{SHAPE_KEPT_MIN:.0%} or more")


def _shape_cell(shape: Optional[dict]) -> str:
    """The deviation (when measured) and the outline match, as the table's cell ends."""
    dl = deviation_line((shape or {}).get("deviation"))
    return (f"{dl} · " if dl else "") + shape_line(shape)


def probe_row(height_um: float, result: Any, *, seconds: Optional[float] = None) -> dict:
    """One height's row from a probe run's `Candidates`: {"height_um", "ok", "name", "fail_layers", "what", "where",
    "features", "text" (the cell), "tip" (its tooltip), "seconds", "timed_out", "shape", "as_is", "shape_lost"}.
    v1.5 (S1): ok is True only when a printable design — or the model as it is, where it prints so — keeps the shape
    (`result.shape["kept"]` ≥ `SHAPE_KEPT_MIN`, set by this module's `optimize`); a printable design that loses the
    shape, or whose shape could not be measured, is not a pass.  v1.6: a pass whose print passes a warning limit
    has "warn" (`deviation_warning`) and says it in its cell ("▲ prints N % outside your model (est.)") and tip."""
    row: dict = {"height_um": float(height_um), "ok": False, "name": "", "fail_layers": None, "what": "", "where": "",
                 "features": [], "seconds": seconds, "timed_out": False, "shape": None, "as_is": False,
                 "shape_lost": False}
    items = list(result or [])
    shape = getattr(result, "shape", None)
    shape = dict(shape) if isinstance(shape, dict) else None
    ref = getattr(result, "shape_ref", None)
    if ref is not None:
        row["shape_ref"] = ref                         # (the sheet keeps it for the next heights)
    as_is = bool(shape and shape.get("as_is")) or (not items and prints_as_is(result))
    if items or as_is:
        row["shape"] = shape
        row["as_is"] = as_is
        name = "" if as_is else str((shape or {}).get("design") or getattr(items[0], "name", "") or "a design")
        row["name"] = name or "As it is"
        kept = (shape or {}).get("kept")
        h = f"{height_um:,.0f} µm"
        what = "the model prints as it is (no redesign needed)" if as_is else \
            f"a design with 0 failing layers ({row['name']})"
        cell = _shape_cell(shape)                      # v1.6: what prints (when measured), then the outline
        if shape_passes(shape):                        # 1.5's rule (v1.6: the deviation never refuses)
            row["ok"] = True
            warn = deviation_warning((shape or {}).get("deviation"))
            row["warn"] = warn                         # v1.6: past a warning limit, in plain words (est.)
            if warn:
                short = "; ".join(b.split(" — ")[0] for b in warn.split("; "))
                cell = f"{shape_line(shape)} · ▲ {short}"
            row["text"] = (f"Prints as it is · {cell}" if as_is else
                           f"Printable · {row['name']} · {cell}")
            row["tip"] = f"{h}: {what}; {shape_tip(shape)}." + (f" Warning: it {warn}." if warn else "")
        else:
            row["shape_lost"] = kept is not None
            row["text"] = ((f"Shape lost · {cell}" if kept is not None else
                            f"Prints · {cell}") if as_is else
                           (f"Shape lost · {row['name']} · {cell}" if kept is not None else
                            f"Printable · {row['name']} · {cell}"))
            row["tip"] = f"{h}: {what}, but {shape_tip(shape)} — not offered."
        return row
    cl = getattr(result, "closest", None)
    meta = ((getattr(getattr(cl, "stack", None), "meta", None) or {}).get("closest_attempt")) if cl is not None else None
    skipped = [s for s in (getattr(result, "skipped", None) or []) if isinstance(s, dict)]
    row["timed_out"] = bool(skipped) and all(str(s.get("reason")) in ("time", "memory", "run_time", "not_applied",
                                                                      "base_only") for s in skipped)
    if meta:
        feats = list(meta.get("features") or [])
        row["features"] = feats
        n = len(meta.get("fail_layers") or [])
        row["fail_layers"] = n
        if feats:
            top = max(feats, key=lambda f: (f.get("layers", 0), -f.get("k0", 0)))
            row["what"] = _cell_what(top)
            row["where"] = layers_text(top["k0"], top["k1"])
            row["text"] = f"{n:,} {'layers fail' if n != 1 else 'layer fails'}: {row['what']}, {row['where']}"
        else:
            row["what"] = str(meta.get("why") or "")
            row["text"] = f"{n:,} {'layers fail' if n != 1 else 'layer fails'}"
        bits = [f"{_cell_what(f)} ({layers_text(f['k0'], f['k1'])}" + (f", {width_text(f.get('width_um'))}"
                                                                        if f.get("width_um") else "") + ")"
                for f in feats[:6]]
        row["tip"] = (f"{height_um:,.0f} µm: the closest redesign ({meta.get('chain') or 'a redesign'}) still fails on "
                      f"{n:,} layer{'s' if n != 1 else ''}" + (": " + "; ".join(bits) if bits else "")
                      + (f" · {meta.get('why')}" if meta.get("why") and not bits else "") + ".")
        return row
    if row["timed_out"]:
        row["text"] = "No design within the time limit"
        row["tip"] = (f"{height_um:,.0f} µm: no redesign finished within its time budget — not known to print here.")
        return row
    why = str(getattr(result, "why", "") or "")
    row["text"] = "No printable design"
    row["tip"] = f"{height_um:,.0f} µm: {why}" if why else f"{height_um:,.0f} µm: no redesign prints here."
    return row


def stopped_row(height_um: float) -> dict:
    """A height whose run was stopped (Stop): not tested, never offered."""
    return {"height_um": float(height_um), "ok": None, "name": "", "fail_layers": None, "what": "", "where": "",
            "features": [], "seconds": None, "timed_out": False, "stopped": True, "text": "Stopped",
            "tip": f"{height_um:,.0f} µm: stopped before it finished — not tested."}


def unsettled_row(height_um: float, seconds: float = TRY_CAP_S) -> dict:
    """v1.5 (S1): a try ended at its wall-time cap (`TRY_CAP_S`): not settled — tried, never a pass, never retried."""
    cap = f"{seconds / 60.0:.0f} min" if seconds >= 60 else f"{seconds:.0f} s"
    return {"height_um": float(height_um), "ok": False, "name": "", "fail_layers": None, "what": "", "where": "",
            "features": [], "seconds": float(seconds), "timed_out": True, "unsettled": True,
            "text": f"Not settled in {cap}",
            "tip": (f"{height_um:,.0f} µm: the try was ended at its {seconds:,.0f} s limit before it finished — not "
                    "known to print here, so it is not offered.")}


# --------------------------------------------------------------------------- #
# the search
# --------------------------------------------------------------------------- #
def outside_of(row: dict) -> float:
    """v1.6: a row's printed outside in whole percent (how `SizeSearch.pick` ranks the passes), inf when not
    measured."""
    dev = ((row or {}).get("shape") or {}).get("deviation")
    if not dev or dev.get("printed_outside") is None:
        return math.inf
    return float(round(100.0 * float(dev["printed_outside"])))


class SizeSearch:
    """The heights to try and what they gave (module doc).  Drive it: ``while (h := s.next_height()) is not None:
    s.add(row_for(h))`` — or stop at any time; `pick()` is always a tested printable height or None.

    v1.5 (S1): ``heights`` (`size_heights`) are tried nearest the asked height first (the lower on a tie, as `pick`
    breaks ties); the heights stop once none left can beat the best pass, then at most ``bisect`` halving steps toward
    the asked height (`_bisect_height`).  Without ``heights``, `LADDER_N` log-spaced from ``lo_um`` to ``hi_um``
    (1.3–1.4's ladder), tried the same way."""

    def __init__(self, asked_um: float, lo_um: Optional[float] = None, hi_um: Optional[float] = None,
                 layer_um: float = 2.0, *, heights: Optional[Sequence[float]] = None, n: int = LADDER_N,
                 bisect: int = BISECT_MAX) -> None:
        self.asked_um = float(asked_um)
        self.layer_um = float(layer_um)
        if heights is not None:
            self.heights = sorted({float(h) for h in heights if h and float(h) > 0})
        else:
            lo, hi = float(lo_um), float(max(hi_um, lo_um))
            self.heights = ladder(lo, hi, self.layer_um, n)
        self.lo_um = self.heights[0] if self.heights else float(asked_um)
        self.hi_um = self.heights[-1] if self.heights else float(asked_um)
        self.bisect_max = int(bisect)
        self.bisected = 0
        self.rows: list[dict] = []
        self.stopped = False
        self._queue = sorted(self.heights, key=self._rank)

    def _rank(self, h: float) -> tuple:
        """Nearest the asked height first; the lower on a tie (the order `pick` prefers)."""
        return (abs(float(h) - self.asked_um), float(h))

    # ------------------------------------------------------------------ driving
    def planned(self) -> int:
        """Runs this search makes at most (the heights + the halving steps)."""
        return len(self.heights) + self.bisect_max

    def tested(self) -> set:
        return {r["height_um"] for r in self.rows if r.get("ok") is not None}

    def next_height(self) -> Optional[float]:
        if self.stopped:
            return None
        done = self.tested() | {r["height_um"] for r in self.rows}
        best = self._nearest_pass()                    # (1.5's: the search tries the same heights)
        while self._queue:
            h = self._queue[0]
            if h in done:
                self._queue.pop(0)
                continue
            if best is not None and self._rank(h) >= self._rank(best["height_um"]):
                self._queue.clear()                    # no untried height can beat the best pass
                break
            return self._queue.pop(0)
        if self.bisected >= self.bisect_max:
            return None
        h = self._bisect_height()
        if h is None:
            return None
        self.bisected += 1
        return h

    def add(self, row: dict) -> None:
        self.rows = [r for r in self.rows if r["height_um"] != row["height_um"]] + [dict(row)]
        self.rows.sort(key=lambda r: r["height_um"])

    def stop(self) -> None:
        self.stopped = True

    @property
    def done(self) -> bool:
        return self.stopped or (not self._queue and (self.bisected >= self.bisect_max or self._bisect_height() is None))

    def _settled(self) -> list[dict]:
        """Tested rows that answered (a pass or a fail) — not stopped, not ended at the time cap."""
        return [r for r in self.rows if r.get("ok") is not None and not r.get("unsettled")]

    def boundary(self) -> Optional[tuple]:
        """(fail height, pass height) — adjacent settled heights, one printable and one not, the pair nearest the
        asked height (its interval's distance to it); None without one."""
        rs = self._settled()
        pairs = [(a, b) for a, b in zip(rs, rs[1:]) if bool(a["ok"]) != bool(b["ok"])]
        if not pairs:
            return None

        def dist(p):
            lo, hi = p[0]["height_um"], p[1]["height_um"]
            return 0.0 if lo <= self.asked_um <= hi else min(abs(self.asked_um - lo), abs(self.asked_um - hi))
        a, b = min(pairs, key=lambda p: (dist(p), p[0]["height_um"]))
        return (a["height_um"], b["height_um"]) if not a["ok"] else (b["height_um"], a["height_um"])

    def _bisect_height(self) -> Optional[float]:
        """v1.5 (S1): one halving step toward the asked height — the middle (on whole layers) of the best pass and the
        nearest settled fail on the asked side of it, when that middle is untried and could beat the pass; None
        without a pass, or when nothing between them can."""
        best = self._nearest_pass()
        if best is None:
            return None
        p = float(best["height_um"])
        if p == self.asked_um:
            return None
        side = 1.0 if self.asked_um > p else -1.0
        fails = [float(r["height_um"]) for r in self._settled() if not r["ok"] and (float(r["height_um"]) - p) * side > 0]
        if not fails:
            return None
        f = min(fails, key=lambda h: abs(h - p))
        m = snap_um((p + f) / 2.0, self.layer_um)
        if min(p, f) >= m or m >= max(p, f) or m in {r["height_um"] for r in self.rows}:
            return None
        if self._rank(m) >= self._rank(p):
            return None
        return m

    # ------------------------------------------------------------------ the answer
    def passes(self) -> list[dict]:
        return [r for r in self.rows if r.get("ok") is True]

    def _nearest_pass(self) -> Optional[dict]:
        """1.5's pick: the printable height closest to the asked one (the lower on a tie) — what drives the search."""
        ps = self.passes()
        if not ps:
            return None
        return min(ps, key=lambda r: (abs(r["height_um"] - self.asked_um), r["height_um"]))

    def pick(self) -> Optional[dict]:
        """The answer (*Use this size*): a tested printable height, else None.  v1.6 (2026-11-11):
        of the heights that pass, the one whose print has the least outside the model (whole percent, `outside_of`;
        a height without the measure after every measured one), then 1.5's order: closest to the asked height, the
        lower on a tie."""
        ps = self.passes()
        if not ps:
            return None
        return min(ps, key=lambda r: (outside_of(r), abs(r["height_um"] - self.asked_um), r["height_um"]))

    def pick_is_nearest(self) -> bool:
        """The pick is also the printable height closest to the asked one (1.5's answer)."""
        return self.pick() is self._nearest_pass()

    def failed_rows(self) -> list[dict]:
        return [r for r in self.rows if r.get("ok") is False]

    def cause(self) -> Optional[dict]:
        """When nothing prints: the feature that fails at the most heights tried — {"text" (e.g. "platforms 2–3 have
        nothing under them (1.4 mm wide)"), "heights" (how many), "of" (heights tried), "all" (at every one),
        "code", "kind", "height_um" (the height it is named at)}; None without a failing feature."""
        rows = self._settled()
        feats = [(r["height_um"], f) for r in rows for f in (r.get("features") or [])]
        if not feats:
            return None
        clusters: list[dict] = []
        for h, f in sorted(feats, key=lambda t: ((t[1]["z0"] + t[1]["z1"]) / 2.0, t[0])):
            c = (f["z0"] + f["z1"]) / 2.0
            cls = (f["code"], f.get("kind", ""))
            hit = next((cl for cl in clusters if cl["cls"] == cls and abs(cl["c"] - c) <= SAME_FEATURE_SHARE), None)
            if hit is None:
                hit = {"cls": cls, "c": c, "n": 0, "items": []}
                clusters.append(hit)
            hit["items"].append((h, f))
            hit["n"] += 1
            hit["c"] = sum((x["z0"] + x["z1"]) / 2.0 for _, x in hit["items"]) / len(hit["items"])
        for cl in clusters:
            cl["heights"] = sorted({h for h, _ in cl["items"]})
            cl["layers"] = sum(int(f.get("layers") or 0) for _, f in cl["items"])
        top = max(clusters, key=lambda cl: (len(cl["heights"]), cl["layers"], -cl["c"]))
        # every feature of that kind failing at as many heights is named with it ("platforms 2–3"), at the tallest
        # height they all fail at (the most layers: the clearest picture), numbered among that height's features of
        # the same kind from the bottom
        group = [cl for cl in clusters if cl["cls"] == top["cls"] and len(cl["heights"]) == len(top["heights"])]
        common = set(top["heights"]).intersection(*[set(cl["heights"]) for cl in group])
        h_rep = max(common or top["heights"])
        best = {"cls": top["cls"], "heights": top["heights"], "c": top["c"],
                "items": [it for cl in group for it in cl["items"]]}
        mine = [f for h, f in best["items"] if h == h_rep]
        noun = max((f["noun"] for f in mine), key=lambda s: sum(1 for f in mine if f["noun"] == s))
        same = sorted([f for r in rows if r["height_um"] == h_rep for f in (r.get("features") or [])
                       if f.get("noun") == noun], key=lambda f: f["k0"])
        idx = sorted({i + 1 for i, f in enumerate(same) if any(f is m for m in mine)})
        many = len(idx) > 1
        if len(same) > 1 and idx:
            num = f"{idx[0]}" if len(idx) == 1 else (f"{idx[0]}–{idx[-1]}" if idx == list(range(idx[0], idx[-1] + 1))
                                                       else ", ".join(str(i) for i in idx))
            subject = f"{_PLURAL.get(noun, noun + 's') if many else noun} {num}"
        else:
            zc = 100.0 * best["c"]
            subject = f"the {noun} at about {zc:.0f} % of the height"
            many = False
        widths = [float(f["width_um"]) for f in mine if f.get("width_um")]
        wt = width_text(max(widths)) if widths else ""
        verb = feature_verb(best['cls'][0], best['cls'][1], many)
        text = f"{subject} {verb}" + (f" ({wt})" if wt else "")
        # v1.3 fix round (2026-11-07): the warning's words — "<subject>, with nothing under it" / "<subject>, which
        # leans too far" (the same facts as "text")
        if best["cls"] == ("SUPPORT", "floating"):
            clause = f"{subject}, with nothing under {'them' if many else 'it'}"
        else:
            clause = f"{subject}, which {verb}"
        clause += f" ({wt})" if wt else ""
        return {"text": text, "clause": clause, "heights": len(best["heights"]), "of": len(rows),
                "all": len(best["heights"]) == len(rows) and len(rows) > 0, "code": best["cls"][0],
                "kind": best["cls"][1], "height_um": h_rep}

    def warning_lines(self) -> tuple[str, str]:
        """The warning, as two lines of at most 100 characters: "Cause of failure: likely <the feature>,
        with nothing under it." and "Consider a redesign of the base model — this feature struggles at all scales."
        ("at the sizes tried" unless it failed at every height tried).  v1.3 fix round (2026-11-07): the words kept, the
        grammar fixed (was "Cause of failure is likely <the feature> has nothing under it.")."""
        c = self.cause()
        if c is None:
            failed = self.failed_rows()
            if failed and all(r.get("shape_lost") for r in failed):     # v1.5 (S1): it prints, but not as the model
                return ("Cause of failure: likely the size — what prints there loses the model's shape.",
                        "Try a larger size, or consider a redesign of the base model.")
            if self.rows and all(r.get("timed_out") for r in failed):
                return ("Cause of failure: likely the time limit — no redesign finished in time.",
                        "Run it without the time limit at one size, or consider a redesign of the base model.")
            return ("Cause of failure: not clear — no redesign printed at any size tried.",
                    "Consider a redesign of the base model.")
        where = "at all scales" if c["all"] else "at the sizes tried"
        return (f"Cause of failure: likely {c['clause']}.",
                f"Consider a redesign of the base model — this feature struggles {where}.")


# --------------------------------------------------------------------------- #
# 1.9 (row B3): the search's time, said before it runs — a typical and a worst-case time
# --------------------------------------------------------------------------- #
#: seconds a try costs around its optimizer run: the worker process started, the model handed over, the row sent back
#: [ASSUMED] (ours, measured: the median of FIND_TIME_MEASURED's 35 runs, 0.56–0.89 s)
FIND_TRY_START_S = 0.73
#: a try's optimizer seconds in units of ONE slice of the model at that height, that slice's cost read in reference
#: seconds of work (`slice_work_s`: the work meter's weights for its layers and contours) [ASSUMED] (ours, measured:
#: the median of FIND_TIME_MEASURED's 35 runs, 4.2–26.3)
FIND_TRY_SLICES = 8.7
#: a try's optimizer seconds per layer, when the slice on screen has no contour count [ASSUMED] (ours, measured: the
#: median of FIND_TIME_MEASURED's 35 runs, 0.058–0.356 s)
FIND_TRY_S_PER_LAYER = 0.16
#: how the three values above were measured
FIND_TIME_MEASURED = ("1.9, 2026-12-12: 12 searches (35 runs) driven as the app drives them — each run in the "
                      "optimizer's own process, its 300 s cap, the window's default slice options, intent preserve "
                      "— on the synthetic SYNTH_v170 hooked, tilt90 and corner models at presets 300 and 300-LFP, "
                      "asked at the height as loaded and at a quarter of it, on a two-core build computer shared "
                      "with other work; each constant is the median of its 35 runs.  The searches took 5.6–230.6 s "
                      "of wall time (1–5 runs each), none near the worst case.  The contours per layer of these "
                      "models are 1.8–3.2; a model with many more outlines or vertices per layer may take longer "
                      "than the typical time.")


def slice_work_s(layers: float, contours_per_layer: float) -> float:
    """Reference seconds of work of one slice of ``layers`` layers with ``contours_per_layer`` contours each: the work
    meter's weights for a layer prepared and a contour classified (`workmeter.WORK_WEIGHTS`), / `WORK_UNITS_PER_S`.
    The same on every computer (counts, never a clock)."""
    from ..workmeter import WORK_UNITS_PER_S, WORK_WEIGHTS
    per = float(WORK_WEIGHTS.get("layers_sliced", 0.0)) + float(WORK_WEIGHTS.get("contours_classified", 0.0)) * \
        max(0.0, float(contours_per_layer))
    return max(0.0, float(layers)) * per / float(WORK_UNITS_PER_S)


def try_typical_s(height_um: float, layer_um: float, contours_per_layer: Optional[float] = None) -> float:
    """A try's typical seconds at ``height_um``: `FIND_TRY_START_S` + `FIND_TRY_SLICES` × one slice of the model there
    (`slice_work_s`, its layers from the height, its contours per layer from the slice on screen) — or, without the
    contours, `FIND_TRY_S_PER_LAYER` × its layers; never more than a try may take (`TRY_CAP_S`)."""
    n = max(1, int(round(float(height_um) / float(layer_um))))
    if contours_per_layer is not None and contours_per_layer > 0:
        run = FIND_TRY_SLICES * slice_work_s(n, contours_per_layer)
    else:
        run = FIND_TRY_S_PER_LAYER * n
    return min(float(TRY_CAP_S), FIND_TRY_START_S + run)


def search_time(search: SizeSearch, *, contours_per_layer: Optional[float] = None) -> dict:
    """The search's time before it runs (seconds, the computer's clock; ours):

    * **worst case** — every run it may make (`SizeSearch.planned`: the heights + the halving steps) ends at its cap:
      runs × (`TRY_CAP_S` + the worker's `CANCEL_GRACE_S`, the time a capped run takes to end);
    * **typical** — every one of those runs at its typical time (`try_typical_s`; a halving step counted at the asked
      height, as it lies between it and a pass).  A search stops early when the height asked prints, or once no
      height left can beat the best pass, so it often takes less (one run when the height asked prints: ``one_s``).

    {"runs", "lo_um", "hi_um", "asked_um", "typical_s", "worst_s", "one_s", "try_cap_s", "per_try": [(h, s)],
    "contours_per_layer"}."""
    from .worker import CANCEL_GRACE_S
    lu = float(search.layer_um)
    hs = list(search.heights) + [float(search.asked_um)] * int(search.bisect_max)
    per = [(float(h), try_typical_s(h, lu, contours_per_layer)) for h in hs]
    runs = int(search.planned())
    return {"runs": runs, "lo_um": float(search.lo_um), "hi_um": float(search.hi_um),
            "asked_um": float(search.asked_um), "typical_s": float(sum(s for _h, s in per)),
            "worst_s": float(runs * (float(TRY_CAP_S) + float(CANCEL_GRACE_S))),
            "one_s": try_typical_s(search.asked_um, lu, contours_per_layer), "try_cap_s": float(TRY_CAP_S),
            "per_try": per, "contours_per_layer": contours_per_layer}


def minutes_text(seconds: float) -> str:
    """A duration in words for the confirm: "40 s", "4 min", "1 h 5 min" (minutes rounded up)."""
    s = max(0.0, float(seconds))
    if s < 60.0:
        return f"{max(1, int(math.ceil(s / 10.0)) * 10):d} s" if s >= 10.0 else f"{max(1, int(math.ceil(s))):d} s"
    m = int(math.ceil(s / 60.0))
    return f"{m} min" if m < 60 else f"{m // 60} h {m % 60} min" if m % 60 else f"{m // 60} h"


def time_question(t: dict) -> tuple[str, str]:
    """The confirm before *Find a size* runs: (title, text) — its question line with both times, then how each is
    reckoned (`search_time`)."""
    runs, cap = int(t["runs"]), float(t["try_cap_s"])
    head = (f"Find a size takes about {minutes_text(t['typical_s'])}, at most {minutes_text(t['worst_s'])}. "
            "Run it now?")
    how_typ = (f"Typical, about {minutes_text(t['typical_s'])}: each of the {runs} runs at its usual time — from the "
               "height and from the layers and outlines of the slice on screen"
               if t.get("contours_per_layer") else
               f"Typical, about {minutes_text(t['typical_s'])}: each of the {runs} runs at its usual time for its "
               "height")
    how_typ += (f". It stops early when the height asked prints (one run, about {minutes_text(t['one_s'])}) or once "
                "no height left can do better.")
    how_worst = (f"Worst case, {minutes_text(t['worst_s'])}: every run goes on until its limit of "
                 f"{minutes_text(cap)} and is then ended.")
    text = (f"{head}\n\nUp to {runs} optimizer runs, one height at a time from {t['lo_um']:,.0f} to "
            f"{t['hi_um']:,.0f} µm, nearest the {t['asked_um']:,.0f} µm asked first.\n\n{how_typ}\n{how_worst}\n\n"
            "Stop ends it at any time; the heights tested by then are kept. Times are estimates for this computer.")
    return "Find a size", text


def run_find_size(probe: Callable[[float], dict], search: SizeSearch, *, stop: Optional[Callable[[], bool]] = None,
                  progress: Optional[Callable[[float, str], None]] = None) -> SizeSearch:
    """Run a search one height at a time with ``probe(height_um) -> row`` (`probe_row` of a real run, or a fake in the
    tests); ``stop()`` True ends it between runs.  Returns the search."""
    i = 0
    while True:
        if stop is not None and stop():
            search.stop()
            break
        h = search.next_height()
        if h is None:
            break
        if progress is not None:
            progress(i / max(1, search.planned()), f"{h:,.0f} µm")
        search.add(probe(h))
        i += 1
    if progress is not None:
        progress(1.0, "done")
    return search


__all__ = ["SizeSearch", "run_find_size", "ladder", "snap_um", "min_height_um", "request_height_um", "top_height_um",
           "size_heights", "request_at", "optimize_kwargs", "fail_features", "probe_row", "stopped_row",
           "unsettled_row", "feature_noun", "feature_verb", "ShapeRef", "ProbeSource", "shape_reference",
           "outline_match", "probe_shape", "size_factors", "prints_as_is", "shape_line", "LADDER_N", "BISECT_MAX",
           "NO_BOX_FACTOR", "HEIGHT_FACTORS", "BOX_LOW_SHARE", "SHAPE_KEPT_MIN", "SHAPE_REF_ROWS", "TRY_CAP_S",
           "PROBE_MODULE", "shape_deviation", "deviation_ok", "shape_passes", "deviation_line", "deviation_tip",
           "deviation_warning", "outside_of",
           "OUTSIDE_MAX", "UNPRINTED_MAX", "DEVIATION_ROWS",
           "search_time", "try_typical_s", "slice_work_s", "time_question", "minutes_text", "FIND_TRY_START_S",
           "FIND_TRY_SLICES", "FIND_TRY_S_PER_LAYER", "FIND_TIME_MEASURED"]
