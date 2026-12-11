"""
ajslice.lisp.order — the order the head visits a layer's features (v0.7).

process rule: "builds should be optimized for build speeds (IE, pillars should probably be nearby, and similar
layer heights near each other to limit tool pathing times."  His NMC coupon PRG moved the head 1,568 mm between
features to deposit 286 mm; in layers 50–99 it crossed 3.6 mm and back for six drops (ours, from the PRG).

Orders (one AutoCAD entity = one PRG feature; VMTools converts them in drawing order — checked on the coupon PRG,
940 / 940 features in .lsp order):

* ``rows`` — v0.1–v0.6: pillars in row-major boustrophedon (y rows of 3 droplets, even rows L→R, odd rows R→L), then
  the paths in plan order, as drawn.  The generators keep it (they reproduce the group's known-good files).
* ``nearest`` — every layer starts at the feature nearest the plan's lower-left corner (the SAME start each layer, so
  every feature is revisited once per layer time — no feature printed twice in a row across a layer change), then
  always goes to the nearest feature not yet printed: an open path may be printed from either end (reversed: vertices
  reversed, bulges negated), a closed path from its nearest vertex (rotated); a pillar Arc starts where its k·90°
  rotation puts it.  Ties go to the lower y, then the lower x (a regular grid comes out in the row-major
  boustrophedon).  A layer whose nearest tour is not shorter than its row order keeps the row order.  The default for
  sliced parts and the calibration coupon.  Layers with more than NEAREST_MAX features keep the row order (time).
  v1.3 (item 7, process rule: "the print path seems a bit off — it should optimize for the whole stl layer"): the
  greedy tour is then improved over the WHOLE layer by 2-opt (a stretch of the tour reversed, each feature in it
  printed from its other end, kept when the travel falls) and every feature's entry re-picked along the new order;
  the improved tour is used only when its real travel is shorter.  Work-capped (TWO_OPT_EVALS), not time-capped, so
  the same layer always gives the same tour.  The layer start stays the plan's corner (every feature keeps a full
  layer time to dry; *chain* is the opt-in that starts where the last layer ended).
* ``chain`` — as ``nearest``, but each layer starts where the last one ended (no trip back to the corner): the least
  travel, but the feature printed last on a layer is printed first on the next — two drops back to back with no
  drying time between them, while others wait two layer times.  Opt-in.

`layer_entities` returns the layer's entities in print order (with the reversed / rotated vertex lists) and the
travel; `plan_travel` sums the travel over a plan.  The geometry is never changed — only the order and the start
point of paths.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

ORDERS = ("nearest", "rows", "chain")
#: layers with more features than this keep the row order (the greedy tour is O(n²)) [ASSUMED] (ours)
NEAREST_MAX = 3000
#: closed paths with more vertices than this are tried at this many evenly spaced vertices [ASSUMED] (ours)
CLOSED_CANDIDATES = 64
#: distances within this many mm count as a tie (then lower y, then lower x) [ASSUMED] (ours)
TIE_MM = 1e-9
#: v1.3: the whole-layer 2-opt stops after this many move evaluations (deterministic work cap, not a clock) [ASSUMED]
TWO_OPT_EVALS = 2_000_000
#: … and after this many passes over the tour [ASSUMED]
TWO_OPT_PASSES = 30
#: a 2-opt move is taken only when it saves more than this (mm) [ASSUMED]
TWO_OPT_EPS_MM = 1e-6


@dataclass
class Entity:
    """One AutoCAD entity in print order: an Arc (kind 'arc') or an LWPOLYLINE (kind 'path')."""
    kind: str
    layer_name: str
    start: tuple
    end: tuple
    # arc
    cx: float = 0.0
    cy: float = 0.0
    r: float = 0.0
    a0: float = 0.0
    a1: float = 0.0
    col: object = None
    # path
    vertices: Optional[list] = None
    bulges: Optional[list] = None
    closed: bool = False
    path: object = None
    variant: str = "as drawn"


def reversed_path(vertices: list, bulges: list) -> tuple[list, list]:
    """An open polyline printed from its other end: vertices reversed, every segment's bulge negated."""
    n = len(vertices)
    v = list(reversed(vertices))
    b = [-float(bulges[n - 2 - j]) for j in range(n - 1)] + [0.0]
    return v, b


def rotated_path(vertices: list, bulges: list, m: int) -> tuple[list, list]:
    """A closed polyline started at vertex m (segment i still runs from vertex i to i+1 with bulge i)."""
    return list(vertices[m:]) + list(vertices[:m]), list(bulges[m:]) + list(bulges[:m])


def _arc_entities(plan, k: int, band, a0: float, a1: float) -> list[Entity]:
    from .emit import arc_radius_mm
    out = []
    for c in plan.columns:
        xy = c.center_at(k)
        if xy is None:
            continue
        r = arc_radius_mm(plan, c, band, k)           # v1.6 (work-package): the column's ArcR on layer k
        s = (xy[0] + r * math.cos(a0), xy[1] + r * math.sin(a0))
        e = (xy[0] + r * math.cos(a1), xy[1] + r * math.sin(a1))
        for _ in range(max(0, 1 + int(c.extra_drops.get(k, 0)))):
            out.append(Entity("arc", c.layer_name, s, e, cx=xy[0], cy=xy[1], r=r, a0=a0, a1=a1, col=c))
    return out


def _path_entity(pf) -> Entity:
    v = [tuple(map(float, q)) for q in pf.vertices]
    return Entity("path", pf.layer_name, v[0], v[0] if pf.closed else v[-1], vertices=v, bulges=list(pf.bulges),
                  closed=bool(pf.closed), path=pf)


def _rows(plan, k: int, band, a0: float, a1: float, paths: list) -> list[Entity]:
    """v0.1–v0.6 order: pillars boustrophedon, then the paths as drawn."""
    from .emit import boustrophedon_order
    arcs = _arc_entities(plan, k, band, a0, a1)
    row_bin = max(plan.profile.droplet_mm * 3, 0.05)
    # boustrophedon over columns; a column's extra drops stay together
    groups: dict = {}
    for e in arcs:
        groups.setdefault(id(e.col), []).append(e)
    items = [(g[0].cx, g[0].cy, g) for g in groups.values()]
    out = []
    for g in boustrophedon_order(items, row_bin):
        out += g
    return out + [_path_entity(pf) for pf in paths]


def _travel(ents: list[Entity], pos: tuple) -> tuple[float, tuple]:
    t = 0.0
    for e in ents:
        t += math.hypot(e.start[0] - pos[0], e.start[1] - pos[1])
        pos = e.end
    return t, pos


def _candidates(e: Entity) -> list[tuple[tuple, tuple, str, int]]:
    """(entry, exit, variant, index) choices for printing entity e."""
    if e.kind == "arc":
        return [(e.start, e.end, "as drawn", 0)]
    v = e.vertices
    if not e.closed:
        if len(v) < 2 or v[0] == v[-1]:
            return [(v[0], v[-1], "as drawn", 0)]
        return [(v[0], v[-1], "as drawn", 0), (v[-1], v[0], "reversed", 0)]
    n = len(v)
    idx = range(n) if n <= CLOSED_CANDIDATES else sorted({int(round(i * n / CLOSED_CANDIDATES)) % n
                                                         for i in range(CLOSED_CANDIDATES)} | {0})
    return [(v[m], v[m], "as drawn" if m == 0 else f"rotated to vertex {m}", m) for m in idx]


def _apply(e: Entity, variant: str, m: int) -> Entity:
    if e.kind == "arc" or variant == "as drawn":
        return e
    if variant == "reversed":
        v, b = reversed_path(e.vertices, e.bulges)
        return Entity("path", e.layer_name, v[0], v[-1], vertices=v, bulges=b, closed=False, path=e.path,
                      variant="reversed")
    v, b = rotated_path(e.vertices, e.bulges, m)
    return Entity("path", e.layer_name, v[0], v[0], vertices=v, bulges=b, closed=True, path=e.path, variant=variant)


def _nearest(ents: list[Entity], start: tuple, with_picks: bool = False):
    """Greedy nearest-neighbour tour from `start` (ties: lower y, then lower x); with `with_picks` also the
    [(entity index, variant, vertex)] choices (to replay the tour on an identical layer)."""
    cand = []
    for i, e in enumerate(ents):
        for (a, b, var, m) in _candidates(e):
            cand.append((i, a[0], a[1], b[0], b[1], var, m))
    owner = np.array([c[0] for c in cand], dtype=np.int64)
    ax = np.array([c[1] for c in cand]); ay = np.array([c[2] for c in cand])
    alive = np.ones(len(cand), dtype=bool)
    pos = start
    out: list[Entity] = []
    picks: list = []
    # candidates of the same entity, for removal
    by_owner: dict = {}
    for j, o in enumerate(owner.tolist()):
        by_owner.setdefault(o, []).append(j)
    for _ in range(len(ents)):
        d = np.hypot(ax - pos[0], ay - pos[1])
        d[~alive] = np.inf
        dmin = float(d.min())
        tie = np.flatnonzero(d <= dmin + TIE_MM)
        if len(tie) > 1:
            j = int(tie[np.lexsort((ax[tie], ay[tie]))[0]])
        else:
            j = int(tie[0])
        i, _, _, bx, by, var, m = cand[j]
        out.append(_apply(ents[i], var, m))
        picks.append((i, var, m))
        alive[by_owner[i]] = False
        pos = (bx, by)
    return (out, picks) if with_picks else out


def _two_opt(entry: np.ndarray, exit_: np.ndarray, pos: tuple) -> np.ndarray:
    """v1.3 (item 7): the visiting order of n features (each from `entry` to `exit_`, either way round) improved by
    2-opt from the head at `pos`, as an open tour.  Reversing the stretch i..j prints it backwards and each feature
    in it from its other end, so only the two joining hops change:
    Δ = |prev − exit_j| + |entry_i − next| − |prev − entry_i| − |exit_j − next|.  Returns the order (indices) with
    a flip flag per position encoded as the sign (index + 1, negative = flipped).  The first feature stays first
    (the one nearest the plan's corner: every layer starts there)."""
    n = len(entry)
    order = np.arange(n)
    flip = np.zeros(n, dtype=bool)
    if n < 3:
        return np.where(flip, -(order + 1), order + 1)
    evals = 0
    per_pass = n * (n + 1) // 2
    for _ in range(TWO_OPT_PASSES):
        if evals + per_pass > TWO_OPT_EVALS and evals > 0:
            break
        ent = np.where(flip[:, None], exit_[order], entry[order])     # where each position is entered …
        ext = np.where(flip[:, None], entry[order], exit_[order])     # … and left
        improved = False
        i = 1                                          # position 0 (nearest the corner) stays first
        while i < n - 1:
            prev = ext[i - 1]
            js = np.arange(i + 1, n)
            ej = ext[js]                                               # the stretch's last exit, for every j
            nxt = np.vstack([ent[js[:-1] + 1], ext[-1:]]) if len(js) > 1 else ext[-1:]
            has_next = js < n - 1
            d_old = np.hypot(*(ent[i] - prev)) + np.where(has_next, np.hypot(*(ej - nxt).T), 0.0)
            d_new = np.hypot(*(ej - prev).T) + np.where(has_next, np.hypot(*(ent[i] - nxt).T), 0.0)
            delta = d_new - d_old
            evals += len(js)
            k = int(np.argmin(delta))
            if delta[k] < -TWO_OPT_EPS_MM:
                j = int(js[k])
                order[i:j + 1] = order[i:j + 1][::-1].copy()
                flip[i:j + 1] = ~flip[i:j + 1][::-1]
                ent = np.where(flip[:, None], exit_[order], entry[order])
                ext = np.where(flip[:, None], entry[order], exit_[order])
                improved = True
            i += 1
        if not improved:
            break
    return np.where(flip, -(order + 1), order + 1)


def _improve_tour(ents: list[Entity], picks: list, start: tuple):
    """v1.3 (item 7): the greedy tour (`ents` = the base entities, `picks` = the greedy's (index, variant, vertex)
    in visiting order) improved over the whole layer: 2-opt on the visiting order, then every feature's entry
    re-picked along the new order (a closed path from its vertex nearest the head, an open path from its nearer end).
    Returns (entities, picks) in the new order — the caller keeps it only when its travel is shorter."""
    chosen = [_apply(ents[i], var, m) for (i, var, m) in picks]
    entry = np.array([e.start for e in chosen], dtype=float)
    exit_ = np.array([e.end for e in chosen], dtype=float)
    enc = _two_opt(entry, exit_, start)
    seq = [picks[abs(int(v)) - 1][0] for v in enc]
    out, new_picks = [], []
    pos = start
    for i in seq:
        best = None
        for (a, b, var, m) in _candidates(ents[i]):
            d = math.hypot(a[0] - pos[0], a[1] - pos[1])
            if best is None or d < best[0] - TIE_MM:
                best = (d, b, var, m)
        _, b, var, m = best
        out.append(_apply(ents[i], var, m))
        new_picks.append((i, var, m))
        pos = b
    return out, new_picks


def plan_start(plan) -> tuple:
    """The lower-left corner of everything the plan prints (every layer's tour starts nearest it)."""
    xs, ys = [], []
    for c in plan.columns:
        for (_, x, y) in c.centers:
            xs.append(x); ys.append(y)
    for pf in plan.paths:
        for (x, y) in pf.vertices:
            xs.append(x); ys.append(y)
    return (min(xs), min(ys)) if xs else (0.0, 0.0)


def _signature(flat: list[Entity]) -> bytes:
    """Exact geometry of a layer's entities (rounded to 1 nm) as bytes — the tour cache key."""
    h = hashlib.blake2b(digest_size=20)
    for e in flat:
        if e.kind == "arc":
            h.update(b"A" + np.round(np.array([e.cx, e.cy, e.r], dtype=float), 6).tobytes())
        else:
            h.update(b"C" if e.closed else b"O")
            h.update(np.round(np.asarray(e.vertices, dtype=float), 6).tobytes())
            h.update(np.round(np.asarray(e.bulges, dtype=float), 9).tobytes())
    return h.digest()


def tour_cache(plan) -> dict:
    """The plan's own tour cache (shared by the emitter, the DXF export and the travel estimate; keys are exact
    geometry, so a changed plan never reuses a stale tour)."""
    c = plan.__dict__.get("_tour_cache")
    if c is None:
        c = {}
        plan.__dict__["_tour_cache"] = c
    return c


def layer_entities(plan, k: int, band=None, *, order: Optional[str] = None, paths=None,
                   start: Optional[tuple] = None, pos: Optional[tuple] = None,
                   cache: Optional[dict] = None) -> tuple[list[Entity], float, tuple]:
    """(entities of layer k in print order, travel to and between them from `pos`, the head position after).
    `paths` = the plan's paths on this layer (computed when None); `start` = the corner the nearest tour starts from
    (plan_start when None); `pos` = where the head is (the start when None)."""
    order = order or getattr(plan, "order", "rows") or "rows"
    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS} (got {order!r})")
    p = plan.profile
    a0 = (k * math.radians(p.arc_rotation_deg)) % (2 * math.pi)
    a1 = a0 + math.radians(p.arc_sweep_deg)
    if paths is None:
        paths = [pf for pf in plan.paths if pf.k == k]
    start = plan_start(plan) if start is None else start
    pos = start if pos is None else pos
    if order == "chain":
        start = pos
    rows = _rows(plan, k, band, a0, a1, paths)
    if order == "rows" or len(rows) < 2 or len(rows) > NEAREST_MAX:
        t, end = _travel(rows, pos)
        return rows, t, end
    flat = _arc_entities(plan, k, band, a0, a1) + [_path_entity(pf) for pf in paths]
    key = None
    if cache is not None:
        # the same entities (arcs: centre + radius; paths: open / closed, every vertex and bulge), the same arc
        # rotation phase and the same start → the same tour
        key = (round(a0, 9), _signature(flat), round(start[0], 6), round(start[1], 6))
        hit = cache.get(key)
        if hit is not None:
            near = [_apply(flat[i], var, m) for (i, var, m) in hit]
        else:
            near = None
    else:
        near = None
    if near is None:
        near, picks = _nearest(flat, start, with_picks=True)
        if len(flat) >= 3:                              # v1.3 (item 7): the whole-layer improvement
            better, bpicks = _improve_tour(flat, picks, start)
            if _travel(better, start)[0] < _travel(near, start)[0] - TWO_OPT_EPS_MM:
                near, picks = better, bpicks
        if key is not None:
            if len(cache) > 4096:
                cache.clear()
            cache[key] = picks
    t_rows, end_rows = _travel(rows, pos)
    t_near, end_near = _travel(near, pos)
    if t_near < t_rows - 1e-9:
        return near, t_near, end_near
    return rows, t_rows, end_rows


def plan_travel(plan, *, order: Optional[str] = None, band=None) -> dict:
    """Travel of the whole plan (mm, from the plan's start corner, layer by layer, × copy passes) in `order`."""
    order = order or getattr(plan, "order", "rows") or "rows"
    k0 = band.k_start if band else 0
    k1 = band.k_end if band else plan.n_layers
    by_k: dict = {}
    for pf in plan.paths:
        by_k.setdefault(pf.k, []).append(pf)
    start = plan_start(plan)
    pos = start
    total = 0.0
    n = 0
    cache = tour_cache(plan)
    for k in range(k0, k1):
        ents, t, pos = layer_entities(plan, k, band, order=order, paths=by_k.get(k, []), start=start, pos=pos,
                                      cache=cache)
        total += t
        n += len(ents)
    passes = max(1, int(plan.passes))
    v = float(getattr(plan.profile, "rapid_speed_mm_s", 0) or 0)
    tr = total * passes
    return {"order": order, "travel_mm": round(tr, 3), "features": n * passes, "rapid_speed_mm_s": v,
            "travel_s": round(tr / v, 2) if v > 0 else None}
