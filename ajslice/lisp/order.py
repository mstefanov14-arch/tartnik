"""
ajslice.lisp.order — the order the head visits a layer's features (v0.7).

Builds are ordered for build speed (pillars near each other, and similar layer heights near each other, to limit
tool-path time).  The NMC coupon's PRG moved the head 1,568 mm between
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
  v1.3 (the print path is optimized over the whole layer of the STL): the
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

Alternate starts (`BuildPlan.alternate_starts`, off by default; `[VERIFY by a print]`): a wall printed from the same
end on every layer builds up at its ends.  With the switch on, every path keeps its geometry but changes its start
from one layer to the next.  The *natural* start of each path on layer k is the one the layer's own order gives it
with the switch off, the head at the plan's corner (rows: as drawn; nearest and chain: the nearest tour from the
corner, as `nearest` prints the layer).  On even layers (k = 0, 2, …) every path starts there; on odd layers an open
path starts from its other end (`reversed_path`) and a closed path from the vertex half its length round from its
natural seam (`opposite_vertex`, lengths along the path, bulges counted).  A layer with the same geometry as the one
below has the same natural starts, so its walls start at alternate ends and its loops at opposite seams.  Those
entries are then fixed and the order only arranges the features: the greedy tour has one choice per feature, the
whole-layer improvement reverses stretches of the visiting order without turning any feature round
(`_two_opt_fixed`), and the shortest of that tour, the natural visiting order and the row order (from where the head
is) is printed.  Pillar Arcs already start at k · arc rotation and are unchanged.  Copy passes are drawn out, one
pass after another (`drawn_passes`), so that each pass can start from the other end; the layer number that decides
even or odd then counts every printed layer (`seq_k`).

Lead-in (`BuildPlan.lead_in`, off by default; `[VERIFY by a print]`): one AutoCAD entity is one PRG feature and the
shutter is open over all of it, so a lead-in can only lie on the drawn path.  A closed path is drawn from a point
LEAD_IN_DEPOSITS deposit sizes before its seam, along its own path to the seam, then once round: the shutter opens
there, not at the seam where it closes, and that stretch is printed twice (nothing outside the path).  An open path
gets none: the only form on its own path runs back over its end and prints that end twice, where the ends already
build up.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..assumptions import Assumption, register

ORDERS =("nearest", "rows", "chain")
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
#: lead-in on a closed path, in deposit sizes (`model.deposit_um`: the arc diameter unless the bead-width switch is
#: on) [ASSUMED] (ours; no print has measured the start of a stroke) [VERIFY by a print]
LEAD_IN_DEPOSITS = 2.0
#: a closed path gets a lead-in only when the lead-in is at most this share of its length [ASSUMED] (ours)
LEAD_IN_MAX_SHARE = 0.25

register(Assumption(
    "LEAD_IN_DEPOSITS", __name__, lambda: LEAD_IN_DEPOSITS, "× deposit size",
    "how far before its seam a closed path starts when the lead-in is on (that stretch prints twice); off by default",
    "ours [ASSUMED]: no print has measured the start of a stroke [VERIFY by a print]",
    "a ring coupon printed with and without the lead-in"))
register(Assumption(
    "LEAD_IN_MAX_SHARE", __name__, lambda: LEAD_IN_MAX_SHARE, "share of the path",
    "the longest lead-in as a share of its closed path's length; a shorter path gets no lead-in",
    "ours [ASSUMED]", ""))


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
    # alternate starts / lead-in: class defaults, not fields (an entity of the switch-off order is built as before), set
    # on an instance only when a switch is on — `fixed`: the entry is decided (printed as it stands; the tour only
    # places it); `lead_in_mm`: the length printed twice before the seam (mm; 0 = none)
    fixed = False
    lead_in_mm = 0.0


def reversed_path(vertices: list, bulges: list) -> tuple[list, list]:
    """An open polyline printed from its other end: vertices reversed, every segment's bulge negated."""
    n = len(vertices)
    v = list(reversed(vertices))
    b = [-float(bulges[n - 2 - j]) for j in range(n - 1)] + [0.0]
    return v, b


def rotated_path(vertices: list, bulges: list, m: int) -> tuple[list, list]:
    """A closed polyline started at vertex m (segment i still runs from vertex i to i+1 with bulge i)."""
    return list(vertices[m:]) + list(vertices[:m]), list(bulges[m:]) + list(bulges[:m])


def _seg_len(p, q, b) -> float:
    """Length of one polyline segment p → q with bulge b (an arc when b ≠ 0), mm."""
    c = math.hypot(q[0] - p[0], q[1] - p[1])
    b = float(b)
    if abs(b) < 1e-12 or c == 0.0:
        return c
    th = 4.0 * math.atan(abs(b))
    return c * (th / 2.0) / math.sin(th / 2.0)


def _loop_lengths(vertices: list, bulges: list) -> list[float]:
    """The segment lengths of a closed polyline (segment i from vertex i to i + 1, the last one back to vertex 0)."""
    n = len(vertices)
    return [_seg_len(vertices[i], vertices[(i + 1) % n], bulges[i]) for i in range(n)]


def opposite_vertex(vertices: list, bulges: list, m: int) -> int:
    """Alternate starts: the vertex of a closed polyline half its length round from vertex m (lengths along the path,
    bulges counted; the nearest vertex to that point, ties to the first one after m).  m itself when the path has no
    length or fewer than two vertices."""
    n = len(vertices)
    if n < 2:
        return m
    lens = _loop_lengths(vertices, bulges)
    total = float(sum(lens))
    if not total > 0.0:
        return m
    at = [0.0] * n
    for i in range(1, n):
        at[i] = at[i - 1] + lens[i - 1]
    target = (at[m] + total / 2.0) % total
    best, bd = m, math.inf
    for t in range(1, n):
        j = (m + t) % n
        d = abs(at[j] - target)
        d = min(d, total - d)
        if d < bd - TIE_MM:
            best, bd = j, d
    return best


def lead_in_entity(e: "Entity", length_mm: float) -> "Entity":
    """Lead-in: closed path `e` (started at its seam, vertex 0) drawn as one open polyline from the point `length_mm`
    before the seam along its own path, to the seam, then once round to the seam — every point on the drawn path,
    that stretch printed twice, still one entity.  `e` unchanged when it is not closed, has fewer than two vertices,
    or the lead-in would be more than LEAD_IN_MAX_SHARE of its length."""
    if e.kind != "path" or not e.closed or not length_mm > 0.0:
        return e
    v, b = list(e.vertices), [float(x) for x in e.bulges]
    n = len(v)
    if n < 2:
        return e
    lens = _loop_lengths(v, b)
    total = float(sum(lens))
    if not total > 0.0 or length_mm > LEAD_IN_MAX_SHARE * total:
        return e
    rem, s = float(length_mm), n - 1
    while rem > lens[s]:                                # back from the seam, segment by segment
        rem -= lens[s]
        s -= 1
    t = 1.0 - rem / lens[s]                             # the start on segment s, `rem` before its end
    if t <= 0.0:
        sp, sb = tuple(v[s]), b[s]
    else:
        from ..generators import _seg_point
        sp = tuple(_seg_point(v[s], v[(s + 1) % n], b[s], t))
        sb = math.tan(math.atan(b[s]) * (1.0 - t)) if abs(b[s]) > 1e-12 else 0.0
    verts = [sp] + [v[j] for j in range(s + 1, n)] + v + [v[0]]
    bul = [sb] + [b[j] for j in range(s + 1, n)] + b + [0.0]
    q = Entity("path", e.layer_name, verts[0], verts[-1], vertices=verts, bulges=bul, closed=False, path=e.path,
               variant=e.variant + ", lead-in")
    q.fixed, q.lead_in_mm = e.fixed, float(length_mm)
    return q


def drawn_passes(plan) -> bool:
    """Alternate starts with copy passes: the passes are drawn out one after another (no AutoCAD copy), so that each
    pass can start its paths from the other end — the same features in the same order."""
    return bool(getattr(plan, "alternate_starts", False)) and max(1, int(getattr(plan, "passes", 1) or 1)) > 1


def seq_layer(k: int, k0: int, k1: int, passes: int, r: int) -> int:
    """The number of layer k of pass r (0-based) among every layer printed, for a file of layers k0..k1−1 drawn out
    `passes` times (the files before it printed k0 layers `passes` times each)."""
    return k0 * passes + r * (k1 - k0) + (k - k0)


def _arc_entities(plan, k: int, band, a0: float, a1: float) -> list[Entity]:
    from .emit import arc_radius_mm
    out = []
    for c in plan.columns:
        xy = c.center_at(k)
        if xy is None:
            continue
        r = arc_radius_mm(plan, c, band, k)           # v1.6: the column's ArcR on layer k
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
    if e.kind == "arc" or e.fixed:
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
    """v1.3: the visiting order of n features (each from `entry` to `exit_`, either way round) improved by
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
    """v1.3: the greedy tour (`ents` = the base entities, `picks` = the greedy's (index, variant, vertex)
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


def _two_opt_fixed(entry: np.ndarray, exit_: np.ndarray) -> np.ndarray:
    """Alternate starts: the visiting order of n features whose entries are fixed (each printed from `entry` to
    `exit_`, never turned round) improved by 2-opt as an open tour.  Reversing the stretch i..j visits it backwards
    with every feature still printed its own way, so the hops inside the stretch change too:
    Δ = |X[i−1] − E[j]| − |X[i−1] − E[i]| + Σ_{p=i}^{j−1} (|X[p+1] − E[p]| − |X[p] − E[p+1]|)
        + |X[i] − E[j+1]| − |X[j] − E[j+1]|   (the last two only when j is not the end),
    the sums from running totals.  The first feature stays first; the same work caps as `_two_opt`.  Returns the
    order (indices)."""
    n = len(entry)
    order = np.arange(n)
    if n < 3:
        return order
    evals = 0
    per_pass = n * (n + 1) // 2

    def sums(o):
        E, X = entry[o], exit_[o]
        fw = np.hypot(*(X[:-1] - E[1:]).T)                              # p → p+1 as visited
        bw = np.hypot(*(X[1:] - E[:-1]).T)                              # p+1 → p (the stretch reversed)
        return E, X, np.concatenate([[0.0], np.cumsum(fw)]), np.concatenate([[0.0], np.cumsum(bw)])

    for _ in range(TWO_OPT_PASSES):
        if evals + per_pass > TWO_OPT_EVALS and evals > 0:
            break
        E, X, SF, SB = sums(order)
        improved = False
        i = 1
        while i < n - 1:
            js = np.arange(i + 1, n)
            prev = X[i - 1]
            d = (np.hypot(*(E[js] - prev).T) - math.hypot(*(E[i] - prev)) + (SB[js] - SB[i]) - (SF[js] - SF[i]))
            jn = np.minimum(js + 1, n - 1)
            d = d + np.where(js < n - 1, np.hypot(*(X[i] - E[jn]).T) - np.hypot(*(X[js] - E[jn]).T), 0.0)
            evals += len(js)
            kk = int(np.argmin(d))
            if d[kk] < -TWO_OPT_EPS_MM:
                j = int(js[kk])
                order[i:j + 1] = order[i:j + 1][::-1].copy()
                E, X, SF, SB = sums(order)
                improved = True
            i += 1
        if not improved:
            break
    return order


def _fixed_tour(fl: list[Entity], ts: tuple, cache: Optional[dict], a0: float) -> list[Entity]:
    """Alternate starts: the nearest tour from `ts` over entities whose entries are fixed, improved by
    `_two_opt_fixed` (kept only when shorter); cached by the fixed geometry (its own keys)."""
    key = None
    if cache is not None:
        key = ("fixed", round(a0, 9), _signature(fl), round(ts[0], 6), round(ts[1], 6))
        seq = cache.get(key)
        if seq is not None:
            return [fl[i] for i in seq]
    near, picks = _nearest(fl, ts, with_picks=True)
    seq = [i for (i, _, _) in picks]
    if len(fl) >= 3:
        o = _two_opt_fixed(np.array([e.start for e in near], dtype=float), np.array([e.end for e in near], dtype=float))
        better = [near[j] for j in o]
        if _travel(better, ts)[0] < _travel(near, ts)[0] - TWO_OPT_EPS_MM:
            near, seq = better, [seq[j] for j in o]
    if key is not None:
        if len(cache) > 4096:
            cache.clear()
        cache[key] = seq
    return near


def _rows_index(plan, arcs: list[Entity]) -> list[int]:
    """The row order of a layer's arcs (as `_rows`: columns boustrophedon, a column's extra drops together), as
    indices into `arcs`."""
    from .emit import boustrophedon_order
    row_bin = max(plan.profile.droplet_mm * 3, 0.05)
    groups: dict = {}
    for i, e in enumerate(arcs):
        groups.setdefault(id(e.col), []).append(i)
    items = [(arcs[g[0]].cx, arcs[g[0]].cy, g) for g in groups.values()]
    out: list[int] = []
    for g in boustrophedon_order(items, row_bin):
        out += g
    return out


def _natural_picks(flat: list[Entity], rows_idx: list[int], start: tuple, cache: Optional[dict],
                   a0: float) -> list[tuple]:
    """Alternate starts: the (index, variant, vertex) of every feature of the layer in the order `nearest` prints it
    with the switch off and the head at the corner `start` — the nearest tour (the same computation and cache entry
    as `layer_entities`), or the row order when that is not longer."""
    key, picks = None, None
    if cache is not None:
        key = (round(a0, 9), _signature(flat), round(start[0], 6), round(start[1], 6))
        picks = cache.get(key)
    if picks is None:
        near, picks = _nearest(flat, start, with_picks=True)
        if len(flat) >= 3:
            better, bpicks = _improve_tour(flat, picks, start)
            if _travel(better, start)[0] < _travel(near, start)[0] - TWO_OPT_EPS_MM:
                picks = bpicks
        if key is not None:
            if len(cache) > 4096:
                cache.clear()
            cache[key] = picks
    near = [_apply(flat[i], var, m) for (i, var, m) in picks]
    rows = [flat[i] for i in rows_idx]
    if _travel(near, start)[0] < _travel(rows, start)[0] - 1e-9:
        return list(picks)
    return [(i, "as drawn", 0) for i in rows_idx]


def _other_start(e: Entity, var: str, m: int) -> tuple[str, int]:
    """The start an odd layer gives a path whose even-layer start is (var, m): the other end of an open path, the
    vertex half its length round of a closed one."""
    if not e.closed:
        if len(e.vertices) < 2:
            return var, m
        return ("as drawn", 0) if var == "reversed" else ("reversed", 0)
    mo = opposite_vertex(e.vertices, e.bulges, m)
    return ("as drawn", 0) if mo == 0 else (f"rotated to vertex {mo}", mo)


def _alternated(plan, k: int, band, order: str, paths: list, start: tuple, pos: tuple, cache: Optional[dict],
                seq_k: int) -> list[Entity]:
    """Layer k in print order with alternate starts (module notes): the natural starts on an even `seq_k`, the other
    ends / opposite seams on an odd one; the order then arranges the fixed features."""
    p = plan.profile
    a0 = (k * math.radians(p.arc_rotation_deg)) % (2 * math.pi)
    a1 = a0 + math.radians(p.arc_sweep_deg)
    arcs = _arc_entities(plan, k, band, a0, a1)
    flat = arcs + [_path_entity(pf) for pf in paths]
    rows_idx = _rows_index(plan, arcs) + list(range(len(arcs), len(flat)))
    tour = order != "rows" and 2 <= len(flat) <= NEAREST_MAX
    natural = _natural_picks(flat, rows_idx, start, cache, a0) if tour else [(i, "as drawn", 0) for i in rows_idx]
    pick = {i: (var, m) for (i, var, m) in natural}
    odd = int(seq_k) % 2 == 1
    fl: list[Entity] = []
    for i, e in enumerate(flat):
        if e.kind == "arc":
            fl.append(e)
            continue
        var, m = pick[i]
        if odd:
            var, m = _other_start(e, var, m)
        q = _apply(e, var, m)
        f = Entity(q.kind, q.layer_name, q.start, q.end, vertices=q.vertices, bulges=q.bulges, closed=q.closed,
                   path=q.path, variant=q.variant)
        f.fixed = True
        fl.append(f)
    rows_seq = [fl[i] for i in rows_idx]
    if not tour:
        return rows_seq
    best = _fixed_tour(fl, pos if order == "chain" else start, cache, a0)
    tb = _travel(best, pos)[0]
    for cand in ([fl[i] for (i, _, _) in natural], rows_seq):
        tc = _travel(cand, pos)[0]
        if tc < tb - 1e-9:
            best, tb = cand, tc
    return best


def _layer_entities_starts(plan, k: int, band, *, order: Optional[str], paths, start: Optional[tuple],
                           pos: Optional[tuple], cache: Optional[dict], alt: bool, lead: bool,
                           seq_k: int) -> tuple[list[Entity], float, tuple]:
    """`layer_entities` with alternate starts and / or the lead-in on (module notes)."""
    order = order or getattr(plan, "order", "rows") or "rows"
    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS} (got {order!r})")
    if paths is None:
        paths = [pf for pf in plan.paths if pf.k == k]
    start = plan_start(plan) if start is None else start
    pos = start if pos is None else pos
    if alt:
        ents = _alternated(plan, k, band, order, paths, start, pos, cache, seq_k)
    else:
        ents, _, _ = layer_entities(plan, k, band, order=order, paths=paths, start=start, pos=pos, cache=cache,
                                    alternate=False, lead_in=False)
    if lead:
        from ..model import deposit_mm
        L = LEAD_IN_DEPOSITS * deposit_mm(plan.profile)
        ents = [lead_in_entity(e, L) for e in ents]
    t, end = _travel(ents, pos)
    return ents, t, end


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
                   cache: Optional[dict] = None, alternate: Optional[bool] = None, lead_in: Optional[bool] = None,
                   seq_k: Optional[int] = None) -> tuple[list[Entity], float, tuple]:
    """(entities of layer k in print order, travel to and between them from `pos`, the head position after).
    `paths` = the plan's paths on this layer (computed when None); `start` = the corner the nearest tour starts from
    (plan_start when None); `pos` = where the head is (the start when None).  `alternate` / `lead_in` (None = the
    plan's `alternate_starts` / `lead_in`, both off by default; module notes); `seq_k` = the layer's number among
    the layers printed, whose even / odd decides the starts (k when None; copy passes drawn out count every pass)."""
    alt = bool(getattr(plan, "alternate_starts", False)) if alternate is None else bool(alternate)
    lead = bool(getattr(plan, "lead_in", False)) if lead_in is None else bool(lead_in)
    if alt or lead:
        return _layer_entities_starts(plan, k, band, order=order, paths=paths, start=start, pos=pos, cache=cache,
                                      alt=alt, lead=lead, seq_k=k if seq_k is None else int(seq_k))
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
        if len(flat) >= 3:                              # v1.3: the whole-layer improvement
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
    if drawn_passes(plan) or getattr(plan, "lead_in", False):
        return _plan_travel_starts(plan, order, band, k0, k1, by_k, start, cache)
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


def _plan_travel_starts(plan, order: str, band, k0: int, k1: int, by_k: dict, start: tuple, cache: dict) -> dict:
    """`plan_travel` with copy passes drawn out (alternate starts) and / or the lead-in: every pass walked when the
    passes are drawn out (the head carried from one to the next); `lead_in_mm` = the length the lead-ins print twice
    (× copy passes), `lead_ins` = how many paths have one."""
    passes = max(1, int(plan.passes))
    reps = passes if drawn_passes(plan) else 1
    pos = start
    total, lead, n_lead, n = 0.0, 0.0, 0, 0
    for r in range(reps):
        for k in range(k0, k1):
            kw = {"seq_k": seq_layer(k, k0, k1, passes, r)} if reps > 1 else {}
            ents, t, pos = layer_entities(plan, k, band, order=order, paths=by_k.get(k, []), start=start, pos=pos,
                                          cache=cache, **kw)
            total += t
            n += len(ents)
            for e in ents:
                if e.lead_in_mm > 0.0:
                    lead += e.lead_in_mm
                    n_lead += 1
    copies = passes // reps
    v = float(getattr(plan.profile, "rapid_speed_mm_s", 0) or 0)
    tr = total * copies
    out = {"order": order, "travel_mm": round(tr, 3), "features": n * copies, "rapid_speed_mm_s": v,
           "travel_s": round(tr / v, 2) if v > 0 else None}
    if getattr(plan, "lead_in", False):
        out.update(lead_in_mm=round(lead * copies, 6), lead_ins=n_lead * copies)
    return out
