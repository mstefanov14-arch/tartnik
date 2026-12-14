"""
ajslice.gui.viewdata — the data layer of the workspace views (v0.8).  Qt-free: numpy, shapely and the
existing preview / order modules only, so every number the views show can be tested without a display.

Nothing here computes a slicer result.  It re-arranges what the plan already holds into display geometry, using the
same functions the Streamlit views use:

* the 2D layer view's content is `preview.frames.LayerSweep`'s (its flag index, per-layer features, dropped contours,
  flag positions and layer verdicts — the matplotlib frame of exactly this picture), with the bulges expanded by
  `frames.path_polyline` and pillar Arcs as the 350° rings of `preview.buildup.ring_points`;
* the explanation overlays are `explain(k)["ex"]` (`H.explain_for`): layer k − 1's section, the reach limit = that
  section grown by `allowed_step_um` (as `preview.explain_view.explain_png` draws it) and the numbered spots;
* the print order is `lisp.order.layer_entities(plan, k, order=plan.order)` with the head position carried from
  layer k − 1, exactly as `lisp.emit` / `lisp.dxf` walk the layers (the plan's own tour cache);
* the 3D build-up is `preview.buildup.build_buildup_data` (one float32 array ordered by layer) turned into GL line
  segments once; the view draws a prefix of that buffer up to layer k (no per-layer rebuild) and, on plans whose
  layers below k hold more than `GL_MAX_VERTICES`, every s-th layer (the Streamlit `pick_stride` idea) — said in the
  caption.

Units: plans are mm; everything here is µm (what the user reads).
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np

from . import tokens as T

#: vertices the build-up draws for the layers below k before it thins to every s-th layer (display budget, ours;
#: a GL line vertex costs far less than a plotly one — the Streamlit view's budget is 150,000)
GL_MAX_VERTICES = 1_500_000
#: the same budget on a software OpenGL (Mesa llvmpipe / softpipe; the Windows package ships none): 1.2 M line
#: vertices took ~290 ms a frame on llvmpipe with 2 CPUs, 300,000 stay near the 100 ms scrub target (measured, ours)
SOFT_GL_MAX_VERTICES = 300_000
SOFT_RENDERERS = ("llvmpipe", "softpipe", "swrast", "software", "gdi generic")
#: the strides the build-up may thin to (one buffer per stride, built when first needed)
STRIDES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
#: segments of a pillar ring in the 2D view (display only; the build-up keeps buildup.RING_SEGMENTS)
RING_SEGMENTS_2D = 48
#: faces of the model view / the build-up ghost (display only; vertex clustering, every number from the full mesh)
MODEL_MAX_FACES = 300_000
GHOST_MAX_FACES = 30_000
#: Play: one layer every PLAY_STEP_S on plans up to PLAY_MAX_STEPS layers, a stride above (ours)
PLAY_STEP_S = 0.15
PLAY_MAX_STEPS = 400
#: layers kept in the per-layer geometry cache
LAYER_CACHE = 96

_RANK = {"ok": 0, "info": 0, "warn": 1, "fail": 2}


def code_words(codes: Sequence[str]) -> list[str]:
    """v1.6: a flag code in words ("SUPPORT" → "overhang"), as the Flags tab says it; unknown codes as they are."""
    try:
        from ..services.helpers import code_short
    except Exception:                                    # pragma: no cover
        return [str(c) for c in codes]
    return [code_short(str(c)) for c in codes]


# --------------------------------------------------------------------------- #
# small helpers (formatting, colours)
# --------------------------------------------------------------------------- #
def sev_str(v: Any) -> str:
    s = str(getattr(v, "value", v) or "ok").lower()
    return s if s in _RANK else "ok"


def ordinal(n: int) -> str:
    """v1.6: "1st", "2nd", "3rd", "4th", "11th", "22nd" — the stride notes say "every 3rd layer", never "3th"."""
    n = int(n)
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def fmt_num(v: float, nd: int = 1) -> str:
    """'1,234.5' — thousands separators, `nd` decimals, '−' for negatives (display)."""
    s = f"{float(v):,.{nd}f}"
    return s.replace("-", "−")


def fmt_um(v: float, nd: int = 1) -> str:
    return f"{fmt_num(v, nd)} µm"


def nd_for(span_um: float) -> int:
    """Decimals for a read-out on a part of this size (≤ 3 significant figures past the point, ours)."""
    s = abs(float(span_um))
    return 0 if s >= 5000 else 1 if s >= 50 else 2


def nice_step(span: float, target: int = 6) -> float:
    """A 1 / 2 / 5 × 10ⁿ step giving about `target` intervals over `span`."""
    span = max(float(span), 1e-9)
    raw = span / max(1, target)
    e = math.floor(math.log10(raw))
    for m in (1.0, 2.0, 5.0, 10.0):
        if m * 10 ** e >= raw:
            return m * 10 ** e
    return 10.0 ** (e + 1)


def mix(a: str, b: str, t: float) -> str:
    """Colour a → b by t (0 = a, 1 = b), '#RRGGBB'.  Used to derive shades from token colours (no new hex values)."""
    ra, ga, ba, _ = T.rgba(a)
    rb, gb, bb, _ = T.rgba(b)
    t = min(max(float(t), 0.0), 1.0)
    return "#%02X%02X%02X" % (round(ra + (rb - ra) * t), round(ga + (gb - ga) * t), round(ba + (bb - ba) * t))


def view_colors(theme: str) -> dict[str, str]:
    """The data colours of the views for a theme — token roles, plus shades mixed from them (ours)."""
    p = T.palette(theme)
    bg = p["viewport_bottom"]
    c = {k: p[k][:7] for k in ("ok", "warn", "fail", "info", "deposit", "deposit_low", "layer_current", "layer_below",
                               "dropped", "ghost", "mesh", "mesh_edge", "overhang", "travel", "plate", "grid_minor",
                               "grid_major", "axis_x", "axis_y", "axis_z", "measure", "text", "text_2", "text_muted",
                               "border", "border_strong", "surface_1", "surface_2", "surface_3", "accent",
                               "viewport_top", "viewport_bottom")}
    # path kinds when printable (frames.PATH_COLOR: wall White, outline Steel, fill (ours), frame Iron)
    c["wall"] = p["layer_current"][:7]
    c["outline"] = mix(p["layer_current"], p["deposit"], 0.45)
    c["fill"] = p["deposit"][:7]
    c["frame"] = p["deposit_low"][:7]
    # WARN / FAIL layers BELOW k in the build-up: darker than layer k's own colour (buildup.BELOW_COLOR idea)
    c["warn_below"] = mix(p["warn"], bg, 0.30)
    c["fail_below"] = mix(p["fail"], bg, 0.30)
    c["cal_box"] = p["info"][:7]
    # the reference pillar and wall beside the part: a colour of its own, apart from the status colours (ours)
    c["ref_set"] = mix(p["ghost"], p["accent_text"], 0.5)
    c["section"] = mix(p["layer_below"], bg, 0.35)
    c["status_track"] = p["border_strong"][:7]
    # v1.6: what prints outside the model — the optimizer heatmap's "added" warm, dim on the skin, full far out
    c["outside_high"] = p["axis_x"][:7]
    c["outside_low"] = mix(p["axis_x"], p["deposit"], 0.55)
    return c


# --------------------------------------------------------------------------- #
# per-layer 2D geometry
# --------------------------------------------------------------------------- #
@dataclass
class LayerGeom:
    """What layer k deposits, in µm, grouped by how it is drawn."""
    k: int
    arcs: dict = field(default_factory=dict)        # 'ok' | 'warn' | 'fail' → [ring polylines (n, 2)]
    discs: list = field(default_factory=list)       # (x, y, r, status) per printed pillar Arc: the disc it prints,
                                                    # r = `model.printed_arc_radius_for` (1.9; was ArcR)
    left_out: list = field(default_factory=list)    # rings of drops growth matching leaves out (not printed)
    extra: list = field(default_factory=list)       # (x, y, n) pillars printed n > 1 times on this layer
    paths: dict = field(default_factory=dict)       # 'wall' | 'outline' | 'fill' | 'frame' | 'warn' | 'fail' → [polylines]
    path_w: dict = field(default_factory=dict)      # the same keys → [bead width µm of each polyline in `paths`]: the
                                                    # bead at the stack height under it (`coverage.bead_layers`)
    section: list = field(default_factory=list)     # slice polygon rings of layer k (design cross-section)
    dropped: list = field(default_factory=list)     # [[exterior, *holes]] of the contours the min-trace filter removed
    ref: list = field(default_factory=list)         # the reference set on this layer: [pillar ring, wall line] (µm)
    ref_discs: list = field(default_factory=list)   # (x, y, printed radius) of the reference pillar's drop (µm)
    ref_wall_w: float = 0.0                         # the reference wall's bead width (µm)
    n_arcs: int = 0                                 # pillar centres on this layer
    n_drops: int = 0                                # Arcs printed (growth matching: extra drops count, left-out don't)
    n_paths: int = 0

    @property
    def n_dropped(self) -> int:
        return len(self.dropped)

    @property
    def has_deposits(self) -> bool:
        return bool(self.n_arcs or self.n_paths)

    def lines(self) -> list[np.ndarray]:
        """Every deposit polyline of the layer (any colour) — layer k − 1's dashed ghost."""
        out = [a for L in self.arcs.values() for a in L]
        out += [a for L in self.paths.values() for a in L]
        return out + list(self.left_out)


def _rings_um(poly: Any) -> list[np.ndarray]:
    out = []
    for ring in (getattr(poly, "exterior", None), *getattr(poly, "interiors", [])):
        if ring is None:
            continue
        xy = np.asarray(ring.coords, dtype=float)
        if len(xy) >= 2:
            out.append(xy * 1000.0)
    return out


def polys_of(geom: Any) -> list:
    """Polygons inside any shapely geometry (explain_view._polys)."""
    from ..preview.explain_view import _polys
    return _polys(geom)


def concat_nan(lines: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """x, y arrays of polylines joined by NaN breaks (for one QPainterPath, connect='finite')."""
    lines = [np.asarray(a, dtype=float) for a in lines if len(a) >= 2]
    if not lines:
        return np.zeros(0), np.zeros(0)
    n = sum(len(a) for a in lines) + len(lines) - 1
    out = np.full((n, 2), np.nan)
    i = 0
    for a in lines:
        out[i:i + len(a)] = a
        i += len(a) + 1
    return out[:, 0], out[:, 1]


def reference_info(plan) -> Optional[dict]:
    """The reference set a plan carries (`ajslice.refset`; the whole-plan file's, slot 1 on its layers) as the views
    draw it, in µm: its layers (k0, k1 exclusive), the pillar's centre and commanded Arc radius, the wall's two ends
    and its bead width at the set's layer count, the box around both at their printed size.  None without one."""
    rs = getattr(plan, "reference_set", None)
    if rs is None or not hasattr(rs, "file_range"):
        return None
    try:
        s, k0, k1 = rs.file_range(plan)
        x, y = rs.pillar_xy(s)
        w0, w1 = rs.wall_ends(s)
        r, rp, hw = rs.arc_r_mm(plan), rs.pillar_print_r_mm(plan), rs.wall_half_mm(plan)
    except Exception:                                    # pragma: no cover — a set the views cannot read: not drawn
        return None
    box = (min(x - rp, w0[0] - hw, w1[0] - hw), max(x + rp, w0[0] + hw, w1[0] + hw),
           min(y - rp, w0[1] - hw, w1[1] - hw), max(y + rp, w0[1] + hw, w1[1] + hw))
    return {"k0": int(k0), "k1": int(k1), "xy_um": (x * 1000.0, y * 1000.0), "r_um": r * 1000.0,
            "print_r_um": rp * 1000.0, "wall_um": [(w0[0] * 1000.0, w0[1] * 1000.0), (w1[0] * 1000.0, w1[1] * 1000.0)],
            "wall_w_um": 2.0 * hw * 1000.0, "box_um": tuple(v * 1000.0 for v in box)}


def square_union(bounds: tuple, box: tuple, margin_frac: float = 0.06) -> tuple:
    """A square window (x0, x1, y0, y1) that holds `bounds` and `box`, with `margin_frac` of its span around them;
    `bounds` itself when it already holds the box."""
    x0, x1, y0, y1 = bounds
    if box[0] >= x0 and box[1] <= x1 and box[2] >= y0 and box[3] <= y1:
        return tuple(bounds)
    ux0, ux1 = min(x0, box[0]), max(x1, box[1])
    uy0, uy1 = min(y0, box[2]), max(y1, box[3])
    span = max(ux1 - ux0, uy1 - uy0, 1e-3)
    half = span / 2.0 + span * float(margin_frac)
    cx, cy = (ux0 + ux1) / 2.0, (uy0 + uy1) / 2.0
    return (cx - half, cx + half, cy - half, cy + half)


# --------------------------------------------------------------------------- #
# the plan, as the views see it
# --------------------------------------------------------------------------- #
class PlanData:
    """One plan + its layer statuses, indexed for the views (built once per show_plan)."""

    def __init__(self, plan, statuses: Sequence = (), ranges: Sequence = (), *, mesh: Any = None,
                 explain: Optional[Callable[[int], Optional[dict]]] = None) -> None:
        from ..preview.frames import LayerSweep
        self.plan = plan
        self.profile = plan.profile
        self.n = int(plan.n_layers)
        self.dz_um = float(plan.profile.layer_height_um)
        self.mesh = mesh
        #: 1.9: the design's own mesh when `mesh` (the ghost) is another — the Echem tab's 3-D inset draws it
        self.part_mesh: Any = None
        self._explain_fn = explain
        self.statuses = list(statuses or ())
        self.ranges = list(ranges or ())
        # the matplotlib frame's own index: flags per feature, features per layer, dropped contours, flag positions
        self.sweep = LayerSweep(plan, layer_status=self.statuses, margin_frac=0.06)
        self._status_by_k = {int(getattr(s, "k")): s for s in self.statuses if getattr(s, "k", None) is not None}
        self.sev = ["ok"] * self.n
        self.codes: list[tuple] = [()] * self.n
        for k in range(self.n):
            s, c = self.sweep.layer_verdict(k)
            self.sev[k] = sev_str(s)
            self.codes[k] = tuple(c or ())
        x0, x1, y0, y1 = self.sweep.bounds
        self.bounds_um = (x0 * 1000.0, x1 * 1000.0, y0 * 1000.0, y1 * 1000.0)   # square window incl. 6 % margin
        # the reference pillar and wall beside the part (None without one): the window takes them in too
        self.ref = reference_info(plan)
        if self.ref is not None:
            self.bounds_um = square_union(self.bounds_um, self.ref["box_um"], 0.06)
        self.span_um = max(self.bounds_um[1] - self.bounds_um[0], 1e-3)
        self._geom: "OrderedDict[int, LayerGeom]" = OrderedDict()
        self._explain: dict[int, Optional[dict]] = {}
        self._explain_err: dict[int, str] = {}
        self._reach: dict[int, Any] = {}
        self._order_end: dict[int, tuple] = {}
        self._order: "OrderedDict[int, dict]" = OrderedDict()
        self._buildup: Optional[BuildupBuffers] = None
        self._paths_by_k_all: Optional[dict] = None

    # ------------------------------------------------------------------ status
    def clamp(self, k: int) -> int:
        return int(min(max(int(k), 0), max(self.n - 1, 0)))

    def status(self, k: int) -> Any:
        return self._status_by_k.get(int(k))

    def z_um(self, k: int) -> float:
        """z of layer k as the shell reports it: the layer status's z (slice plane), else k × layer height."""
        s = self._status_by_k.get(int(k))
        if s is not None and getattr(s, "z_mm", None) is not None:
            return float(s.z_mm) * 1000.0
        return self.sweep.z_um(int(k)) if self.n else 0.0

    def z_source(self) -> str:
        return "slice plane" if self.plan.layers else "layer number × layer height"

    def counts(self) -> dict[str, int]:
        out = {"ok": 0, "warn": 0, "fail": 0}
        for s in self.sev:
            out["ok" if s in ("ok", "info") else s] += 1
        return out

    def ranks(self) -> np.ndarray:
        """Per-layer rank (−1 = no status, 0 ok / info, 1 warn, 2 fail) — `frames.status_ranks`."""
        from ..preview.frames import status_ranks
        if self.statuses:
            r = status_ranks(self.statuses, self.n)
        else:
            r = np.array([_RANK[s] for s in self.sev], dtype=np.int8)
        if len(r) < self.n:
            r = np.concatenate([r, np.full(self.n - len(r), -1, dtype=np.int8)])
        return r[: self.n]

    def neighbour_failures(self, k: int) -> tuple[Optional[int], Optional[int]]:
        """(first layer of the previous failure range, of the next) — `H.neighbour_failures`."""
        from ..services.helpers import neighbour_failures
        return neighbour_failures(self.ranges, int(k))

    def range_at(self, k: int) -> Any:
        for r in self.ranges:
            if int(r.k0) <= k <= int(r.k1):
                return r
        return None

    def strip_bins(self, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
        """(worst rank per bin, first layer of every bin) — `frames.strip_bins` (a failing layer is never binned away)."""
        from ..preview.frames import strip_bins
        r = self.ranks()
        n = len(r)
        if n == 0:
            return r.copy(), np.zeros(0, dtype=np.int64)
        nb = max(1, min(int(n_bins), n))
        starts = (np.arange(nb, dtype=np.int64) * n) // nb
        return strip_bins(r, nb), starts

    def bin_text(self, k0: int, k1: int) -> str:
        """Tooltip of the layers k0 … k1 (inclusive): 'Layers 120–184 · ✕ FAIL · unsupported, column lean'."""
        k0, k1 = self.clamp(k0), self.clamp(k1)
        worst, codes = "ok", []
        for k in range(k0, k1 + 1):
            s = self.sev[k]
            if _RANK[s] > _RANK[worst] or (s == "info" and worst == "ok"):
                worst, codes = s, []
            if s == worst:
                codes += [c for c in self.codes[k] if c not in codes]
        rng = f"Layer {k0:,}" if k0 == k1 else f"Layers {k0:,}–{k1:,}"      # v1.6: "layer", not "k"
        sp = T.status_parts(worst)
        return f"{rng} · {sp['glyph']} {sp['word']}" + (f" · {', '.join(code_words(codes))}" if codes else "")

    # ------------------------------------------------------------- 2D geometry
    def layer(self, k: int) -> LayerGeom:
        k = int(k)
        g = self._geom.get(k)
        if g is not None:
            self._geom.move_to_end(k)
            return g
        g = self._build_layer(k)
        self._geom[k] = g
        while len(self._geom) > LAYER_CACHE:
            self._geom.popitem(last=False)
        return g

    def _build_layer(self, k: int) -> LayerGeom:
        from ..model import bead_width_at_mm, printed_arc_radius_for
        from ..preview.buildup import ring_points
        from ..preview.coverage import bead_layers
        from ..preview.frames import column_status, path_status
        sw, p = self.sweep, self.profile
        g = LayerGeom(k=k)
        if not 0 <= k < self.n:
            return g
        start = (k * float(p.arc_rotation_deg)) % 360.0
        sweep_deg = float(p.arc_sweep_deg)
        for (c, x, y) in sw._cols_by_k.get(k, []):
            st = column_status(c, k, sw._flags)
            r_k = c.radius_at(k)                                   # v1.6: the drop size on this layer
            ring = ring_points(x, y, r_k, start, sweep_deg, RING_SEGMENTS_2D) * 1000.0
            drops = max(0, 1 + int(c.extra_drops.get(k, 0)))
            g.n_arcs += 1
            g.n_drops += drops
            if drops == 0:
                g.left_out.append(ring)
                continue
            g.arcs.setdefault(st, []).append(ring)
            # 1.9: the disc the drop prints (stroke / 2 + ArcR − droplet / 2), the radius the playback, the checks and
            # the build-up solid use — the toolpath ring above stays at ArcR
            g.discs.append((x * 1000.0, y * 1000.0, printed_arc_radius_for(p, r_k) * 1000.0, st))
            if drops > 1:
                g.extra.append((x * 1000.0, y * 1000.0, drops))
        tab = bool(p.width_table())
        lw_um = float(p.line_width_mm) * 1000.0
        for pf in sw._paths_by_k.get(k, []):
            pts = sw._polyline(pf)
            if pts.shape[0] < 2:
                continue
            key = pf.kind if pf.kind in ("wall", "outline", "fill", "frame") else "wall"
            if pf.id:
                st = path_status(pf, sw._flags)
                if st != "ok":
                    key = st
            g.paths.setdefault(key, []).append(np.asarray(pts, dtype=float) * 1000.0)
            # the bead at the stack height under it; without a width table the one line width, as before
            g.path_w.setdefault(key, []).append(
                float(bead_width_at_mm(p, bead_layers(self.plan, pf, k))) * 1000.0 if tab else lw_um)
            g.n_paths += 1
        ref = self.ref
        if ref is not None and ref["k0"] <= k < ref["k1"]:     # the reference pillar's Arc and the reference wall
            x, y = ref["xy_um"]
            g.ref.append(ring_points(x / 1000.0, y / 1000.0, ref["r_um"] / 1000.0, start, sweep_deg,
                                     RING_SEGMENTS_2D) * 1000.0)
            g.ref.append(np.array(ref["wall_um"], dtype=float))
            g.ref_discs.append((x, y, ref["r_um"]))
            n_under = (k - ref["k0"] + 1) * max(1, int(getattr(self.plan, "passes", 1) or 1))
            g.ref_wall_w = float(bead_width_at_mm(p, n_under)) * 1000.0 if tab else lw_um
        if k < len(self.plan.layers):
            for poly in getattr(self.plan.layers[k], "polygons", []) or []:
                g.section += _rings_um(poly)
            for poly in sw.dropped_polygons(k):
                rings = _rings_um(poly)
                if rings:
                    g.dropped.append(rings)
        return g

    def ref_gl(self) -> Optional[tuple]:
        """The reference set as GL_LINES (µm, z = k × layer height, as the build-up): (vertices (N, 3) float32,
        offsets (n + 1): the vertices of the layers below k are [0, offsets[k])), or None without one."""
        ref = self.ref
        if ref is None or self.n == 0:
            return None
        hit = getattr(self, "_ref_gl", None)
        if hit is not None:
            return hit
        from ..preview.buildup import RING_SEGMENTS, ring_points
        p = self.profile
        rot, sweep = float(p.arc_rotation_deg), float(p.arc_sweep_deg)
        x, y = ref["xy_um"]
        w = np.asarray(ref["wall_um"], dtype=float)
        per = np.zeros(self.n, dtype=np.int64)
        chunks = []
        for k in range(max(0, ref["k0"]), min(self.n, ref["k1"])):
            ring = ring_points(x, y, ref["r_um"], (k * rot) % 360.0, sweep, RING_SEGMENTS)
            seg = np.empty((2 * (len(ring) - 1) + 2, 3), dtype=np.float32)
            seg[0:-2:2, :2] = ring[:-1]
            seg[1:-2:2, :2] = ring[1:]
            seg[-2:, :2] = w
            seg[:, 2] = k * float(p.layer_height_um)
            chunks.append(seg)
            per[k] = len(seg)
        v = np.concatenate(chunks) if chunks else np.zeros((0, 3), dtype=np.float32)
        offs = np.zeros(self.n + 1, dtype=np.int64)
        offs[1:] = np.cumsum(per)
        self._ref_gl = (np.ascontiguousarray(v, dtype=np.float32), offs)
        return self._ref_gl

    def cal_box_um(self) -> Optional[float]:
        return float(self.plan.cal_box_mm) * 1000.0 if self.plan.cal_box_mm else None

    def flag_marks(self, k: int) -> list[dict]:
        """One mark per flagged spot of layer k (frames._draw_flag_marks): xy µm, codes, 'fail' | 'warn'."""
        from ..model import Severity
        sw = self.sweep
        spots: dict = {}
        for f in sorted(sw._flags_by_k.get(int(k), []), key=lambda f: 0 if f.severity == Severity.FAIL else 1):
            xy = sw._feature_xy(f, int(k))
            if xy is None:
                continue
            key = (round(xy[0], 4), round(xy[1], 4))
            s = spots.setdefault(key, dict(x=xy[0] * 1000.0, y=xy[1] * 1000.0, codes=[], sev="warn"))
            if f.code not in s["codes"]:
                s["codes"].append(f.code)
            if f.severity == Severity.FAIL:
                s["sev"] = "fail"
        return list(spots.values())

    # ------------------------------------------------------------- explanation
    def wants_explain(self, k: int) -> bool:
        """The Streamlit rule: INFO / WARN / FAIL layers are explained, ok layers are not."""
        return self._explain_fn is not None and 0 <= k < self.n and self.sev[k] in ("info", "warn", "fail")

    def explain_cached(self, k: int) -> tuple[bool, Optional[dict]]:
        return (k in self._explain), self._explain.get(k)

    def explain(self, k: int) -> Optional[dict]:
        """explain(k) (the shell's callable, lazily, cached by k); None for ok layers or when it fails."""
        k = int(k)
        if k in self._explain:
            return self._explain[k]
        out = None
        if self.wants_explain(k):
            try:
                out = self._explain_fn(k)
            except Exception as exc:                      # display only: the view says so, never crashes
                self._explain_err[k] = f"{exc.__class__.__name__}: {exc}"
                out = None
        self._explain[k] = out
        return out

    def explain_error(self, k: int) -> Optional[str]:
        return self._explain_err.get(int(k))

    def reach_limit(self, k: int, ex: Any) -> Any:
        """Layer k − 1's section grown by the allowed step (explain_view.explain_png), cached by k."""
        if k in self._reach:
            return self._reach[k]
        below = getattr(ex, "below", None)
        allowed = float(getattr(ex, "allowed_step_um", 0.0) or 0.0)
        reach = None
        if below is not None and allowed > 0 and not getattr(below, "is_empty", True):
            try:
                reach = below.buffer(allowed / 1000.0, quad_segs=8)
            except Exception:                             # display only
                reach = None
        self._reach[k] = reach
        return reach

    # -------------------------------------------------------------- print order
    def _paths_by_k(self) -> dict:
        if self._paths_by_k_all is None:
            d: dict = {}
            for pf in self.plan.paths:
                d.setdefault(pf.k, []).append(pf)
            self._paths_by_k_all = d
        return self._paths_by_k_all

    def order(self, k: int) -> dict:
        """Layer k in print order (`lisp.order.layer_entities`, the order the .lsp writes): entities, the travel
        polyline (head position from the end of layer k − 1, as lisp.emit walks), the start of every entity."""
        from ..lisp.order import layer_entities, plan_start, tour_cache
        k = int(k)
        hit = self._order.get(k)
        if hit is not None:
            return hit
        plan = self.plan
        order = getattr(plan, "order", "rows") or "rows"
        start = plan_start(plan)
        cache = tour_cache(plan)
        by_k = self._paths_by_k()
        # the head position at the start of layer k: walk from the highest layer whose end is known
        j = max([jj for jj in self._order_end if jj < k], default=-1)
        pos = self._order_end[j] if j >= 0 else start
        for jj in range(j + 1, k):
            _, _, pos = layer_entities(plan, jj, order=order, paths=by_k.get(jj, []), start=start, pos=pos,
                                       cache=cache)
            self._order_end[jj] = pos
        ents, travel, end = layer_entities(plan, k, order=order, paths=by_k.get(k, []), start=start, pos=pos,
                                           cache=cache)
        self._order_end[k] = end
        legs = []
        cur = pos
        starts = []
        for e in ents:
            legs.append((cur[0] * 1000.0, cur[1] * 1000.0, e.start[0] * 1000.0, e.start[1] * 1000.0))
            starts.append((e.start[0] * 1000.0, e.start[1] * 1000.0))
            cur = e.end
        out = dict(k=k, order=order, entities=ents, legs=legs, starts=starts, travel_mm=float(travel),
                   from_xy=(pos[0] * 1000.0, pos[1] * 1000.0), n=len(ents))
        self._order[k] = out
        while len(self._order) > 32:
            self._order.popitem(last=False)
        return out

    # ---------------------------------------------------------------- build-up
    def buildup(self) -> "BuildupBuffers":
        if self._buildup is None:
            from ..preview.buildup import build_buildup_data
            data = build_buildup_data(self.plan, self.statuses or None, self.mesh, ghost_faces=GHOST_MAX_FACES)
            self._buildup = BuildupBuffers(data)
        return self._buildup

    # ---------------------------------------------------- v1.6: outside the model
    def outside_builder(self) -> "OutsideBuilder":
        """The (incremental) measure of what prints outside the model's skin, one per plan (`OutsideBuilder`)."""
        if getattr(self, "_outside", None) is None:
            self._outside = OutsideBuilder(self)
        return self._outside

    def outside_map(self) -> "OutsideMap":
        """The whole map at once (tests, scripts; the view steps the builder between frames)."""
        b = self.outside_builder()
        while not b.step(1e9):
            pass
        return b.result()

    # -------------------------------------------------------------------- play
    def play_stride(self) -> int:
        """Play steps every layer up to PLAY_MAX_STEPS layers, else every s-th (≈ PLAY_MAX_STEPS steps in all)."""
        return max(1, int(math.ceil(self.n / PLAY_MAX_STEPS))) if self.n > PLAY_MAX_STEPS else 1

    def expected_features(self, k_max: int) -> int:
        """Rings + paths (≥ 2 points) the build-up holds for layers 0 … k_max — the plan's deposits (tests)."""
        from ..preview.frames import path_polyline
        n = 0
        for c in self.plan.columns:
            n += sum(1 for (kk, _, _) in c.centers if 0 <= kk <= k_max)
        n += sum(1 for pf in self.plan.paths if 0 <= pf.k <= k_max and path_polyline(pf).shape[0] >= 2)
        return n


# --------------------------------------------------------------------------- #
# v1.6: what prints outside the model's skin, for the build-up view
# --------------------------------------------------------------------------- #
#: the map measures at most this many layers (every s-th above; display only, ours): each layer's deposit costs tens
#: of ms, and the view measures between frames
OUTSIDE_MAX_LAYERS = 160
#: one measuring step of the view between two frames, s (ours: well under a frame at 60 Hz × 2)
OUTSIDE_STEP_S = 0.03
#: the map's colour scale ends at this percentile of the outline's distances (as the optimizer heatmap's 98th), and at
#: least at one line width — a jut of a few µm reads dim, not as hot as a support wall 200 µm out (display only, ours)
OUTSIDE_SCALE_PCT = 98.0
#: the map's outlines draw at most this many GL vertices (a fifth of the software-GL build-up budget; ours)
OUTSIDE_MAX_VERTICES = 60_000


@dataclass
class OutsideMap:
    """What prints outside the model's skin (the ghost), measured on `layers` (every `stride`-th): the outline of each
    layer's deposit − model as GL_LINES vertex pairs (µm, z = k · layer height as the build-up) with each vertex's
    distance from the model (µm), and the area shares on the layers measured (ours; the app says "(est.)")."""
    n_layers: int
    stride: int
    layers: list
    pts: np.ndarray                  # (V, 3) float32 µm, vertex pairs
    dist_um: np.ndarray              # (V,) float32
    off: np.ndarray                  # (n_layers + 1,) int64: vertices of the layers below k = off[k]
    area_model_mm2: float
    area_out_mm2: float
    area_unprinted_mm2: float
    largest_um: float
    scale_um: float
    source: str                      # "mesh" (the ghost's mesh cut at each layer) | "plan" (the plan's own sections)

    @property
    def printed_outside(self) -> Optional[float]:
        return self.area_out_mm2 / self.area_model_mm2 if self.area_model_mm2 > 0 else None

    @property
    def left_unprinted(self) -> Optional[float]:
        return self.area_unprinted_mm2 / self.area_model_mm2 if self.area_model_mm2 > 0 else None

    @property
    def outside_share(self) -> Optional[float]:
        """1.9: the share (0 – 1) of what prints that lies outside the model: the area outside ÷ (the area outside +
        the model's area printed), at most 1 (`printed_outside` is ÷ the model's area and passes 1 on a thickened
        design)."""
        if not self.area_model_mm2 > 0:
            return None
        printed = self.area_out_mm2 + max(0.0, self.area_model_mm2 - self.area_unprinted_mm2)
        return self.area_out_mm2 / printed if printed > 0 else 0.0

    def count(self, k: int) -> int:
        """Vertices of the measured layers up to and including k."""
        if not self.n_layers:
            return 0
        return int(self.off[int(min(max(k, -1), self.n_layers - 1)) + 1])

    def colors(self, colors: dict) -> np.ndarray:
        """Per-vertex RGBA: the ramp outside_low (on the model's skin) → outside_high (at `scale_um` and beyond)."""
        lo = np.array(T.rgbaf(colors["outside_low"]), dtype=np.float32)
        hi = np.array(T.rgbaf(colors["outside_high"]), dtype=np.float32)
        t = np.clip(self.dist_um / max(self.scale_um, 1e-6), 0.0, 1.0)[:, None].astype(np.float32)
        return (lo + (hi - lo) * t).astype(np.float32)


class OutsideBuilder:
    """Measures `OutsideMap` a few layers at a time (`step(budget_s)` → done), so the view never stalls a frame.
    The deposit is `review.deposit` (the one deposit model, M1) and the distance `optimize.metrics.dist_outside_mm`;
    the model's section is the ghost's mesh cut at the layer's slice plane, or the plan's own section without a mesh."""

    def __init__(self, pd: "PlanData") -> None:
        self.pd = pd
        n = pd.n
        plan = pd.plan
        self.stride = max(1, int(math.ceil(n / OUTSIDE_MAX_LAYERS))) if n else 1
        has = {L.k for L in plan.layers if L.polygons}
        for c in plan.columns:
            has.update(int(k) for k, _, _ in c.centers)
        self.layers = [k for k in range(0, n, self.stride)]
        self._has = has
        self._todo = list(self.layers)
        self._done = 0
        self._mesh_sec: Optional[dict] = None
        self.source = "mesh" if _mesh_arrays(pd.mesh) is not None else "plan"
        lw = float(plan.profile.line_width_mm)
        from ..optimize.metrics import JUT_PITCH_LINES
        from ..preview.coverage import GAP_MIN_FRAC_OF_L
        self._step_mm = lw * JUT_PITCH_LINES / 2.0
        self._noise_a = (GAP_MIN_FRAC_OF_L * lw) ** 2       # (coverage's own sliver floor: not drawn, still counted)
        self._seg: dict = {}
        self._a = [0.0, 0.0, 0.0]
        self._big = 0.0
        self._map: Optional[OutsideMap] = None
        self._tol_mm = 0.0
        try:                                                    # the build-up's display tolerance (µm → mm)
            self._tol_mm = float(pd.buildup().data.tol_um) / 1000.0
        except Exception:
            pass

    @property
    def progress(self) -> tuple[int, int]:
        return self._done, len(self.layers)

    @property
    def done(self) -> bool:
        return not self._todo

    def _model(self, k: int):
        import shapely
        if self.source == "mesh":
            if self._mesh_sec is None:
                self._mesh_sec = {}
            if k not in self._mesh_sec and k in self.layers:      # cut the next few measured layers at once
                i = self.layers.index(k)
                chunk = self.layers[i:i + 16]
                got = _cut_mesh(self.pd.mesh, self.pd.plan, chunk)
                for j in chunk:
                    self._mesh_sec[j] = got.get(j)
            g = self._mesh_sec.get(k)
            if g is not None:
                return g
        design = getattr(self.pd.plan, "design", None) or {}
        if design.get(k) is not None:
            return design[k]
        L = self.pd.plan.layers[k] if 0 <= k < len(self.pd.plan.layers) else None
        polys = [q for q in (getattr(L, "polygons", None) or []) if q is not None and not q.is_empty]
        return shapely.union_all(polys) if polys else shapely.Polygon()

    def _nearest_model(self, k: int):
        best = None
        for j in self.layers:
            g = self._model(j)
            if not g.is_empty and (best is None or abs(j - k) < abs(best[0] - k)):
                best = (j, g)
        return best

    def _one(self, k: int) -> None:
        import shapely
        from ..optimize.metrics import dist_outside_mm
        from ..review import deposit
        from ..optimize.metrics import _polygonal
        plan = self.pd.plan
        M = _polygonal(self._model(k))
        D = _polygonal(deposit(plan, k)) if k in self._has else shapely.Polygon()
        if not M.is_empty:
            self._a[0] += float(M.area)
            self._a[2] += float(M.difference(D).area) if not D.is_empty else float(M.area)
        if D.is_empty:
            return
        E = _polygonal(D.difference(M)) if not M.is_empty else D
        if E.is_empty or not E.area > 0:
            return
        self._a[1] += float(E.area)
        ref, dz = M, 0.0
        if M.is_empty:
            near = self._nearest_model(k)
            if near is None:
                return
            ref, dz = near[1], abs(near[0] - k) * float(plan.profile.layer_height_mm)
        rings = []
        for p in shapely.get_parts(E):
            if p.geom_type != "Polygon" or p.area <= self._noise_a:
                continue
            if self._tol_mm > 0:                                  # (the build-up's own display tolerance)
                p = shapely.simplify(p, self._tol_mm, preserve_topology=True)
                if p.is_empty or p.geom_type != "Polygon":
                    continue
            rings += [np.asarray(r.coords, dtype=float) for r in (p.exterior, *p.interiors) if len(r.coords) >= 2]
        if not rings:
            return
        allp = np.vstack(rings)
        d = dist_outside_mm(ref, allp, step_mm=self._step_mm, dz_mm=dz) * 1000.0
        self._big = max(self._big, float(d.max()))
        z = k * float(plan.profile.layer_height_um)
        segs, ds, i = [], [], 0
        for r in rings:
            m = len(r)
            a, b = r[:-1] * 1000.0, r[1:] * 1000.0
            v = np.empty((2 * (m - 1), 3), dtype=np.float32)
            v[0::2, :2], v[1::2, :2], v[:, 2] = a, b, z
            dd = np.empty(2 * (m - 1), dtype=np.float32)
            dd[0::2], dd[1::2] = d[i:i + m - 1], d[i + 1:i + m]
            segs.append(v)
            ds.append(dd)
            i += m
        self._seg[k] = (np.vstack(segs), np.concatenate(ds))

    def step(self, budget_s: float = OUTSIDE_STEP_S) -> bool:
        """Measure layers until `budget_s` has passed (at least one); True when the map is complete."""
        import time
        t0 = time.perf_counter()
        while self._todo:
            k = self._todo.pop(0)
            try:
                self._one(k)
            except Exception:                                   # never fatal: that layer is left out of the map
                import logging
                logging.getLogger(__name__).warning("outside map: layer %d failed", k, exc_info=True)
            self._done += 1
            if time.perf_counter() - t0 >= budget_s:
                break
        return not self._todo

    def result(self, max_vertices: int = OUTSIDE_MAX_VERTICES) -> OutsideMap:
        """The map (every measured layer's numbers; its outlines thinned to every j-th measured layer when they would
        hold more than `max_vertices`, the stride then says so)."""
        if self._map is not None:
            return self._map
        n = self.pd.n
        ks = sorted(self._seg)
        total = sum(len(self._seg[k][0]) for k in ks)
        j = 1
        while total > max_vertices and j < len(self.layers):
            j += 1
            keep = set(self.layers[::j])
            total = sum(len(self._seg[k][0]) for k in ks if k in keep)
        if j > 1:
            keep = set(self.layers[::j])
            ks = [k for k in ks if k in keep]
        per = np.zeros(max(n, 0), dtype=np.int64)
        for k in ks:
            per[k] = len(self._seg[k][0])
        off = np.zeros(n + 1, dtype=np.int64)
        if n:
            off[1:] = np.cumsum(per)
        pts = np.vstack([self._seg[k][0] for k in ks]) if ks else np.zeros((0, 3), dtype=np.float32)
        dist = np.concatenate([self._seg[k][1] for k in ks]) if ks else np.zeros(0, dtype=np.float32)
        lw_um = float(self.pd.profile.line_width_um)
        scale = max(lw_um, float(np.percentile(dist, OUTSIDE_SCALE_PCT))) if len(dist) else lw_um
        self._map = OutsideMap(n_layers=n, stride=self.stride * j, layers=list(self.layers), pts=np.ascontiguousarray(pts),
                               dist_um=dist.astype(np.float32), off=off, area_model_mm2=self._a[0],
                               area_out_mm2=self._a[1], area_unprinted_mm2=self._a[2], largest_um=self._big,
                               scale_um=scale, source=self.source)
        return self._map


def model_skin(ps: Any) -> Any:
    """v1.6 ("the skin of the original STL scaled"): the mesh the build-up view shows as its ghost and
    measures what prints outside against, for a plan state — for an optimizer design (``ps.optimized`` names its
    candidate and the model it redesigned) the ORIGINAL model's skin at the design's size (`original_skin`), else
    ``ps.mesh``.  Only the ghost: the design's own mesh stays the plan state's (export, the model view)."""
    mesh = getattr(ps, "mesh", None)
    opt = getattr(ps, "optimized", None) or {}
    cand, origin = opt.get("candidate"), opt.get("origin")
    if cand is None or origin is None:
        return mesh
    try:
        skin = original_skin(cand, getattr(origin, "mesh", None))
    except Exception:                                   # never fatal: the design's own mesh is the ghost, as before
        import logging
        logging.getLogger(__name__).warning("model_skin: the original's skin could not be made", exc_info=True)
        skin = None
    return skin if skin is not None else mesh


def original_skin(cand: Any, source_mesh: Any) -> Any:
    """The model the optimizer redesigned (`source_mesh`, as loaded) prepared exactly as that run prepared it
    (`optimize.stack.prepare_source` with the envelope the design's stack recorded: scale, target height and max width,
    or the box with its height scaled on its own) — in the design's own frame, so its sections are the original's
    sections at the design's slice planes.  None for a design whose parts print laid apart (a Jointed design: the
    original's skin does not lie over them) or when nothing can be made.  Cached on the candidate."""
    hit = getattr(cand, "__dict__", {}).get("_wph_skin")
    if hit is not None and hit[0] is source_mesh:
        return hit[1]
    st = getattr(cand, "stack", None)
    res = getattr(cand, "result", None)
    plan = getattr(res, "plan", None)
    if source_mesh is None or st is None or plan is None or _mesh_arrays(source_mesh) is None:
        return None
    meta = st.meta or {}
    ops = [getattr(r, "op", "") for r in (getattr(cand, "ops", None) or [])]
    if meta.get("scored_as") == "assembled" or "articulate_chevron" in ops:
        return None                                     # (laid apart on the plate: the skin would not lie over it)
    from ..optimize.stack import prepare_source
    kw: dict = {}
    if meta.get("box_mm") is not None:
        kw.update(box_mm=list(meta["box_mm"]), separate_z=meta.get("z_scale") is not None)
    elif meta.get("target_height_mm") is not None or meta.get("max_width_mm") is not None:
        kw.update(target_height_mm=meta.get("target_height_mm"), max_width_mm=meta.get("max_width_mm"))
    elif meta.get("scale") is not None:
        kw.update(scale=float(meta["scale"]))
    else:
        return None
    pm = prepare_source(source_mesh, plan.profile, **kw).mesh
    # the same frame as the design: its height within a layer of the design's layers (else it is another model)
    n, dz = int(plan.n_layers), float(plan.profile.layer_height_mm)
    if n and abs(float(pm.extents[2]) - n * dz) > 2.0 * dz:
        return None
    try:
        cand.__dict__["_wph_skin"] = (source_mesh, pm)
    except Exception:
        pass
    return pm


def _mesh_arrays(mesh: Any) -> Optional[tuple]:
    try:
        v = np.asarray(mesh.vertices, dtype=float)
        f = np.asarray(mesh.faces, dtype=np.int64)
    except Exception:
        return None
    return (v, f) if v.size and f.size else None


def _cut_mesh(mesh: Any, plan: Any, ks: Sequence[int]) -> dict:
    """{k: the mesh's section at layer k's slice plane} (mm, the plan's frame — the ghost's mesh is the one sliced)."""
    import trimesh
    from ..optimize.stack import _from_parts
    from ..slicer.slice import section_polygons
    va = _mesh_arrays(mesh)
    if va is None:
        return {}
    tm = mesh if isinstance(mesh, trimesh.Trimesh) else trimesh.Trimesh(vertices=va[0], faces=va[1], process=False)
    zs = {L.k: float(L.z_mm) for L in plan.layers}
    ks = [k for k in ks if k in zs]
    if not ks:
        return {}
    out = section_polygons(tm, [zs[k] for k in ks], min_trace_mm=0.0)
    return {k: _from_parts(kept) for k, (kept, _) in zip(ks, out)}


# --------------------------------------------------------------------------- #
# the build-up as GL line segments
# --------------------------------------------------------------------------- #
def apply_face_colors(md: "ModelData", mesh: Any, face_rgba: Any, scale: float = 1.0, legend=None) -> "ModelData":
    """Per-face colours of the FULL mesh onto `md` (v1.1 A7: bodies; v1.0's heatmap does the same): a decimated
    display mesh takes the colour of the nearest full-mesh face centroid."""
    fc_full = np.asarray(face_rgba, dtype=np.float32)
    f0 = np.asarray(mesh.faces, dtype=np.int64)
    if len(fc_full) != len(f0) or not len(f0):
        return md
    if md.n_faces == len(f0):
        md.face_rgba = fc_full
    else:
        from scipy.spatial import cKDTree
        v0 = np.asarray(mesh.vertices, dtype=float) * 1000.0 * float(scale or 1.0) - np.array(md.offset_um)
        _, idx = cKDTree(v0[f0].mean(axis=1)).query(md.vertices[md.faces].mean(axis=1))
        md.face_rgba = fc_full[idx].astype(np.float32)
    if legend is not None:
        md.legend = list(legend)
    return md


def layer_z_um(data: Any, k: int) -> float:
    """The height the build-up draws layer k at (µm): k × the layer height, or (1.9, a plan of several inks whose runs
    restart lower) the layer's own height when the data carries one per layer (`z_layer_um`)."""
    z = getattr(data, "z_layer_um", None)
    k = int(k)
    if z is not None and 0 <= k < len(z):
        return float(z[k])
    return k * float(data.dz_um)


class BuildupBuffers:
    """`BuildupData` (NaN-separated polylines, per-layer offsets) as GL_LINES vertex pairs ordered by layer.

    `vertices(s)` is the buffer of every s-th layer (s = 1: all); `offsets(s)[k]` = its vertices of the layers below k,
    so the view draws the prefix `[0, offsets(s)[k])` — the layers below k — without rebuilding anything."""

    def __init__(self, data: Any) -> None:
        self.data = data
        n = int(data.n_layers)
        self.n = n
        pts = np.asarray(data.pts, dtype=np.float32)
        off = np.asarray(data.off, dtype=np.int64)
        if len(pts) >= 2:
            a, b = pts[:-1], pts[1:]
            valid = np.isfinite(a[:, 0]) & np.isfinite(b[:, 0])
            idx = np.flatnonzero(valid)
        else:
            a = b = pts
            idx = np.zeros(0, dtype=np.int64)
        seg_layer = (np.searchsorted(off, idx, side="right") - 1).astype(np.int64)
        v = np.empty((2 * len(idx), 3), dtype=np.float32)
        v[0::2] = a[idx]
        v[1::2] = b[idx]
        self._v1 = v
        self.vertex_layer = np.repeat(seg_layer, 2)
        cnt = np.bincount(seg_layer, minlength=max(n, 1))[:max(n, 0)] * 2 if n else np.zeros(0, dtype=np.int64)
        self.layer_vertices = cnt.astype(np.int64)            # GL vertices per layer
        self._bufs: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    @property
    def n_vertices(self) -> int:
        return int(len(self._v1))

    def buffer(self, s: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(vertices, per-vertex layer, offsets) of the buffer holding layers 0, s, 2s, …"""
        s = int(s)
        hit = self._bufs.get(s)
        if hit is not None:
            return hit
        if s == 1:
            v, lay = self._v1, self.vertex_layer
            per = self.layer_vertices
        else:
            keep = (self.vertex_layer % s) == 0
            v, lay = self._v1[keep], self.vertex_layer[keep]
            per = self.layer_vertices * ((np.arange(self.n) % s) == 0)
        offs = np.zeros(self.n + 1, dtype=np.int64)
        if self.n:
            offs[1:] = np.cumsum(per)
        hit = (np.ascontiguousarray(v), lay, offs)
        self._bufs[s] = hit
        return hit

    def below_vertices(self, k: int, s: int = 1) -> int:
        """Vertices of the layers below k in the stride-s buffer."""
        k = int(min(max(k, 0), self.n))
        if s == 1:
            return int(self.layer_vertices[:k].sum())
        return int(self.layer_vertices[:k][(np.arange(k) % s) == 0].sum())

    def pick_stride(self, k: int, budget: int = GL_MAX_VERTICES) -> int:
        """The smallest stride in STRIDES whose layers below k hold at most `budget` vertices."""
        for s in STRIDES:
            if self.below_vertices(k, s) <= budget:
                return s
        return STRIDES[-1]

    def layer_segments(self, k: int) -> np.ndarray:
        """GL_LINES vertices of layer k alone."""
        if not 0 <= k < self.n:
            return np.zeros((0, 3), dtype=np.float32)
        o = int(self.layer_vertices[:k].sum())
        return self._v1[o:o + int(self.layer_vertices[k])]

    def colors(self, s: int, colors: dict[str, str]) -> np.ndarray:
        """Per-vertex RGBA of the stride-s buffer: printable layers graded deposit_low → deposit by height (lower =
        darker), WARN / FAIL layers in their below-k shades."""
        v, lay, _ = self.buffer(s)
        out = np.empty((len(v), 4), dtype=np.float32)
        lo = np.array(T.rgbaf(colors["deposit_low"]), dtype=np.float32)
        hi = np.array(T.rgbaf(colors["deposit"]), dtype=np.float32)
        zt = max(float(self.data.z_top_um), 1e-3)
        t = np.clip(v[:, 2] / zt, 0.0, 1.0)[:, None] if len(v) else np.zeros((0, 1), dtype=np.float32)
        out[:] = lo + (hi - lo) * t
        st = np.array([{"warn": 1, "fail": 2}.get(s_, 0) for s_ in self.data.status], dtype=np.int8)
        if len(v) and len(st):
            vs = st[lay]
            for code, role in ((1, "warn_below"), (2, "fail_below")):
                m = vs == code
                if m.any():
                    out[m] = np.array(T.rgbaf(colors[role]), dtype=np.float32)
        return out

    def info(self, k: int, s: int) -> dict:
        """What the view draws at layer k with stride s: layers shown below k, features, vertices, counts, the note."""
        d = self.data
        n = self.n
        k = int(min(max(k, 0), max(n - 1, 0)))
        below = list(range(0, k, s))
        feats = int(sum(int(d.n_features[j]) for j in below)) + (int(d.n_features[k]) if n else 0)
        verts = self.below_vertices(k, s) + (int(self.layer_vertices[k]) if n else 0)
        counts = {"ok": 0, "warn": 0, "fail": 0}
        for j in range(min(k + 1, n)):
            st = d.status[j]
            counts[st if st in ("warn", "fail") else "ok"] += 1
        notes = []
        if s > 1:
            notes.append(f"every {ordinal(s)} layer below this one drawn ({len(below):,} of {k:,})")
        if d.tol_um > 0 and d.raw_points > 0:
            notes.append(f"polylines simplified to {d.tol_um:.2g} µm")
        if s > 1:
            note = "display simplified: " + "; ".join(notes) + " — the plan and every count are unchanged"
        elif notes:
            note = f"display: polylines simplified to {d.tol_um:.2g} µm (the plan is unchanged)"
        else:
            note = ""
        return dict(k=k, stride=s, shown=len(below), features=feats, vertices=verts, counts=counts, note=note,
                    thinned=s > 1)


# --------------------------------------------------------------------------- #
# the model as loaded
# --------------------------------------------------------------------------- #
@dataclass
class ModelData:
    """The mesh as loaded (file units = mm) × scale, in µm, decimated for display; numbers from the full mesh."""
    name: str
    vertices: np.ndarray            # (V, 3) float µm, display (decimated), z from 0, xy centred on the plate
    faces: np.ndarray               # (F, 3) int
    mask: Optional[np.ndarray]      # (F,) bool: below the critical angle (aggregated by the decimation)
    extents_um: tuple               # x, y, z of the FULL mesh × scale, µm
    n_faces_full: int
    n_faces: int
    cell_um: float                  # decimation cell (0 = none)
    scale: float
    offset_um: tuple                # what was subtracted for display (xy centre, z min)
    n_overhang_full: Optional[int] = None
    # v1.0 (B1): the optimizer's deviation heatmap — per display face RGBA (overrides mask colouring), its legend
    face_rgba: Optional[np.ndarray] = None
    legend: Optional[list] = None

    @property
    def decimated(self) -> bool:
        return self.n_faces < self.n_faces_full


def model_data(mesh: Any, face_mask: Optional[np.ndarray] = None, scale: float = 1.0, name: str = "",
               max_faces: int = MODEL_MAX_FACES) -> ModelData:
    from ..preview.mesh3d import cluster_decimate
    v0 = np.asarray(mesh.vertices, dtype=float)
    f0 = np.asarray(mesh.faces, dtype=np.int64)
    s = float(scale or 1.0)
    mask = None if face_mask is None else np.asarray(face_mask, dtype=bool)
    if mask is not None and mask.shape[0] != f0.shape[0]:
        mask = None
    v_um = v0 * (1000.0 * s)
    if len(v_um):
        lo, hi = v_um.min(axis=0), v_um.max(axis=0)
    else:
        lo = hi = np.zeros(3)
    ext = tuple(float(x) for x in (hi - lo))
    off = (float((lo[0] + hi[0]) / 2.0), float((lo[1] + hi[1]) / 2.0), float(lo[2]))
    v, f, m, cell = cluster_decimate(v_um, f0, mask, max_faces)
    v = np.asarray(v, dtype=float) - np.array(off)
    return ModelData(name=name, vertices=v, faces=np.asarray(f, dtype=np.int64), mask=m, extents_um=ext,
                     n_faces_full=int(len(f0)), n_faces=int(len(f)), cell_um=float(cell), scale=s, offset_um=off,
                     n_overhang_full=(int(mask.sum()) if mask is not None else None))


def shading_normals(v: np.ndarray, f: np.ndarray, crease_deg: float = 40.0) -> tuple[np.ndarray, np.ndarray]:
    """(face normals (F, 3), corner normals (F, 3, 3)): smooth (area-weighted) vertex normals, except where a corner's
    vertex normal is more than `crease_deg` from its face's normal — that corner keeps the face normal (sharp edges
    stay sharp, curved surfaces read smooth).  Display only."""
    v = np.asarray(v, dtype=np.float64)
    f = np.asarray(f, dtype=np.int64)
    if len(f) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3, 3))
    tri = v[f]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])        # length = 2 × area
    vn = np.zeros_like(v)
    for i in range(3):
        np.add.at(vn, f[:, i], fn)
    ln = np.linalg.norm(fn, axis=1, keepdims=True)
    fnu = fn / np.where(ln > 0, ln, 1.0)
    lv = np.linalg.norm(vn, axis=1, keepdims=True)
    vnu = vn / np.where(lv > 0, lv, 1.0)
    corner = vnu[f]                                                    # (F, 3, 3)
    dot = np.einsum("fij,fj->fi", corner, fnu)
    sharp = dot < math.cos(math.radians(crease_deg))
    corner[sharp] = np.repeat(fnu[:, None, :], 3, axis=1)[sharp]
    return fnu, corner


def plate_grid(x0: float, x1: float, y0: float, y1: float, *, margin: float = 0.18, target: int = 8) -> dict:
    """A plate under bounds (µm): extent snapped to the major step, major / minor steps (1 / 2 / 5 × 10ⁿ µm)."""
    span = max(x1 - x0, y1 - y0, 1e-3)
    major = nice_step(span * (1 + 2 * margin), target)
    minor = major / 5.0 if (span * (1 + 2 * margin)) / (major / 5.0) <= 120 else major / 2.0
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    hx = (x1 - x0) / 2.0 + span * margin
    hy = (y1 - y0) / 2.0 + span * margin
    gx0, gx1 = math.floor((cx - hx) / major) * major, math.ceil((cx + hx) / major) * major
    gy0, gy1 = math.floor((cy - hy) / major) * major, math.ceil((cy + hy) / major) * major
    return dict(x0=gx0, x1=gx1, y0=gy0, y1=gy1, major=major, minor=minor)


def grid_segments(g: dict, step: float, z: float, skip: Optional[float] = None) -> np.ndarray:
    """GL_LINES vertices of a grid with `step` over plate g at height z (lines on multiples of `skip` left out)."""
    out = []
    x0, x1, y0, y1 = g["x0"], g["x1"], g["y0"], g["y1"]
    nx = int(round((x1 - x0) / step))
    ny = int(round((y1 - y0) / step))
    for i in range(nx + 1):
        x = x0 + i * step
        if skip and abs((x / skip) - round(x / skip)) < 1e-6:
            continue
        out += [(x, y0, z), (x, y1, z)]
    for j in range(ny + 1):
        y = y0 + j * step
        if skip and abs((y / skip) - round(y / skip)) < 1e-6:
            continue
        out += [(x0, y, z), (x1, y, z)]
    return np.asarray(out, dtype=np.float32).reshape(-1, 3)


__all__ = ["PlanData", "LayerGeom", "BuildupBuffers", "ModelData", "model_data", "shading_normals", "plate_grid",
           "grid_segments", "view_colors", "mix", "fmt_um", "fmt_num", "nice_step", "concat_nan", "sev_str",
           "GL_MAX_VERTICES", "PLAY_STEP_S", "PLAY_MAX_STEPS"]
