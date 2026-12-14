"""
ajslice.calib_images.tilt — heights and leans of columns from a TILT VIEW: an image taken from above at a tilt β from
the substrate normal (a tilted microscope stage), solved from the design's own grid of feature bases.

The model (orthographic, square pixels, a flat substrate `[ASSUMED]`): a point (x, y, z) µm — x, y on the substrate as
designed, z up — appears at

    p = A·(x, y) + c·z + t        (px; image x right, y down)

A (2 × 2) and t come from an affine fit of the bases (z = 0) to their design positions.  The rows of the 2 × 3 matrix
[A | c] are a camera's first two axes times one scale s (px per µm), so [A | c]·[A | c]ᵀ = s²·I: s² is the larger
eigenvalue of A·Aᵀ, cos² β = smaller / larger, and c = ±√(λmax − λmin) × the eigenvector of the smaller.  The image of
the vertical follows from the grid alone; its sign is not seen in a grid (tilted either way it looks the same), so it
is taken from the tips when there are some (columns stand up from the substrate), else as image-up `[ASSUMED]`.  The
tilt is solved, never read from a label on the image.

A column from its base b and tip T (px): T − b = d·(A·u) + H·c, with u the lean axis on the substrate (the design's
lean direction; a column designed vertical: `lean_axis`, design +x by default `[ASSUMED]`).  H is the rise (µm), d
the run along u, and the lean from the substrate θ = atan2(H, d) (90° = vertical).  A lean across u is not seen from
one view.

Every value carries a spread, low and high: (1) random — the grid points resampled (bootstrap) and each column's own
base and tip moved by the grid's residual scatter; (2) the tilt over ± `TILT_BETA_BAND_DEG` with the grid's scale kept;
(3) the pixel aspect ± `TILT_PIXEL_ASPECT_PCT`.  The three are added in quadrature, separately below and above.

Points come from a picks file (`read_picks`: feature id, base x y, tip x y in pixels) or from the image itself
(`tilt_detect.detect_tilt_points`).  Measurements carry `source = "tilt"` (the sheet's source column), which ranks
above a side view and a screenshot (`calibration.HEIGHT_SOURCE_RANK`).  Every number is (ours).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

from .types import DesignFeature, FeatureMap, Image, ImageResult, Measurement, Overlay

#: the tilt's band for the spread: a tilt solved from the grid is taken as uncertain by this much either way (the
#: orthographic model and a flat substrate are assumed; a bootstrap of the grid alone gives a far smaller spread)
#: [ASSUMED] (ours)
TILT_BETA_BAND_DEG = 3.0
#: the pixel aspect's band for the spread (square pixels are assumed; the camera's own aspect is not known) [ASSUMED]
TILT_PIXEL_ASPECT_PCT = 1.0
#: resamplings of the grid for the random part of the spread (a fixed seed: the same points give the same spread)
TILT_BOOTSTRAP = 200
#: the confidence of a value from picked points (the user's own base and tip; shown in the review like any value)
#: [ASSUMED]
TILT_PICKED_CONFIDENCE = 0.9
#: a column whose lean axis (A·u) and the vertical (c) are closer than this in the image cannot be split into a run
#: and a rise: its values are shown, not auto-accepted [ASSUMED]
TILT_MIN_AXIS_ANGLE_DEG = 10.0

#: the colours of the tilt overlay
_C_NODE, _C_BASE, _C_TIP, _C_AXIS, _C_VERT = "#FFEB3B", "#FFEB3B", "#FF4081", "#00E5FF", "#76FF03"


# --------------------------------------------------------------------------- #
# the projection
# --------------------------------------------------------------------------- #
@dataclass
class TiltProjection:
    """An orthographic view solved from a grid of bases: p = A·(x, y) + c·z + t (x, y, z in µm, p in px)."""
    A: np.ndarray                       # 2 × 2: image of 1 µm along design x (column 0) and design y (column 1), px
    t: np.ndarray                       # image of the design origin, px
    c: np.ndarray                       # image of 1 µm of height, px
    scale_px_per_um: float
    beta_deg: float                     # the tilt from the substrate normal (0 = seen from straight above)
    azimuth_deg: float                  # the viewing direction across the substrate, ° from design +x, counter-clockwise
    rms_px: float                       # the grid's residual (0 with exactly three points)
    n_points: int
    point_ids: list = field(default_factory=list)
    residuals_px: list = field(default_factory=list)
    vertical_from: str = "image up [ASSUMED]"
    mirrored: bool = False              # the grid appears mirrored (or seen from below)
    notes: list = field(default_factory=list)

    def to_image(self, x_um, y_um, z_um=0.0) -> np.ndarray:
        """Image point(s) px of design point(s) (µm)."""
        x, y, z = (np.asarray(v, float) for v in (x_um, y_um, z_um))
        px = self.A[0, 0] * x + self.A[0, 1] * y + self.c[0] * z + self.t[0]
        py = self.A[1, 0] * x + self.A[1, 1] * y + self.c[1] * z + self.t[1]
        return np.stack([px, py], axis=-1)

    @property
    def vertical_deg(self) -> float:
        """The image direction of the vertical, ° from image-up, clockwise positive."""
        return float(math.degrees(math.atan2(self.c[0], -self.c[1]))) if np.any(self.c) else float("nan")

    @property
    def um_per_px(self) -> float:
        return 1.0 / self.scale_px_per_um

    def as_dict(self) -> dict:
        return {"model": "orthographic, square pixels, flat substrate [ASSUMED]",
                "scale_px_per_um": round(self.scale_px_per_um, 6), "um_per_px": round(self.um_per_px, 5),
                "beta_from_normal_deg": round(self.beta_deg, 3), "azimuth_deg": round(self.azimuth_deg, 2),
                "vertical_image_deg": round(self.vertical_deg, 2), "vertical_from": self.vertical_from,
                "A_px_per_um": np.round(self.A, 6).tolist(), "c_px_per_um": np.round(self.c, 6).tolist(),
                "t_px": np.round(self.t, 3).tolist(), "rms_px": round(self.rms_px, 3), "n_points": self.n_points,
                "residuals_px": {i: round(float(r), 2) for i, r in zip(self.point_ids, self.residuals_px)},
                "mirrored": self.mirrored, "notes": list(self.notes)}


def _decompose(A: np.ndarray, up: Sequence[float]) -> tuple:
    """(s, β deg, c) of an affine grid A: the scale, the tilt and the image of the vertical (sign: along `up`)."""
    Q = A @ A.T
    w, V = np.linalg.eigh(Q)
    w0, w1 = float(max(w[0], 0.0)), float(w[1])
    if w1 <= 0.0:
        raise ValueError("the grid's image is degenerate (all bases on one point)")
    s = math.sqrt(w1)
    beta = math.degrees(math.acos(min(1.0, math.sqrt(w0 / w1))))
    c = math.sqrt(max(w1 - w0, 0.0)) * V[:, 0]
    if float(np.dot(c, np.asarray(up, float))) < 0.0:
        c = -c
    return s, beta, c


def _azimuth(A: np.ndarray, c: np.ndarray, s: float) -> float:
    r1 = np.array([A[0, 0], A[0, 1], c[0]]) / s
    r2 = np.array([A[1, 0], A[1, 1], c[1]]) / s
    r3 = np.cross(r1, r2)                               # the viewing direction (into the scene)
    if math.hypot(r3[0], r3[1]) < 1e-9:
        return float("nan")
    return float(math.degrees(math.atan2(r3[1], r3[0])))


def solve_projection(design_xy_um, image_xy_px, *, ids: Optional[Sequence[str]] = None,
                     up: Sequence[float] = (0.0, -1.0)) -> TiltProjection:
    """The orthographic view from ≥ 3 bases (design (x, y) µm on the substrate ↔ image px), not all on one line.
    `up`: the image direction the vertical's sign follows (image-up by default; `measure_tilt` takes it from the tips).
    Raises ValueError on too few or collinear points."""
    D = np.asarray(design_xy_um, float).reshape(-1, 2)
    P = np.asarray(image_xy_px, float).reshape(-1, 2)
    if len(D) != len(P):
        raise ValueError("design and image points differ in number")
    if len(D) < 3:
        raise ValueError(f"a tilt view needs the bases of at least 3 features (got {len(D)})")
    X = np.column_stack([D, np.ones(len(D))])
    if np.linalg.matrix_rank(X, tol=1e-6 * max(1.0, float(np.abs(D).max()))) < 3:
        raise ValueError("the bases given lie on one line: give at least one base off that line (another row)")
    M, *_ = np.linalg.lstsq(X, P, rcond=None)
    A = M[:2].T.copy()
    t = M[2].copy()
    res = np.linalg.norm(X @ M - P, axis=1)
    rms = float(math.sqrt(np.mean(res ** 2))) if len(D) > 3 else 0.0
    s, beta, c = _decompose(A, up)
    notes = []
    if len(D) == 3:
        notes.append("three bases: an exact fit, no residual to judge it by")
    if beta < 1.0:
        notes.append(f"seen from (almost) straight above (tilt {beta:.2f}°): heights cannot be read from this view")
    mirrored = bool(np.linalg.det(A) > 0)
    if mirrored:
        notes.append("the grid appears mirrored (or seen from below): check the design's orientation [VERIFY]")
    return TiltProjection(A, t, c, s, beta, _azimuth(A, c, s), rms, len(D),
                          list(ids) if ids is not None else [str(i) for i in range(len(D))],
                          [float(r) for r in res], notes=notes, mirrored=mirrored)


def _flip_vertical(p: TiltProjection, why: str) -> TiltProjection:
    c = -p.c
    return TiltProjection(p.A, p.t, c, p.scale_px_per_um, p.beta_deg, _azimuth(p.A, c, p.scale_px_per_um), p.rms_px,
                          p.n_points, p.point_ids, p.residuals_px, why, p.mirrored, list(p.notes))


def rise_and_run(proj: TiltProjection, base_px, tip_px, lean_axis=(1.0, 0.0), c: Optional[np.ndarray] = None) -> tuple:
    """(run d µm along the lean axis, rise H µm, lean θ ° from the substrate, angle between A·u and c in the image °)
    of one column from its base and tip (px).  `c` replaces the projection's vertical (the β band)."""
    u = np.asarray(lean_axis, float)
    u = u / (np.linalg.norm(u) or 1.0)
    au = proj.A @ u
    cc = proj.c if c is None else np.asarray(c, float)
    M = np.column_stack([au, cc])
    sep = abs(math.degrees(math.atan2(au[0] * cc[1] - au[1] * cc[0], float(np.dot(au, cc)))))
    sep = min(sep, 180.0 - sep)
    delta = np.asarray(tip_px, float) - np.asarray(base_px, float)
    try:
        d, h = np.linalg.solve(M, delta)
    except np.linalg.LinAlgError:
        return float("nan"), float("nan"), float("nan"), sep
    return float(d), float(h), float(math.degrees(math.atan2(h, d))), sep


# --------------------------------------------------------------------------- #
# points: picks and features
# --------------------------------------------------------------------------- #
@dataclass
class TiltPick:
    """A column's base and tip in an image (px).  `points`: "picked" (a picks file) or "detected" (the image)."""
    feature_id: str
    base_px: tuple
    tip_px: Optional[tuple] = None
    image: str = ""
    points: str = "picked"
    confidence: Optional[float] = None  # detected points: the detector's own; picked: TILT_PICKED_CONFIDENCE
    notes: list = field(default_factory=list)
    grid_ok: bool = True                # False: a detected base that failed a check stays out of the grid fit


_YES = ("1", "yes", "y", "true", "t", "x")


def _pair(s: str) -> Optional[tuple]:
    toks = [t for t in re.split(r"[;\s|/]+", str(s).strip().strip('"()[]')) if t]
    if len(toks) != 2:
        return None
    try:
        return (float(toks[0]), float(toks[1]))
    except ValueError:
        return None


def _num(s) -> Optional[float]:
    try:
        v = float(str(s).strip())
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def read_picks(path: Union[str, Path, None] = None, *, text: Optional[str] = None) -> list:
    """Picked points from a CSV (or `text`): one row per column with a header naming
    - the feature: `feature_id` (or `feature`, `id`), or `column` + `row` (joined: "C0" + "R2" → "C0R2");
    - the base: `base_x` + `base_y`, or `base_px` / `base` as "x;y"; the tip likewise (`tip_x` + `tip_y`, `tip_px`);
      a row without a tip gives a base for the grid only;
    - optional: `image` (which image the row belongs to), `use` (yes / no: a row marked no is skipped).
    Pixels: x right, y down, from the image's top-left corner.  Returns [TiltPick].  Raises ValueError naming a
    missing column or an unreadable row."""
    if text is None:
        if path is None:
            raise ValueError("read_picks: give a path or the text")
        text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        return []
    keys = {k.strip().lower(): k for k in rows[0].keys() if k is not None}

    def col(*names):
        for n in names:
            if n in keys:
                return keys[n]
        return None
    k_id, k_col, k_row = col("feature_id", "feature", "id"), col("column", "col"), col("row")
    k_bx, k_by, k_b = col("base_x"), col("base_y"), col("base_px", "base")
    k_tx, k_ty, k_t = col("tip_x"), col("tip_y"), col("tip_px", "tip")
    k_img, k_use = col("image", "file"), col("use")
    if k_id is None and not (k_col and k_row):
        raise ValueError("picks: no feature column (feature_id, or column + row)")
    if not ((k_bx and k_by) or k_b):
        raise ValueError("picks: no base column (base_x + base_y, or base_px as \"x;y\")")
    out = []
    for i, r in enumerate(rows, start=2):
        if k_use and str(r.get(k_use, "")).strip() and str(r.get(k_use)).strip().lower() not in _YES:
            continue
        fid = (str(r.get(k_id, "")).strip() if k_id else
               f"{str(r.get(k_col, '')).strip()}{str(r.get(k_row, '')).strip()}")
        if not fid:
            continue
        if k_bx and k_by:
            bx, by = _num(r.get(k_bx)), _num(r.get(k_by))
            base = (bx, by) if bx is not None and by is not None else None
        else:
            base = _pair(r.get(k_b, ""))
        if base is None:
            raise ValueError(f"picks line {i} ({fid}): the base is not two numbers")
        tip = None
        if k_tx and k_ty:
            tx, ty = _num(r.get(k_tx)), _num(r.get(k_ty))
            tip = (tx, ty) if tx is not None and ty is not None else None
        elif k_t:
            tip = _pair(r.get(k_t, ""))
        out.append(TiltPick(fid, base, tip, str(r.get(k_img, "")).strip() if k_img else "", "picked"))
    return out


def picks_for_image(picks: Sequence[TiltPick], image_name: str) -> list:
    """The picks of one image: rows naming the image (file name or stem); rows naming no image apply to every image."""
    stem = Path(image_name).stem
    return [p for p in picks if not p.image or p.image == image_name or Path(p.image).stem == stem]


def lean_axis_of(f: DesignFeature, default: Sequence[float] = (1.0, 0.0)) -> tuple:
    """(unit lean axis on the substrate, "design" | "assumed"): a leaning column's own direction; a column designed
    vertical (or a pillar): `default` [ASSUMED]."""
    if f.paths_mm and len(f.paths_mm[0]) >= 2 and f.group in ("angle", "column"):
        (x0, y0), (x1, y1) = f.paths_mm[0][0][:2], f.paths_mm[0][-1][:2]
        L = math.hypot(x1 - x0, y1 - y0)
        if L > 1e-9:
            return ((x1 - x0) / L, (y1 - y0) / L), "design"
    if abs(f.lean_dx_mm or 0.0) > 1e-12:
        return ((1.0 if f.lean_dx_mm > 0 else -1.0), 0.0), "design"
    u = np.asarray(default, float)
    u = u / (np.linalg.norm(u) or 1.0)
    return (float(u[0]), float(u[1])), "assumed"


_RE_ROWID = re.compile(r"^(.+?)R\d+$")


def column_of(fm: FeatureMap, fid: str) -> str:
    """The column a feature belongs to (a drop-column map's "C3R2" → "C3"; a coupon feature is its own column)."""
    if fm.kind == "columns":
        m = _RE_ROWID.match(fid)
        if m:
            return m.group(1)
    return fid


# --------------------------------------------------------------------------- #
# the design: any ajslice .lsp with drop columns, or a calibration coupon
# --------------------------------------------------------------------------- #
def pillar_columns_map(path: Union[str, Path]) -> FeatureMap:
    """The drop columns of any ajslice `.lsp` (one Arc per column per layer; a pillar grid, a sweep, a lattice) as a
    feature map of kind "columns": a column = the Arcs of one AutoCAD layer chained from layer to layer (nearest centre,
    a layer apart).  Ids: the layer name without "PILLAR_", and when several columns share a layer, "R<j>" after it in
    the order of their base y then x ("PILLAR_C3" → C3R0, C3R1, …).  The base is the first layer's centre; the lean
    the step per layer from the first to the last.  Group "column": these rows are a per-feature table, not input to
    the coupon fit (a design's layer count need not be the printed one)."""
    from .design import _parse_entities
    p = Path(path)
    raw = p.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    ents, facts = _parse_entities(text)
    arcs = [(k, layer, d) for k, layer, kind, d in ents if kind == "arc"]
    if not arcs:
        raise ValueError(f"{p.name}: no drop columns (Arcs) in the file")
    lh = facts.get("layer_height_um")
    cols: list = []                                    # [layer, [(k, x, y, r)]]
    active: dict = {}                                  # (layer, ix, iy) → [column index]
    cell = 0.05                                        # mm: a chain step is far smaller (a lean of < 50 µm per layer)

    def key(layer, x, y):
        return (layer, int(math.floor(x / cell)), int(math.floor(y / cell)))
    for k, layer, (x, y, r) in arcs:
        best, bd = None, None
        kx, ky = int(math.floor(x / cell)), int(math.floor(y / cell))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for ci in active.get((layer, kx + dx, ky + dy), ()):
                    kk, xx, yy, _ = cols[ci][1][-1]
                    if not (1 <= k - kk <= 3):
                        continue
                    d = math.hypot(xx - x, yy - y)
                    if d <= cell and (bd is None or d < bd):
                        best, bd = ci, d
        if best is None:
            cols.append([layer, [(k, x, y, r)]])
            best = len(cols) - 1
        else:
            kk, xx, yy, _ = cols[best][1][-1]
            lst = active.get(key(layer, xx, yy))
            if lst and best in lst:
                lst.remove(best)
            cols[best][1].append((k, x, y, r))
        active.setdefault(key(layer, x, y), []).append(best)
    by_layer: dict = {}
    for layer, pts in cols:
        by_layer.setdefault(layer, []).append(pts)
    feats: list = []
    used: set = set()
    for layer in sorted(by_layer, key=lambda s: (len(s), s)):
        tag = layer[len("PILLAR_"):] if layer.upper().startswith("PILLAR_") and len(layer) > 7 else layer
        lst = sorted(by_layer[layer], key=lambda pts: (round(pts[0][2], 6), round(pts[0][1], 6)))
        for j, pts in enumerate(lst):
            fid = tag if len(lst) == 1 else f"{tag}R{j}"
            while fid in used:
                fid += "'"
            used.add(fid)
            k0, x0, y0, r0 = pts[0]
            k1, x1, y1, _ = pts[-1]
            n = len(pts)
            step = math.hypot(x1 - x0, y1 - y0) / max(1, k1 - k0)
            ang = None
            if lh:
                ang = 90.0 if step < 1e-9 else math.degrees(math.atan2(lh / 1000.0, step))
            design = (f"drop column on {layer}, {n} layers, lean {step * 1000:.4g} µm per layer"
                      + (f" ({ang:.1f}° at the file's {lh:g} µm layer height)" if ang is not None else ""))
            feats.append(DesignFeature(fid, "column", n, (x0, y0), [[(x0, y0), (x1, y1)]], radius_mm=r0,
                                       lean_dx_mm=(x1 - x0) / max(1, k1 - k0), design=design,
                                       value=None if ang is None else round(ang, 2)))
    sha = hashlib.sha256(raw).hexdigest()
    return FeatureMap(name=p.stem, source=f"lsp:{p.name} (sha256 {sha[:12]}…), drop columns", features=feats,
                      kind="columns", layer_height_um=lh,
                      notes=[f"{len(feats)} drop column(s) from the Arcs of {p.name}; base = the first layer's centre"])


def tilt_feature_map(source: Union[str, Path, None], profile=None) -> FeatureMap:
    """The design for a tilt view: a calibration coupon (`.lsp` with CAL_* layers, "auto", "joint", a .json) through
    `design.load_feature_map`; any other ajslice `.lsp` → its drop columns (`pillar_columns_map`)."""
    from .design import load_feature_map
    if source is None or str(source).strip().lower() in ("auto", "joint") or Path(str(source)).suffix.lower() == ".json":
        return load_feature_map(source, profile)
    p = Path(source)
    head = p.read_bytes()
    if b'"CAL_' in head:
        return load_feature_map(p, profile)
    return pillar_columns_map(p)


# --------------------------------------------------------------------------- #
# per feature, with the spread
# --------------------------------------------------------------------------- #
@dataclass
class Spread:
    """A value with its spread: `lo` below and `hi` above (≥ 0, the three parts in quadrature), and the parts."""
    value: float
    lo: float
    hi: float
    sd_random: float
    beta: tuple                         # change at (β − band, β + band)
    aspect: tuple                       # change at (aspect + p, aspect − p)

    def covers(self, x: float, k: float = 1.0) -> bool:
        return self.value - k * self.lo <= x <= self.value + k * self.hi

    def as_dict(self, nd: int = 2) -> dict:
        r = lambda v: None if v is None or not math.isfinite(v) else round(float(v), nd)
        return {"value": r(self.value), "lo": r(self.lo), "hi": r(self.hi), "sd_random": r(self.sd_random),
                "beta_band": [r(v) for v in self.beta], "aspect_band": [r(v) for v in self.aspect]}


def _spread(v0: float, samples: np.ndarray, sys_deltas: Sequence[float]) -> Spread:
    s = samples[np.isfinite(samples)]
    sd = float(np.std(s, ddof=1)) if len(s) >= 2 else 0.0
    neg = [min(0.0, d) for d in sys_deltas if math.isfinite(d)]
    pos = [max(0.0, d) for d in sys_deltas if math.isfinite(d)]
    lo = math.sqrt(sd ** 2 + sum(d * d for d in neg))
    hi = math.sqrt(sd ** 2 + sum(d * d for d in pos))
    sd4 = tuple(sys_deltas) + (float("nan"),) * 4
    return Spread(float(v0), lo, hi, sd, (sd4[0], sd4[1]), (sd4[2], sd4[3]))


@dataclass
class FeatureTilt:
    """One column on one tilt view."""
    feature_id: str
    column: str
    image: str
    base_px: tuple
    tip_px: tuple
    points: str                         # "picked" | "detected"
    lean_axis: tuple
    lean_axis_from: str                 # "design" | "assumed"
    rise_um: Spread
    run_um: Spread
    lean_deg: Spread
    axis_angle_deg: float               # the angle between the lean axis and the vertical in the image
    confidence: float
    notes: list = field(default_factory=list)

    def as_row(self) -> dict:
        r = lambda v, nd=1: "" if v is None or not math.isfinite(v) else f"{v:.{nd}f}"
        return {"image": self.image, "feature_id": self.feature_id, "column": self.column, "points": self.points,
                "base_x_px": r(self.base_px[0]), "base_y_px": r(self.base_px[1]),
                "tip_x_px": r(self.tip_px[0]), "tip_y_px": r(self.tip_px[1]),
                "rise_um": r(self.rise_um.value), "rise_lo_um": r(self.rise_um.lo), "rise_hi_um": r(self.rise_um.hi),
                "run_um": r(self.run_um.value), "run_lo_um": r(self.run_um.lo), "run_hi_um": r(self.run_um.hi),
                "lean_deg": r(self.lean_deg.value, 2), "lean_lo_deg": r(self.lean_deg.lo, 2),
                "lean_hi_deg": r(self.lean_deg.hi, 2), "lean_axis": f"{self.lean_axis[0]:.3f};{self.lean_axis[1]:.3f}",
                "lean_axis_from": self.lean_axis_from, "confidence": f"{self.confidence:.2f}",
                "notes": " | ".join(self.notes)}


@dataclass
class TiltResult:
    """One tilt view solved: the projection, every column with a tip, and the spread settings."""
    image: str
    projection: TiltProjection
    features: list                      # [FeatureTilt]
    beta_sd_deg: float                  # the random part of the tilt's spread (bootstrap)
    scale_sd_px_per_um: float
    settings: dict
    notes: list = field(default_factory=list)
    picks: list = field(default_factory=list)          # [TiltPick] used (bases for the grid, tips for the columns)
    comparison: list = field(default_factory=list)     # detected vs picked offsets (px), when both were given

    def columns(self) -> list:
        """Per column: n, mean / sd of the lean and the rise over its features on this view."""
        return column_summary(self.features)

    def as_dict(self) -> dict:
        return {"image": self.image, "projection": self.projection.as_dict(),
                "beta_sd_deg": round(self.beta_sd_deg, 3), "scale_sd_px_per_um": round(self.scale_sd_px_per_um, 6),
                "settings": dict(self.settings), "notes": list(self.notes), "columns": self.columns(),
                "features": [{"feature_id": f.feature_id, "column": f.column, "points": f.points,
                              "base_px": [round(v, 2) for v in f.base_px], "tip_px": [round(v, 2) for v in f.tip_px],
                              "rise_um": f.rise_um.as_dict(1), "run_um": f.run_um.as_dict(1),
                              "lean_deg": f.lean_deg.as_dict(2), "lean_axis": list(f.lean_axis),
                              "lean_axis_from": f.lean_axis_from, "axis_angle_deg": round(f.axis_angle_deg, 1),
                              "confidence": f.confidence, "notes": list(f.notes)} for f in self.features],
                "comparison": list(self.comparison)}


def column_summary(features: Sequence[FeatureTilt]) -> list:
    """[{column, n, lean_mean_deg, lean_sd_deg, rise_mean_um, rise_sd_um, run_mean_um}] in first-seen order."""
    by: dict = {}
    for f in features:
        by.setdefault(f.column, []).append(f)
    out = []
    for col, fs in by.items():
        th = np.array([f.lean_deg.value for f in fs], float)
        h = np.array([f.rise_um.value for f in fs], float)
        d = np.array([f.run_um.value for f in fs], float)
        sd = lambda a: round(float(np.std(a, ddof=1)), 2) if len(a) >= 2 else None
        out.append({"column": col, "n": len(fs), "lean_mean_deg": round(float(np.mean(th)), 2), "lean_sd_deg": sd(th),
                    "rise_mean_um": round(float(np.mean(h)), 1), "rise_sd_um": sd(h),
                    "run_mean_um": round(float(np.mean(d)), 1)})
    return out


def measure_tilt(picks: Sequence[TiltPick], feature_map: FeatureMap, *, image: str = "",
                 fit_ids: Optional[Sequence[str]] = None, lean_axis: Sequence[float] = (1.0, 0.0),
                 beta_band_deg: Optional[float] = None, aspect_pct: Optional[float] = None,
                 n_boot: Optional[int] = None, seed: int = 0) -> TiltResult:
    """Solve one tilt view from its points and measure every column that has a tip.

    picks          [TiltPick]: a base for every feature that joins the grid fit; a tip for every column measured.
    fit_ids        only these features' bases enter the grid fit (default: every base given, except detected bases
                   that failed a check).
    lean_axis      the lean axis of a column designed vertical (design +x by default [ASSUMED]).
    beta_band_deg, aspect_pct, n_boot, seed: the spread (defaults TILT_BETA_BAND_DEG, TILT_PIXEL_ASPECT_PCT,
                   TILT_BOOTSTRAP; the seed fixes the resampling).
    Raises ValueError when fewer than three bases of the design are given."""
    band = TILT_BETA_BAND_DEG if beta_band_deg is None else float(beta_band_deg)
    ap = TILT_PIXEL_ASPECT_PCT if aspect_pct is None else float(aspect_pct)
    nb = TILT_BOOTSTRAP if n_boot is None else int(n_boot)
    notes: list = []
    known = set(feature_map.ids())
    good = []
    for p in picks:
        if p.feature_id not in known:
            notes.append(f"{p.feature_id}: not a feature of the design — left out")
            continue
        good.append(p)
    if len({p.feature_id for p in good}) < len(good):
        seen, uniq = set(), []
        for p in good:
            if p.feature_id in seen:
                notes.append(f"{p.feature_id}: given twice — the first is used")
                continue
            seen.add(p.feature_id)
            uniq.append(p)
        good = uniq
    # the grid: every base given (or those of `fit_ids`), except detected bases that failed a check
    grid = [p for p in good if (fit_ids is None or p.feature_id in set(fit_ids)) and p.grid_ok]
    D = np.array([np.asarray(feature_map.get(p.feature_id).xy_mm[:2], float) * 1000.0 for p in grid]).reshape(-1, 2)
    P = np.array([p.base_px for p in grid], float).reshape(-1, 2)
    ids = [p.feature_id for p in grid]
    proj = solve_projection(D, P, ids=ids)
    cols = [p for p in good if p.tip_px is not None]
    axes = {}
    for p in cols:
        axes[p.feature_id] = lean_axis_of(feature_map.get(p.feature_id), lean_axis)
    # the vertical's sign from the tips: columns stand up from the substrate
    if cols:
        hs = [rise_and_run(proj, p.base_px, p.tip_px, axes[p.feature_id][0])[1] for p in cols]
        hs = [h for h in hs if math.isfinite(h)]
        if hs and float(np.median(hs)) < 0:
            proj = _flip_vertical(proj, "the tips (columns stand up)")
        else:
            proj.vertical_from = "the tips (columns stand up)" if hs else proj.vertical_from
    if len(grid) > 3:
        worst = sorted(zip(proj.residuals_px, ids), reverse=True)[:3]
        notes.append("largest grid residuals: " + ", ".join(f"{i} {r:.1f} px" for r, i in worst))
    # --- the spread ---
    rng = np.random.default_rng(int(seed))
    sig = proj.rms_px / math.sqrt(2.0) if proj.n_points > 3 else 0.0
    nom = {p.feature_id: rise_and_run(proj, p.base_px, p.tip_px, axes[p.feature_id][0]) for p in cols}
    boot = {p.feature_id: [] for p in cols}
    betas, scales = [], []
    n = len(grid)
    for _ in range(nb):
        idx = rng.integers(0, n, n)
        try:
            pb = solve_projection(D[idx], P[idx])
        except ValueError:
            continue
        if float(np.dot(pb.c, proj.c)) < 0:
            pb = _flip_vertical(pb, proj.vertical_from)
        betas.append(pb.beta_deg)
        scales.append(pb.scale_px_per_um)
        for p in cols:
            b = np.asarray(p.base_px, float) + rng.normal(0.0, sig, 2)
            t = np.asarray(p.tip_px, float) + rng.normal(0.0, sig, 2)
            boot[p.feature_id].append(rise_and_run(pb, b, t, axes[p.feature_id][0])[:3])
    beta_sys = {}
    chat = proj.c / (np.linalg.norm(proj.c) or 1.0)
    for sgn in (-1.0, 1.0):
        b2 = min(89.9, max(0.1, proj.beta_deg + sgn * band))
        cb = chat * proj.scale_px_per_um * math.sin(math.radians(b2))
        beta_sys[sgn] = {p.feature_id: rise_and_run(proj, p.base_px, p.tip_px, axes[p.feature_id][0], cb)[:3]
                         for p in cols}
    asp_sys = {}
    for f in (1.0 + ap / 100.0, 1.0 - ap / 100.0):
        S = np.array([1.0, f])
        try:
            pa = solve_projection(D, P * S)
        except ValueError:
            asp_sys[f] = {}
            continue
        if float(np.dot(pa.c, proj.c)) < 0:
            pa = _flip_vertical(pa, proj.vertical_from)
        asp_sys[f] = {p.feature_id: rise_and_run(pa, np.asarray(p.base_px) * S, np.asarray(p.tip_px) * S,
                                                 axes[p.feature_id][0])[:3] for p in cols}
    feats = []
    for p in cols:
        fid = p.feature_id
        d0, h0, th0, sep = nom[fid]
        bs = np.array(boot[fid], float).reshape(-1, 3)
        parts = []
        for j in range(3):
            v0 = (d0, h0, th0)[j]
            sysd = [beta_sys[-1.0][fid][j] - v0, beta_sys[1.0][fid][j] - v0]
            sysd += [asp_sys.get(f, {}).get(fid, (float("nan"),) * 3)[j] - v0
                     for f in (1.0 + ap / 100.0, 1.0 - ap / 100.0)]
            parts.append(_spread(v0, bs[:, j] if len(bs) else np.array([]), sysd))
        conf = p.confidence if p.confidence is not None else TILT_PICKED_CONFIDENCE
        fnotes = list(p.notes)
        if sep < TILT_MIN_AXIS_ANGLE_DEG:
            conf = min(conf, 0.4)
            fnotes.append(f"the lean axis and the vertical are {sep:.0f}° apart in this view: run and rise cannot be "
                          "told apart well — not auto-accepted")
        ax, axfrom = axes[fid]
        if axfrom == "assumed":
            fnotes.append(f"designed vertical: lean read along ({ax[0]:.2f}, {ax[1]:.2f}) on the substrate [ASSUMED]")
        feats.append(FeatureTilt(fid, column_of(feature_map, fid), image, tuple(map(float, p.base_px)),
                                 tuple(map(float, p.tip_px)), p.points, ax, axfrom, parts[1], parts[0], parts[2],
                                 sep, round(float(conf), 2), fnotes))
    settings = {"beta_band_deg": band, "aspect_pct": ap, "n_boot": nb, "seed": int(seed),
                "point_scatter_px": round(sig, 3), "lean_axis_default": list(map(float, lean_axis)),
                "grid_features": ids}
    return TiltResult(image, proj, feats, float(np.std(betas, ddof=1)) if len(betas) > 1 else 0.0,
                      float(np.std(scales, ddof=1)) if len(scales) > 1 else 0.0, settings, notes, list(good))


# --------------------------------------------------------------------------- #
# measurements, overlay, the image route and the tables
# --------------------------------------------------------------------------- #
def _method(res: TiltResult, f: FeatureTilt) -> str:
    pr = res.projection
    return (f"tilt view: orthographic projection solved from {pr.n_points} grid bases (tilt {pr.beta_deg:.2f}° from "
            f"the normal, {pr.scale_px_per_um:.4f} px/µm, rms {pr.rms_px:.1f} px); rise and lean from the {f.points} "
            f"base and tip; spread: grid bootstrap, tilt ±{res.settings['beta_band_deg']:g}°, pixel aspect "
            f"±{res.settings['aspect_pct']:g} %")


def to_measurements(res: TiltResult, feature_map: FeatureMap, img: Optional[Image] = None) -> list:
    """Each column's rise (`height`, µm) and lean from the substrate (`lean`, °) as Measurements with source "tilt",
    for the measurement sheet; on a coupon also `stands` for the angle columns (the rise against the steepest
    column's, `measure_more.STAND_HEIGHT_RATIO`, as a side view judges it)."""
    from .measure_more import STAND_HEIGHT_RATIO
    name = img.name if img is not None else res.image
    sha = img.sha256 if img is not None else ""
    out = []
    groups = {f.id: f.group for f in feature_map.features}
    angle_rises = {f.feature_id: f.rise_um.value for f in res.features if groups.get(f.feature_id) == "angle"}
    ref_id = None
    if angle_rises:
        vals = {fid: (feature_map.get(fid).value or 0.0) for fid in angle_rises}
        ref_id = max(vals, key=lambda k: vals[k])
    for f in res.features:
        ov = Overlay()
        ov.lines.append((f.base_px, f.tip_px, _C_AXIS, f.feature_id))
        ov.points.append((f.base_px, _C_BASE, ""))
        ov.points.append((f.tip_px, _C_TIP, ""))
        ov.text.append(((f.tip_px[0] - 10, f.tip_px[1] - 26), f.feature_id, _C_AXIS))
        common = {"base_px": [round(v, 2) for v in f.base_px], "tip_px": [round(v, 2) for v in f.tip_px],
                  "points": f.points, "beta_deg": round(res.projection.beta_deg, 3),
                  "scale_px_per_um": round(res.projection.scale_px_per_um, 6), "rms_px": round(res.projection.rms_px, 2),
                  "lean_axis": list(f.lean_axis), "axis_angle_deg": round(f.axis_angle_deg, 1),
                  "run_um": round(f.run_um.value, 1), "group": groups.get(f.feature_id, "")}
        notes = ["orthographic view, square pixels and a flat substrate [ASSUMED]"] + list(f.notes)
        mh = Measurement(f.feature_id, "height", round(f.rise_um.value, 1), "µm", f.confidence, _method(res, f), name,
                         sha, "tilt", ov, dict(common, rise_lo_um=round(f.rise_um.lo, 1),
                                               rise_hi_um=round(f.rise_um.hi, 1),
                                               rise_sd_random_um=round(f.rise_um.sd_random, 1)),
                         notes + [f"rise {f.rise_um.value:.0f} µm (−{f.rise_um.lo:.0f} / +{f.rise_um.hi:.0f})"],
                         source="tilt")
        ml = Measurement(f.feature_id, "lean", round(f.lean_deg.value, 1), "°", f.confidence, _method(res, f), name,
                         sha, "tilt", Overlay(), dict(common, lean_lo_deg=round(f.lean_deg.lo, 2),
                                                      lean_hi_deg=round(f.lean_deg.hi, 2),
                                                      lean_sd_random_deg=round(f.lean_deg.sd_random, 2)),
                         notes + [f"lean {f.lean_deg.value:.1f}° from the substrate (−{f.lean_deg.lo:.1f} / "
                                  f"+{f.lean_deg.hi:.1f})"], source="tilt")
        out += [mh, ml]
        if ref_id is not None and groups.get(f.feature_id) == "angle":
            ref = angle_rises[ref_id]
            ratio = f.rise_um.value / ref if ref > 0 else float("nan")
            ok = bool(math.isfinite(ratio) and ratio >= STAND_HEIGHT_RATIO)
            out.append(Measurement(f.feature_id, "stands", ok, "yes/no", f.confidence if math.isfinite(ratio) else 0.0,
                                   f"stands = rise ≥ {STAND_HEIGHT_RATIO:.0%} of the steepest column's ({ref_id}, "
                                   f"{ref:.0f} µm) on the same tilt view", name, sha, "tilt", Overlay(),
                                   dict(common, height_ratio=round(ratio, 3) if math.isfinite(ratio) else None,
                                        reference=ref_id), list(notes), source="tilt"))
    return out


def tilt_overlay(res: TiltResult, feature_map: FeatureMap, img: Optional[Image] = None) -> Overlay:
    """The grid as solved (a ring at every design base in view), the grid bases used (filled), and the image of the
    vertical (an arrow of 100 µm at the first base)."""
    ov = Overlay()
    pr = res.projection
    W, H = (img.width, img.height) if img is not None else (None, None)
    for f in feature_map.features:
        q = pr.to_image(f.xy_mm[0] * 1000.0, f.xy_mm[1] * 1000.0)
        if W is not None and not (0 <= q[0] < W and 0 <= q[1] < H):
            continue
        ov.circles.append(((float(q[0]), float(q[1])), 5.0, _C_NODE, ""))
    used = {p.feature_id: p for p in res.picks}
    for fid in pr.point_ids:
        p = used.get(fid)
        if p is not None:
            ov.circles.append((tuple(map(float, p.base_px)), 2.5, _C_BASE, ""))
    if pr.point_ids:
        f0 = feature_map.get(pr.point_ids[0])
        b = pr.to_image(f0.xy_mm[0] * 1000.0, f0.xy_mm[1] * 1000.0)
        top = pr.to_image(f0.xy_mm[0] * 1000.0, f0.xy_mm[1] * 1000.0, 100.0)
        ov.lines.append(((float(b[0]), float(b[1])), (float(top[0]), float(top[1])), _C_VERT, "vertical, 100 µm"))
    for row in res.comparison:
        if row.get("detected_base") and row.get("picked_base"):
            ov.lines.append((tuple(row["picked_base"]), tuple(row["detected_base"]), "#FF8F00", ""))
    return ov


def analyze_tilt(img: Image, feature_map: FeatureMap, spec: Optional[dict] = None) -> ImageResult:
    """One tilt view with its spec (an entry of the --anchors JSON with "view": "tilt"):

        {"view": "tilt",
         "picks": "picks.csv" | [{"id": "C0R0", "base": [x, y], "tip": [x, y]}, …],   # optional
         "anchors": [{"img": [x, y], "design": "C0R0"}, …],   # ≥ 3 bases: start the automatic detection from them
         "detect": true | false,       # find bases and tips on the image (default: when no picked tips are given)
         "grid": [ids],                # only these bases enter the grid fit (default: all)
         "lean_axis": [ux, uy], "beta_band_deg": 3, "aspect_pct": 1, "bootstrap": 200}

    → ImageResult with `tilt` = the TiltResult and the measurements (height, lean; source "tilt")."""
    spec = dict(spec or {})
    notes: list = []
    picks: list = []
    sp = spec.get("picks")
    if isinstance(sp, (str, Path)):
        allp = read_picks(sp)
        picks = picks_for_image(allp, img.name)
        if allp and not picks:
            names = sorted({p.image for p in allp if p.image})
            notes.append(f"picks: none for {img.name} (the file names {', '.join(names[:6])}"
                         + (" …" if len(names) > 6 else "") + ")")
    elif sp:
        for q in sp:
            if isinstance(q, TiltPick):
                picks.append(q)
            else:
                picks.append(TiltPick(str(q.get("id") or q.get("feature_id")), tuple(map(float, q["base"])),
                                      tuple(map(float, q["tip"])) if q.get("tip") is not None else None,
                                      img.name, "picked"))
    has_tips = any(p.tip_px is not None for p in picks)
    detect = spec.get("detect")
    detect = (not has_tips) if detect is None else bool(detect)
    kw = dict(fit_ids=spec.get("grid"), lean_axis=tuple(spec.get("lean_axis") or (1.0, 0.0)),
              beta_band_deg=spec.get("beta_band_deg"), aspect_pct=spec.get("aspect_pct"), n_boot=spec.get("bootstrap"))
    comparison: list = []
    used = list(picks)
    if detect:
        from .tilt_detect import detect_tilt_points, compare_points
        seed_pts = [p for p in picks]
        for a in spec.get("anchors") or []:
            seed_pts.append(TiltPick(str(a["design"]).split(":")[0], tuple(map(float, a["img"])), None, img.name,
                                     "anchor"))
        try:
            found, dnotes = detect_tilt_points(img, feature_map, seed_pts)
        except ValueError as e:
            found, dnotes = [], [f"automatic detection: {e}"]
        notes += dnotes
        comparison = compare_points(picks, found) if picks else []
        have = {p.feature_id for p in picks if p.tip_px is not None}
        bases = {p.feature_id for p in picks}
        used = list(picks) + [d for d in found if d.feature_id not in have and d.feature_id not in bases]
        # a picked base without a tip takes the detected tip
        for i, p in enumerate(used):
            if p.points == "picked" and p.tip_px is None:
                d = next((q for q in found if q.feature_id == p.feature_id and q.tip_px is not None), None)
                if d is not None:
                    used[i] = TiltPick(p.feature_id, p.base_px, d.tip_px, p.image, "picked base, detected tip",
                                       d.confidence, list(d.notes), True)
    if not used:
        return ImageResult(img, "tilt", None, None, [], [], None,
                           notes + ["tilt view: no points — give picks (feature id, base x y, tip x y) or three base "
                                    "anchors for the detection"])
    if kw["fit_ids"] is None and len({p.feature_id for p in picks}) >= 3:
        kw["fit_ids"] = [p.feature_id for p in picks]      # picked bases place the grid; detected ones are measured on it
    try:
        res = measure_tilt(used, feature_map, image=img.name, **kw)
    except ValueError as e:
        return ImageResult(img, "tilt", None, None, [], [], None, notes + [f"tilt view: {e}"])
    res.comparison = comparison
    res.notes = notes + res.notes
    ms = to_measurements(res, feature_map, img)
    pr = res.projection
    from .types import Scale
    scale = Scale(pr.um_per_px, "tilt grid", f"the grid of {pr.n_points} bases ({pr.scale_px_per_um:.4f} px/µm across "
                                             f"the tilt axis; tilt {pr.beta_deg:.2f}° from the normal)", None)
    out_notes = list(res.notes) + [f"tilt {pr.beta_deg:.2f}° ± {res.beta_sd_deg:.2f}° (random) from the normal, "
                                   f"azimuth {pr.azimuth_deg:.1f}°, grid rms {pr.rms_px:.1f} px over {pr.n_points} "
                                   f"bases; vertical from {pr.vertical_from}"]
    r = ImageResult(img, "tilt", scale, None, [], ms, None, out_notes)
    r.tilt = res
    return r


#: the per-feature table's columns
TILT_TABLE_COLUMNS = ["image", "feature_id", "column", "points", "base_x_px", "base_y_px", "tip_x_px", "tip_y_px",
                      "rise_um", "rise_lo_um", "rise_hi_um", "run_um", "run_lo_um", "run_hi_um", "lean_deg",
                      "lean_lo_deg", "lean_hi_deg", "lean_axis", "lean_axis_from", "confidence", "notes"]


def write_tilt_tables(results: Sequence, out_dir: Union[str, Path]) -> dict:
    """tilt_projection.json (per image: the projection, its spread, the columns' summary, every feature) and
    tilt_features.csv (one row per column per image) into out_dir → {"projection": path, "features": path}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tilts = [r.tilt if isinstance(r, ImageResult) else r for r in results]
    tilts = [t for t in tilts if t is not None]
    allf = [f for t in tilts for f in t.features]
    js = {"what": "tilt views solved from the design's grid (ours) — orthographic, square pixels, flat substrate "
                  "[ASSUMED]", "images": [t.as_dict() for t in tilts], "columns_all_images": column_summary(allf)}
    pj = out / "tilt_projection.json"
    pj.write_text(json.dumps(js, indent=1, ensure_ascii=False), encoding="utf-8")
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=TILT_TABLE_COLUMNS, lineterminator="\n")
    w.writeheader()
    for f in allf:
        w.writerow(f.as_row())
    pc = out / "tilt_features.csv"
    pc.write_text(buf.getvalue(), encoding="utf-8")
    return {"projection": str(pj), "features": str(pc)}


__all__ = ["FeatureTilt", "Spread", "TILT_BETA_BAND_DEG", "TILT_BOOTSTRAP", "TILT_MIN_AXIS_ANGLE_DEG",
           "TILT_PICKED_CONFIDENCE", "TILT_PIXEL_ASPECT_PCT", "TILT_TABLE_COLUMNS", "TiltPick", "TiltProjection",
           "TiltResult", "analyze_tilt", "column_of", "column_summary", "lean_axis_of", "measure_tilt",
           "picks_for_image", "pillar_columns_map", "read_picks", "rise_and_run", "solve_projection",
           "tilt_feature_map", "tilt_overlay", "to_measurements", "write_tilt_tables"]
