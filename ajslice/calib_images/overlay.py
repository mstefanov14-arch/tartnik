"""
ajslice.calib_images.overlay — the as-printed overlay: a top view of a print registered on its design by the design's
own spacing (pitch), and the differences listed per design feature.

Input: one top-view image (optical or a height-map screenshot's optical layer) and the design that was printed — a
`.lsp` the program wrote (any print: pillar arrays, paths, a sliced part, or a calibration coupon), a plan
(`BuildPlan`), or a feature-map `.json`.  `plan_map` turns it into a feature map: every drop column (one Arc per layer,
chained across the layers) is one feature at its base, with the line its centre travels along a lean; deposited paths
(LWPOLYLINEs) that touch, over all layers, are one feature.

Registration (`layout.register_layout`, extended for plans): the dark deposits found against the local substrate are
matched to the features' design positions; the scale comes from a given µm per pixel or a scale bar (searched ±6 %),
or is searched over a range; the design's own spacing then sets it (the bar is the cross-check).  An image may hold
several copies of the design (each registered on the deposits the copies before it left) or only part of it (features
outside the frame are listed as such); a placement that the image cannot tell from its mirror image, or from the
pattern shifted by one pitch, is said so — never forced.

Differences, per design feature and copy (all ours, from the image): found / missing / outside the image; the base's
offset from where the design puts it (µm, in design axes); the printed footprint's width (a streak) or diameter (a
disc) at half depth against the drawn bead at that feature's layer count (`model.bead_width_at_mm`) and against the
arc diameter; for a leaning column, the trail along the lean against the drawn step × layers.  Deposits that match no
feature are extras, with their size.  Every number names the image it comes from and carries the registration's
uncertainty.  Thresholds are registered with `ajslice.assumptions` [ASSUMED].

Nothing here changes slicing, checks or any preset.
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
from typing import Any, Optional, Union

import numpy as np

from .layout import (PLAN_GROUPS, SCALE_RANGE_UM, _candidates, _compat_matrix, _feature_arrays, _match,
                     column_travel_mm, path_extent_mm, register_layout)
from .register import path_centroid
from .types import DesignFeature, FeatureMap, Image, Overlay, Registration, Scale

# --------------------------------------------------------------------------- #
# thresholds (registered with ajslice.assumptions at the end of this module)
# --------------------------------------------------------------------------- #
#: a pixel is deposit when it is darker than this share of the local substrate brightness [ASSUMED]
DETECT_RATIO = 0.6
#: the local substrate brightness: a median over a window this many times the widest expected deposit [ASSUMED]
BACKGROUND_WINDOW_X = 4.0
#: a design feature is FOUND when a deposit of a fitting size has its reference point (a disc's or a path's centre,
#: a streak's base end) within this many design line widths of where the registration puts the feature [ASSUMED]
FOUND_TOL_LW = 1.5
#: a deposit no longer than this many times its width is a disc; longer, a streak [ASSUMED]
DISC_ASPECT_MAX = 1.6
#: another copy of the design is reported when at least this share of the first copy's matched features register on
#: the deposits the copies before it left (and at least 4) [ASSUMED]
COPY_MIN_SHARE = 0.5
#: a placement that matches within this many features of the chosen one (its mirror image, or the pattern shifted by
#: one pitch) makes the registration ambiguous [ASSUMED] (the whole-coupon fit's margin of 3, `layout`)
AMBIGUOUS_MARGIN = 3
#: deposits narrower than this many design line widths are not listed as extras (substrate texture) [ASSUMED]
EXTRA_MIN_LW = 0.5
#: a column moves at most this far (mm) from one layer to the next when its Arcs are chained into columns [ASSUMED]
CHAIN_STEP_MM = 0.025
#: layers a column may skip and still be the same column (a drop left out by growth matching) [ASSUMED]
CHAIN_GAP_LAYERS = 3
#: paths whose centre lines come this close (mm), over all layers, are one feature: one connected deposit seen from
#: above [ASSUMED] (about one line width of the presets)
PATH_JOIN_MM = 0.06

STATUS_COLOURS = {"found": "#43A047", "merged": "#FFB300", "missing": "#E53935", "outside": "#9E9E9E",
                  "extra": "#E040FB"}


# --------------------------------------------------------------------------- #
# the design: any print's feature map
# --------------------------------------------------------------------------- #
_RE_NOZZLE = re.compile(r";\s*nozzle\s+(\S+)")
_RE_SERIES = re.compile(r"^(.*?)(?:R\d+|\.\d+)$")


def plan_map(source: Any, profile=None) -> FeatureMap:
    """The feature map of a print's design: a `.lsp` the program wrote (a coupon's → `design.parse_lsp`; any other →
    its drop columns and paths), a `BuildPlan`, a feature-map `.json` (`design.feature_map_to_dict`), or "auto" /
    "joint" (`design.load_feature_map`)."""
    from .design import load_feature_map, parse_lsp
    from ..model import BuildPlan
    if isinstance(source, FeatureMap):
        return source
    if isinstance(source, BuildPlan):
        return _map_from_plan(source)
    if source is None or str(source).strip().lower() in ("auto", "joint"):
        return _angle_as_column(load_feature_map(source, profile))
    p = Path(source)
    if p.suffix.lower() == ".json":
        return _angle_as_column(load_feature_map(p))
    raw = p.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    from .design import _parse_entities
    ents, facts = _parse_entities(text)
    layers = {layer for _, layer, _, _ in ents}
    if any(layer.startswith("CAL_") for layer in layers):
        return _angle_as_column(parse_lsp(p))
    if any(layer.startswith("JC_") for layer in layers):
        raise ValueError(f"{p.name}: a joint-coupon .lsp — use the design 'joint' with its parameters")
    arcs = [(k, layer, d) for k, layer, kind, d in ents if kind == "arc"]
    polys = [(k, layer, d) for k, layer, kind, d in ents if kind == "poly" and len(d) >= 2]
    feats = _columns_from_arcs(arcs, facts.get("layer_height_um")) + _paths_from_polys(polys)
    if not feats:
        raise ValueError(f"{p.name}: no Arcs or LWPOLYLINEs found (not a .lsp the program wrote?)")
    m = _RE_NOZZLE.search(text[:20000])
    notes = [f"{len(feats)} feature(s) from the .lsp: drop columns chained across layers, touching paths joined"]
    if m:
        notes.append(f"preset in the header: {m.group(1)}")
    sha = hashlib.sha256(raw).hexdigest()
    return FeatureMap(name=p.stem, source=f"lsp:{p.name} (sha256 {sha[:12]}…)", features=feats, kind="plan",
                      layer_height_um=facts.get("layer_height_um"), line_width_um=facts.get("line_width_um"),
                      notes=notes)


def _angle_as_column(fm: FeatureMap) -> FeatureMap:
    """A coupon's angle columns as the overlay reads them: leaning drop columns (group "column", registered on their
    base); every other feature as it is.  A new map; the given one is not changed."""
    import dataclasses
    if not any(f.group == "angle" for f in fm.features):
        return fm
    feats = [dataclasses.replace(f, group="column") if f.group == "angle" else f for f in fm.features]
    return dataclasses.replace(fm, features=feats, notes=list(fm.notes) + ["the angle columns are read as leaning drop "
                                                                          "columns"])


def header_preset(source: Any) -> Optional[str]:
    """The preset a `.lsp` names in its header ("nozzle 300-LFP"), or None."""
    try:
        p = Path(source)
        if p.suffix.lower() != ".lsp":
            return None
        with open(p, encoding="utf-8", errors="replace") as fh:
            head = fh.read(20000)
    except (OSError, TypeError):
        return None
    m = _RE_NOZZLE.search(head)
    return m.group(1) if m else None


def _column_feature(fid: str, centers: list, r: float, lh: Optional[float], layer: str) -> DesignFeature:
    """One drop column: base = its first centre; the line its centre travels; the mean step per layer."""
    k0, x0, y0 = centers[0]
    k1, x1, y1 = centers[-1]
    n = len({k for k, _, _ in centers})
    travel = math.hypot(x1 - x0, y1 - y0)
    steps = max(1, k1 - k0)
    step_um = 1000.0 * travel / steps
    ang = None
    txt = f"drop column, {n} layers, ArcR {r * 1000:g} µm"
    if travel > 1e-9:
        txt += f", lean step {step_um:.4g} µm/layer"
        if lh:
            ang = math.degrees(math.atan2(lh, step_um))
            txt += f" ({ang:.1f}° at the {lh:g} µm layer estimate)"
    paths = [[(x0, y0), (x1, y1)]] if travel > 1e-9 else []
    return DesignFeature(fid, "column", n, (x0, y0), paths, radius_mm=r, lean_dx_mm=(x1 - x0) / steps,
                         design=txt + (f"; layer {layer}" if layer else ""), value=ang)


def _ids_for(groups: dict) -> list:
    """[(id, layer, members)] per layer name: one column → the layer's name without "PILLAR_"; several → the name +
    R<i> when it ends in a number (a grid's columns C0..: C0R0, C0R1, … as the grid names them), else + .<i>."""
    out = []
    for layer in sorted(groups):
        members = groups[layer]
        base = layer[len("PILLAR_"):] if layer.startswith("PILLAR_") and len(layer) > 7 else (layer or "F")
        if len(members) == 1:
            out.append((base, layer, members[0]))
            continue
        sep = "R" if base[-1:].isdigit() else "."
        for j, m in enumerate(members):
            out.append((f"{base}{sep}{j}", layer, m))
    seen: dict = {}
    for i, (fid, layer, m) in enumerate(out):        # two layers that shorten to one name: number the repeats
        if fid in seen:
            seen[fid] += 1
            out[i] = (f"{fid}#{seen[fid]}", layer, m)
        else:
            seen[fid] = 1
    return out


def _columns_from_arcs(arcs: list, lh: Optional[float]) -> list:
    """Arcs → drop columns: an Arc continues the column whose last centre is nearest (within CHAIN_STEP_MM, on one of
    the CHAIN_GAP_LAYERS layers below, same layer name); a second Arc on the same centre and layer is an extra drop."""
    if not arcs:
        return []
    from scipy.spatial import cKDTree
    by_k: dict = {}
    for k, layer, (x, y, r) in arcs:
        by_k.setdefault(k, []).append((layer, x, y, r))
    cols: list = []                       # [layer, [(k, x, y)], r]
    open_ix: list = []
    for k in sorted(by_k):
        open_ix = [i for i in open_ix if k - cols[i][1][-1][0] <= CHAIN_GAP_LAYERS]
        prev = list(open_ix)
        tree = cKDTree(np.array([cols[i][1][-1][1:] for i in prev], float)) if prev else None
        here: dict = {}                    # (layer, x, y) → column placed on this layer (a second Arc there: extra drop)
        for layer, x, y, r in by_k[k]:
            key = (layer, round(x, 6), round(y, 6))
            if key in here:
                continue
            best = None
            if tree is not None:
                dd, jj = tree.query((x, y), k=min(6, len(prev)), distance_upper_bound=CHAIN_STEP_MM)
                for dist, j in zip(np.atleast_1d(dd), np.atleast_1d(jj)):
                    if not np.isfinite(dist):
                        break
                    i = prev[int(j)]
                    if cols[i][0] != layer or cols[i][1][-1][0] == k:      # another layer name, or already continued
                        continue
                    best = i
                    break
            if best is None:
                cols.append([layer, [(k, x, y)], r])
                open_ix.append(len(cols) - 1)
                here[key] = len(cols) - 1
            else:
                cols[best][1].append((k, x, y))
                cols[best][2] = max(cols[best][2], r)
                here[key] = best
    groups: dict = {}
    for c in cols:
        groups.setdefault(c[0], []).append(c)
    for layer in groups:
        groups[layer].sort(key=lambda c: (round(c[1][0][2], 6), round(c[1][0][1], 6)))
    return [_column_feature(fid, c[1], c[2], lh, layer) for fid, layer, c in _ids_for(groups)]


def _paths_from_polys(polys: list) -> list:
    """LWPOLYLINEs → path features: equal geometry over layers is one path; paths whose centre lines come within one
    line of each other (over all layers) are joined into one feature (one connected deposit seen from above)."""
    if not polys:
        return []
    from shapely.geometry import LineString
    from shapely.strtree import STRtree
    from .design import _bulge_polyline, _key
    geo: dict = {}
    for k, layer, verts in polys:
        geo.setdefault(_key(verts), [layer, _bulge_polyline(verts), set()])[2].add(k)
    items = list(geo.values())
    lines = [LineString(it[1]) if len(it[1]) >= 2 else LineString([it[1][0], it[1][0]]) for it in items]
    tree = STRtree(lines)
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    near = PATH_JOIN_MM
    for i, ln in enumerate(lines):
        for j in tree.query(ln.buffer(near)):
            j = int(j)
            if j > i and lines[i].distance(lines[j]) <= near:
                parent[find(j)] = find(i)
    clusters: dict = {}
    for i in range(len(items)):
        clusters.setdefault(find(i), []).append(i)
    groups: dict = {}
    for members in clusters.values():
        layer = items[members[0]][0]
        groups.setdefault(layer, []).append(members)
    for layer in groups:
        groups[layer].sort(key=lambda m: (round(min(p[1] for i in m for p in items[i][1]), 6),
                                          round(min(p[0] for i in m for p in items[i][1]), 6)))
    feats = []
    for fid, layer, members in _ids_for(groups):
        paths = [items[i][1] for i in members]
        ks = set().union(*(items[i][2] for i in members))
        allp = [p for pl in paths for p in pl]
        xs, ys = [p[0] for p in allp], [p[1] for p in allp]
        f = DesignFeature(fid, "path", len(ks), ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2), paths,
                          design=f"path(s) on layer {layer}: {len(paths)} distinct, {len(ks)} layers")
        feats.append(f)
    return feats


def _map_from_plan(plan) -> FeatureMap:
    """A `BuildPlan` → the same feature map its `.lsp` would give (columns by their own ids; paths joined)."""
    from .design import _bulge_polyline
    lh = float(plan.profile.layer_height_um)
    feats = []
    for c in plan.columns:
        if c.centers:
            feats.append(_column_feature(c.id, list(c.centers), float(c.max_radius_mm), lh, c.layer_name))
    polys = [(pf.k, pf.layer_name, [(float(x), float(y), float(b)) for (x, y), b in zip(pf.vertices, pf.bulges)]
              + ([(float(pf.vertices[0][0]), float(pf.vertices[0][1]), 0.0)] if pf.closed else []))
             for pf in plan.paths if len(pf.vertices) >= 2]
    feats += _paths_from_polys(polys)
    return FeatureMap(name=plan.name, source=f"plan:{plan.name}", features=feats, kind="plan", layer_height_um=lh,
                      line_width_um=float(plan.profile.line_width_mm * 1000.0),
                      notes=[f"{len(feats)} feature(s) from the plan (the calibration square is not in a plan's paths)"])


def series_of(f: DesignFeature) -> str:
    """The design series a feature belongs to (a grid's column C3 for C3R0 … C3R4; a coupon feature's group)."""
    if f.group in PLAN_GROUPS:
        m = _RE_SERIES.match(f.id)
        return m.group(1) if m and m.group(1) else f.id
    return f.group


# --------------------------------------------------------------------------- #
# deposits: dark against the local substrate
# --------------------------------------------------------------------------- #
@dataclass
class Deposit:
    """One dark deposit (px).  length / width: end to end along its long axis and the median width across it; ends:
    its two ends moved in by half the width there (where a streak's base would be)."""
    index: int
    centre_px: tuple
    length_px: float
    width_px: float
    angle_deg: float                    # the long axis from the image rows' axis (scikit-image's orientation)
    area_px: int
    touches_edge: bool
    ends_px: tuple
    axis: tuple                         # unit vector of the long axis (x, y)
    label: int = 0
    bbox: tuple = (0, 0, 0, 0)          # r0, r1, c0, c1 (exclusive ends)

    def as_blob(self) -> tuple:
        return (self.centre_px[0], self.centre_px[1], self.length_px, self.width_px, self.angle_deg,
                float(self.area_px), self.touches_edge, self.ends_px)


@dataclass
class _Field:
    """The image's deposit field: the ratio to the local substrate, the labelled deposits."""
    ratio: np.ndarray
    labels: np.ndarray
    deposits: list
    window_px: int


def _geometry(xs: np.ndarray, ys: np.ndarray, axis=None, mid: float = 0.6) -> dict:
    """Length, median width (over the middle `mid` of the length), ends (moved in by half the end width), axis and
    orientation of a set of pixels — along their own long axis, or along `axis` (a unit vector, x y) when given."""
    c = np.array([xs.mean(), ys.mean()])
    if axis is not None:
        u = np.asarray(axis, float) / max(float(np.linalg.norm(axis)), 1e-12)
    elif len(xs) >= 3:
        cov = np.cov(np.vstack([xs, ys]))
        w, v = np.linalg.eigh(cov)
        u = v[:, int(np.argmax(w))]
    else:
        u = np.array([1.0, 0.0])
    if axis is None and (u[0] < -1e-12 or (abs(u[0]) <= 1e-12 and u[1] < 0)):
        u = -u                                          # its own axis: one sign, so its ends come in one order
    nv = np.array([-u[1], u[0]])
    t = (xs - c[0]) * u[0] + (ys - c[1]) * u[1]
    s = (xs - c[0]) * nv[0] + (ys - c[1]) * nv[1]
    t0, t1 = float(t.min()), float(t.max())
    length = t1 - t0 + 1.0
    bins = np.floor(t - t0).astype(int)
    nb = int(bins.max()) + 1
    smin = np.full(nb, np.inf)
    smax = np.full(nb, -np.inf)
    np.minimum.at(smin, bins, s)
    np.maximum.at(smax, bins, s)
    wb = np.where(np.isfinite(smin), smax - smin + 1.0, np.nan)

    def med(lo, hi):
        seg = wb[max(0, lo):max(lo + 1, hi)]
        seg = seg[np.isfinite(seg)]
        return float(np.median(seg)) if len(seg) else float(np.nanmedian(wb))
    width = med(int((0.5 - mid / 2.0) * nb), int(math.ceil((0.5 + mid / 2.0) * nb)))
    q = max(1, int(round(0.25 * nb)))                   # an end's width: over its last quarter [ASSUMED]
    w_lo, w_hi = med(0, q), med(nb - q, nb)
    half = length / 2.0
    e_lo = c + u * (t0 - 0.5 + min(w_lo / 2.0, half))
    e_hi = c + u * (t1 + 0.5 - min(w_hi / 2.0, half))
    ang = math.degrees(math.atan2(u[0], u[1]))
    if ang > 90.0:
        ang -= 180.0
    elif ang <= -90.0:
        ang += 180.0
    return {"centre": (float(c[0]), float(c[1])), "length": float(length), "width": float(width),
            "ends": ((float(e_lo[0]), float(e_lo[1])), (float(e_hi[0]), float(e_hi[1]))), "axis": (float(u[0]),
            float(u[1])), "angle": float(ang), "area": int(len(xs)), "t0": t0, "t1": t1}


def find_deposits(img: Image, *, deposit_px: float) -> _Field:
    """Dark deposits against the local substrate: brightness ÷ (a median of the substrate over a window of
    BACKGROUND_WINDOW_X × `deposit_px`, the widest expected deposit) below DETECT_RATIO.  Returns the ratio image, the
    labels and the deposits (each with its length, width, ends)."""
    from scipy import ndimage as ndi
    from ._img import smooth
    g = smooth(img.gray(), 1.0)
    H, W = g.shape
    win = int(max(15, min(min(H, W) / 2.0, BACKGROUND_WINDOW_X * deposit_px)))
    step = max(1, int(win // 15))
    small = g[::step, ::step]
    k = max(3, int(round(win / step)) | 1)
    bg = ndi.median_filter(small, size=k, mode="nearest")
    bg = ndi.zoom(bg, (H / bg.shape[0], W / bg.shape[1]), order=1, mode="nearest")[:H, :W]
    if bg.shape != g.shape:                             # zoom may round one short: pad by edge values
        bg = np.pad(bg, ((0, H - bg.shape[0]), (0, W - bg.shape[1])), mode="edge")
    ratio = (g / np.maximum(bg, 1e-3)).astype(np.float32)
    valid = g > 0.02                                    # a black screenshot frame is not a deposit
    m = valid & (ratio < DETECT_RATIO)
    m = ndi.binary_opening(m, iterations=1)
    labels, n = ndi.label(m)
    min_area = max(6, int(math.pi / 4.0 * (deposit_px / 8.0) ** 2))
    deps = []
    for i, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None:
            continue
        sub = labels[sl] == i
        area = int(sub.sum())
        if area < min_area:
            continue
        ys, xs = np.nonzero(sub)
        xs = xs.astype(float) + sl[1].start
        ys = ys.astype(float) + sl[0].start
        gm = _geometry(xs, ys)
        edge = bool(sl[0].start == 0 or sl[1].start == 0 or sl[0].stop >= H or sl[1].stop >= W)
        deps.append(Deposit(len(deps), gm["centre"], gm["length"], gm["width"], gm["angle"], area, edge, gm["ends"],
                            gm["axis"], i, (sl[0].start, sl[0].stop, sl[1].start, sl[1].stop)))
    return _Field(ratio, labels, deps, win)


def _half_depth(fld: _Field, d: Deposit) -> dict:
    """The deposit's geometry at half depth: the level halfway between its core (10th percentile of the ratio inside
    it) and the substrate (ratio 1), within its detected outline grown by a quarter of its width."""
    from scipy import ndimage as ndi
    r0, r1, c0, c1 = d.bbox
    pad = int(max(3, math.ceil(0.5 * d.width_px)))
    H, W = fld.ratio.shape
    R0, R1, C0, C1 = max(0, r0 - pad), min(H, r1 + pad), max(0, c0 - pad), min(W, c1 + pad)
    rat = fld.ratio[R0:R1, C0:C1]
    own = fld.labels[R0:R1, C0:C1] == d.label
    core = float(np.percentile(rat[own], 10)) if own.any() else DETECT_RATIO
    level = (core + 1.0) / 2.0
    grow = ndi.binary_dilation(own, iterations=int(max(1, math.ceil(0.25 * d.width_px))))
    m = (rat < level) & grow
    lab, n = ndi.label(m)
    if n > 1:
        keep = np.unique(lab[own & m])
        m = np.isin(lab, keep[keep > 0])
    if not m.any():
        m = own
    ys, xs = np.nonzero(m)
    gm = _geometry(xs.astype(float) + C0, ys.astype(float) + R0)
    gm["level"] = level
    gm["core"] = core
    gm["mask"] = (m, R0, C0)
    return gm


# --------------------------------------------------------------------------- #
# registration of the copies
# --------------------------------------------------------------------------- #
@dataclass
class CopyFit:
    """One copy of the design found in the image."""
    number: int
    registration: Registration
    matched: dict                       # feature id → deposit index (the registration's own matches)
    n_registered: int
    n_features: int
    rms_um: float
    scale_unc_pct: Optional[float]
    mirror_matches: Optional[int] = None
    shift_matches: Optional[int] = None
    ambiguous: list = field(default_factory=list)   # sentences
    notes: list = field(default_factory=list)


def _scale_unc_pct(reg: Registration, ids: list, fm: FeatureMap) -> Optional[float]:
    """1-sigma of the scale from the fit: rms ÷ (the scale × the spread of the matched design points) [ASSUMED]."""
    from .layout import _ref_point
    if reg.rms_px is None or len(ids) < 3:
        return None
    D = np.array([_ref_point(fm.get(i)) for i in ids], float)
    spread = float(np.sqrt(np.sum((D - D.mean(axis=0)) ** 2)))
    if spread <= 0:
        return None
    return round(100.0 * float(reg.rms_px) / (reg.scale_px_per_mm * spread), 3)


def _mirror_blobs(blobs: list, W: int) -> list:
    from .layout import _mirrored_blob
    return [_mirrored_blob(b, W) for b in blobs]


def _count_at(reg_s: float, th: float, t: tuple, D, size, B, owner, ends, cand, tol_px: float) -> int:
    um = 1000.0 / reg_s
    comp = _compat_matrix(size, cand, um, ends)
    c, sn = math.cos(math.radians(th)), math.sin(math.radians(th))
    Q = (reg_s * np.array([[c, -sn], [sn, c]]) @ D.T).T + np.asarray(t)
    return len(_match(Q, B, comp, np.full(len(D), tol_px), owner))


def _shift_vectors(D: np.ndarray) -> list:
    """The pattern's own steps: each feature's vector to its nearest neighbour (design mm, y down), both signs."""
    if len(D) < 2:
        return []
    from scipy.spatial import cKDTree
    _, j = cKDTree(D).query(D, k=2)
    vs = {}
    for i, jj in enumerate(j[:, 1]):
        v = D[int(jj)] - D[i]
        for w in (v, -v):
            vs[(round(float(w[0]), 4), round(float(w[1]), 4))] = w
    return list(vs.values())


def register_copies(img: Image, fm: FeatureMap, deposits: list, *, um_per_px: Optional[float] = None,
                    max_rotation_deg: float = 180.0, max_copies: int = 4, scale_range_um=SCALE_RANGE_UM) -> tuple:
    """Every copy of the design the image holds: the first registered on all deposits (`register_layout`), each next one
    on the deposits the copies before it left, while it registers at least COPY_MIN_SHARE of the first copy's count.
    Copies are numbered top to bottom, then left to right, in the image.  Returns ([CopyFit], notes)."""
    notes: list = []
    usable = [d for d in deposits if not d.touches_edge]
    feats, D, size = _feature_arrays(fm)
    lw_mm = float(fm.line_width_um or 55.0) / 1000.0    # a map without a line width: preset 300's line [ASSUMED]
    copies: list = []
    taken: set = set()
    first_um = um_per_px
    for _ in range(max(1, int(max_copies))):
        pool = [d for d in usable if d.index not in taken]
        if len(pool) < 4:
            break
        blobs = [d.as_blob() for d in pool]
        fit = register_layout(img, fm, um_per_px=first_um, max_rotation_deg=max_rotation_deg,
                              scale_range_um=scale_range_um, allow_mirror=False, blobs=blobs)
        mfit = None
        if not copies and fit.registration is not None:
            # the mirror image: the same deposits mirrored left-right, registered the same way
            mfit = register_layout(img, fm, um_per_px=first_um, max_rotation_deg=max_rotation_deg,
                                   scale_range_um=scale_range_um, allow_mirror=False,
                                   blobs=_mirror_blobs(blobs, img.width))
        if fit.registration is None or fit.n_matched < 4:
            if not copies:
                notes.extend(fit.notes)
            break
        if copies and fit.n_matched < max(4, COPY_MIN_SHARE * copies[0].n_registered):
            break
        reg = fit.registration
        matched = {fid: pool[j].index for fid, j in fit.matched_blobs}
        cf = CopyFit(0, reg, matched, fit.n_matched, fit.n_features, float(fit.rms_um or 0.0),
                     _scale_unc_pct(reg, list(matched), fm), notes=list(fit.notes))
        # ambiguity: the mirror image, and the pattern shifted by one of its own steps
        if mfit is not None and mfit.registration is not None:
            cf.mirror_matches = mfit.n_matched
            if mfit.n_matched >= fit.n_matched + AMBIGUOUS_MARGIN:
                cf.ambiguous.append(f"its MIRROR image registers {mfit.n_matched} features against {fit.n_matched} as "
                                    "it is: the image may be mirrored (check the microscope's view); listed as it is "
                                    "[VERIFY]")
            elif mfit.n_matched > fit.n_matched - AMBIGUOUS_MARGIN:
                cf.ambiguous.append(f"its mirror image registers {mfit.n_matched} features against {fit.n_matched}: "
                                    "the image cannot tell the design from its mirror image (e.g. identical rows); the "
                                    "feature ids assume the image is not mirrored [ASSUMED]")
        B, owner, ends, cand = _candidates(blobs, size)
        tol = max(FOUND_TOL_LW * lw_mm * reg.scale_px_per_mm, 3.0)
        th = reg.rotation_deg
        base = _count_at(reg.scale_px_per_mm, th, reg.translation_px, D, size, B, owner, ends, cand, tol)
        best_shift = 0
        c, sn = math.cos(math.radians(th)), math.sin(math.radians(th))
        Rm = reg.scale_px_per_mm * np.array([[c, -sn], [sn, c]])
        for v in _shift_vectors(D):
            t2 = np.asarray(reg.translation_px) + Rm @ v
            best_shift = max(best_shift, _count_at(reg.scale_px_per_mm, th, tuple(t2), D, size, B, owner, ends, cand,
                                                   tol))
        cf.shift_matches = best_shift
        if best_shift > base - AMBIGUOUS_MARGIN and best_shift > 0:
            cf.ambiguous.append(f"the pattern shifted by one of its own steps matches {best_shift} features against "
                                f"{base}: the image shows a repeating part of the design and which part cannot be told "
                                "from the image alone; ids follow the best placement [VERIFY]")
        copies.append(cf)
        taken.update(matched.values())
        # the deposits inside this copy's design area belong to it (not to the next copy)
        hull = _copy_area_px(reg, fm, lw_mm)
        for d in pool:
            if hull is not None and hull.contains(_pt(d.centre_px)):
                taken.add(d.index)
        first_um = reg.um_per_px
    # number the copies top to bottom, then left to right
    def key(cf):
        ctr = cf.registration.to_image(np.mean([path_centroid(f) for f in fm.features], axis=0))
        return (round(float(ctr[1]) / max(1.0, 0.25 * img.height)), float(ctr[0]))
    copies.sort(key=key)
    for i, cf in enumerate(copies, start=1):
        cf.number = i
    if len(copies) > 1:
        notes.append(f"the image holds {len(copies)} copies of the design: each is registered and listed on its own "
                     "(copy 1 = the uppermost)")
    return copies, notes


def _pt(p):
    from shapely.geometry import Point
    return Point(float(p[0]), float(p[1]))


def _feature_outline_mm(f: DesignFeature, bead_mm: float):
    """The drawn footprint of a feature (shapely, design mm): a column's bead along the line its centre travels; a
    path's bead along its centre lines; a coupon feature's disc or traces."""
    from shapely.geometry import LineString, Point
    from shapely.ops import unary_union
    r = max(bead_mm / 2.0, 1e-4)
    if f.group == "column" or (f.group in ("pillar", "angle") and not f.paths_mm) or not f.paths_mm:
        if f.paths_mm and len(f.paths_mm[0]) >= 2:
            return LineString(f.paths_mm[0]).buffer(r)
        return Point(*f.xy_mm).buffer(max(r, float(f.radius_mm or 0.0)))
    if f.group in ("pad", "pitch") and f.radius_mm:
        return Point(*f.xy_mm).buffer(float(f.radius_mm) + r)
    parts = [LineString(pl).buffer(r) if len(pl) >= 2 else Point(*pl[0]).buffer(r) for pl in f.paths_mm if pl]
    return unary_union(parts) if parts else Point(*f.xy_mm).buffer(r)


def _copy_area_px(reg: Registration, fm: FeatureMap, lw_mm: float):
    """The copy's design area in the image: the convex hull of every feature's drawn footprint, grown by one
    nearest-neighbour step of the design (px polygon), or None."""
    from shapely.geometry import MultiPoint
    pts = []
    for f in fm.features:
        g = _feature_outline_mm(f, lw_mm)
        pts.extend(g.exterior.coords if hasattr(g, "exterior") else [])
    if len(pts) < 3:
        return None
    hull = MultiPoint(pts).convex_hull.buffer(_pitch_mm(fm))
    xy = reg.to_image(np.asarray(hull.exterior.coords, float))
    from shapely.geometry import Polygon
    return Polygon(xy)


def _pitch_mm(fm: FeatureMap) -> float:
    """The design's typical spacing: the median distance from each feature's reference point to its nearest neighbour."""
    from .layout import _ref_point
    D = np.array([_ref_point(f) for f in fm.features], float)
    if len(D) < 2:
        return 0.5
    from scipy.spatial import cKDTree
    d, _ = cKDTree(D).query(D, k=2)
    return float(np.median(d[:, 1]))


# --------------------------------------------------------------------------- #
# the differences
# --------------------------------------------------------------------------- #
@dataclass
class OverlayResult:
    image: Image
    feature_map: FeatureMap
    scale_given: Optional[Scale]
    copies: list                        # [CopyFit]
    rows: list                          # one dict per (copy, feature) and per extra deposit
    notes: list
    profile_label: str = ""
    deposit_count: int = 0
    field: Any = None

    @property
    def registered(self) -> bool:
        return bool(self.copies)


CSV_COLUMNS = ("kind", "copy", "feature_id", "series", "group", "n_layers", "status", "shape", "image_x_px",
               "image_y_px", "offset_x_um", "offset_y_um", "offset_um", "offset_unc_um", "width_um", "length_um",
               "size_unc_um", "drawn_bead_um", "width_minus_bead_um", "arc_diameter_um", "width_minus_arc_um",
               "trail_um", "drawn_travel_um", "trail_ratio", "trail_layers", "trail_angle_deg", "width_how", "design",
               "source_image", "image_sha256", "registration_rms_um", "scale_um_per_px", "scale_unc_pct", "note")


def _r(v, nd=1):
    return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else round(float(v), nd)


def _profile_for(profile, source) -> tuple:
    """(ProcessProfile, label): the one given, else the preset the design's header names, else the default preset."""
    from ..model import NOZZLE_PRESETS, ProcessProfile
    if profile is not None and not isinstance(profile, (str, int)):
        return profile, f"the given profile ({getattr(profile, 'preset_label', '')})"
    key = profile
    how = "given"
    if key is None:
        key = header_preset(source)
        how = "named in the design's header"
    if key is not None:
        k2 = int(key) if str(key).isdigit() else key
        if k2 in NOZZLE_PRESETS:
            return ProcessProfile.from_nozzle(k2), f"preset {k2} ({how})"
    k3 = 300 if 300 in NOZZLE_PRESETS else next(iter(NOZZLE_PRESETS))
    return ProcessProfile.from_nozzle(k3), f"preset {k3} (the default: no preset given or named) [ASSUMED]"


def as_printed_overlay(image: Union[str, Path, Image], design: Any, *, profile=None, um_per_px: Optional[float] = None,
                       bar_um: Optional[float] = None, max_rotation_deg: float = 180.0, max_copies: int = 4,
                       scale_range_um=SCALE_RANGE_UM, scale: Optional[Scale] = None) -> OverlayResult:
    """A top view registered on its design, the differences listed (module docstring).

    image        a path (read, never modified) or an `Image`.
    design       a `.lsp` the program wrote, a `BuildPlan`, a feature-map `.json`, a `FeatureMap`, "auto" / "joint".
    profile      a ProcessProfile or a preset key for the drawn bead width by layers; default: the preset the `.lsp`
                 header names, else the default preset (said in the notes).
    um_per_px    the image scale if known; or `bar_um`: the scale bar's length (the bar is found; its label is not
                 read); else the image's metadata; else the scale is searched over `scale_range_um`.  The design's own
                 spacing sets the scale used; the given one is the cross-check.
    scale        a `Scale` already made (the app's two clicks on a scale bar and its typed label,
                 `scale.scale_from_bar`): used as the given scale, under its own source; it takes the place of
                 `um_per_px` and `bar_um`.
    """
    from ..model import bead_width_at_mm
    from .scale import find_scale_bar, load_image, scale_from_bar, scale_from_metadata
    from .pipeline import SCALE_CROSSCHECK_WARN_PCT
    import dataclasses
    from ..model import BuildPlan
    img = image if isinstance(image, Image) else load_image(image)
    if profile is None and isinstance(design, BuildPlan):
        profile = design.profile
    prof, plabel = _profile_for(profile, design if not isinstance(design, (FeatureMap, BuildPlan)) else None)
    fm = plan_map(design, prof)
    notes: list = []
    given = None
    if scale is not None:
        given = scale
    elif um_per_px is not None:
        given = Scale(float(um_per_px), "given", f"{float(um_per_px):.4g} µm/px given", None)
    elif bar_um is not None:
        ends = find_scale_bar(img)
        if ends is None:
            notes.append("no scale bar found: the scale is searched instead")
        else:
            given = scale_from_bar(img, ends[0], ends[1], float(bar_um))
    else:
        given = scale_from_metadata(img)
    lw_um = float(fm.line_width_um or prof.line_width_mm * 1000.0)
    if fm.line_width_um is None:
        fm = dataclasses.replace(fm, line_width_um=lw_um)
        notes.append(f"the design gives no line width: {lw_um:g} µm from {plabel}")
    widest_um = max([2.0 * float(f.radius_mm or 0.0) * 1000.0 for f in fm.features] + [0.0]) + 2.0 * lw_um
    if given is not None:
        deposit_px = widest_um / given.um_per_px
    else:
        deposit_px = min(img.width, img.height) / 16.0
        notes.append("no scale given: the substrate window is 1/4 of the image's short side [ASSUMED]")
    fld = find_deposits(img, deposit_px=deposit_px)
    copies, cnotes = register_copies(img, fm, fld.deposits, um_per_px=given.um_per_px if given else None,
                                     max_rotation_deg=max_rotation_deg, max_copies=max_copies,
                                     scale_range_um=scale_range_um)
    notes.extend(cnotes)
    res = OverlayResult(img, fm, given, copies, [], notes, plabel, len(fld.deposits), fld)
    if not copies:
        res.notes.append("the design was not found in the image: fewer than 4 of its features matched dark deposits "
                         "at one scale and rotation (a print whose design is one connected deposit has no pitch to "
                         "register on)")
        return res
    if given is not None:
        for cf in copies:
            diff = 100.0 * (given.um_per_px / cf.registration.um_per_px - 1.0)
            what = {"bar": "the scale bar", "given": "the µm/px given", "meta": "the image's metadata"}.get(
                given.source, given.source)
            res.notes.append(f"copy {cf.number}: scale by the design's spacing {cf.registration.um_per_px:.4g} µm/px; "
                             f"{what} {given.um_per_px:.4g} µm/px is the cross-check ({diff:+.1f} %)"
                             + (f" — more than {SCALE_CROSSCHECK_WARN_PCT:g} % apart: check it"
                                if abs(diff) > SCALE_CROSSCHECK_WARN_PCT else ""))
    # --- the listing ---
    used: set = set()
    claimed: set = set()
    for cf in copies:
        res.rows.extend(_copy_rows(res, cf, fld, prof, used, bead_width_at_mm, claimed))
    res.rows.extend(_extra_rows(res, fld, used | claimed, lw_um))
    return res


def _feature_ref_px(reg: Registration, f: DesignFeature) -> np.ndarray:
    from .layout import _ref_point
    return reg.to_image(np.asarray(_ref_point(f), float))


def _in_frame(img: Image, reg: Registration, f: DesignFeature, bead_mm: float) -> str:
    """"in" (wholly in the frame), "edge" (partly) or "out"."""
    g = _feature_outline_mm(f, bead_mm)
    xy = reg.to_image(np.asarray(g.exterior.coords if hasattr(g, "exterior") else g.convex_hull.exterior.coords,
                                 float))
    inside = (xy[:, 0] >= 0) & (xy[:, 0] <= img.width - 1) & (xy[:, 1] >= 0) & (xy[:, 1] <= img.height - 1)
    if inside.all():
        return "in"
    return "edge" if inside.any() else "out"


def _deposit_under(fld: _Field, p, radius_px: float, used: set, claimed: set) -> Optional[Deposit]:
    """The deposit (not taken by a found feature) that covers a pixel within `radius_px` of point p, or None."""
    x, y = int(round(p[0])), int(round(p[1]))
    H, W = fld.labels.shape
    r = int(math.ceil(radius_px))
    if not (0 <= x < W and 0 <= y < H):
        return None
    sub = fld.labels[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
    yy, xx = np.mgrid[max(0, y - r):min(H, y + r + 1), max(0, x - r):min(W, x + r + 1)]
    near = (xx - p[0]) ** 2 + (yy - p[1]) ** 2 <= radius_px ** 2
    labs = [int(v) for v in np.unique(sub[near & (sub > 0)])]
    by = {d.label: d for d in fld.deposits}
    for L in labs:
        d = by.get(L)
        if d is not None and d.index not in used:
            return d
    return None


def _copy_rows(res: OverlayResult, cf: CopyFit, fld: _Field, prof, used: set, bead_width_at_mm,
               claimed: Optional[set] = None) -> list:
    claimed = set() if claimed is None else claimed
    img, fm, reg = res.image, res.feature_map, cf.registration
    um = reg.um_per_px
    lw_mm = float(fm.line_width_um) / 1000.0
    feats, D, size = _feature_arrays(fm)
    ids = [f.id for f in feats]
    deps = [d for d in fld.deposits if d.index not in used]
    blobs = [d.as_blob() for d in deps]
    B, owner, ends, cand = _candidates(blobs, size) if blobs else (np.zeros((0, 2)), None, None, [])
    tol = max(FOUND_TOL_LW * lw_mm * reg.scale_px_per_mm, 3.0)
    pairs = []
    if len(B):
        comp = _compat_matrix(size, cand, um, ends)
        Q = np.array([_feature_ref_px(reg, f) for f in feats], float).reshape(-1, 2)
        pairs = _match(Q, B, comp, np.full(len(feats), tol), owner)
    found = {ids[i]: (deps[int(j if owner is None else owner[j])], int(j)) for i, j in pairs}
    pos_unc = math.hypot(cf.rms_um, um)                 # the registration's residual and ± 1 px [ASSUMED]
    sunc = (cf.scale_unc_pct or 0.0) / 100.0
    rows = []
    src = {"source_image": img.name, "image_sha256": img.sha256[:16], "registration_rms_um": _r(cf.rms_um, 2),
           "scale_um_per_px": _r(um, 4), "scale_unc_pct": _r(cf.scale_unc_pct, 3)}
    for f in fm.features:
        n = max(1, int(f.n_layers))
        bead_um = float(bead_width_at_mm(prof, n)) * 1000.0
        arc_um = 2.0 * float(f.radius_mm) * 1000.0 if f.group in ("column", "pillar", "angle") and f.radius_mm else None
        row = {"kind": "feature", "copy": cf.number, "feature_id": f.id, "series": series_of(f), "group": f.group,
               "n_layers": n, "drawn_bead_um": _r(bead_um), "arc_diameter_um": _r(arc_um), "design": f.design, **src}
        frame = _in_frame(img, reg, f, bead_um / 1000.0)
        ref = _feature_ref_px(reg, f)
        row["image_x_px"], row["image_y_px"] = _r(ref[0]), _r(ref[1])
        hit = found.get(f.id)
        if frame == "out" and hit is None:
            row["status"] = "outside"
            row["note"] = "outside the image"
            rows.append(row)
            continue
        if hit is None:
            joined = _deposit_under(fld, ref, max(2.0, 0.25 * bead_um / um), used, claimed)
            if joined is not None:
                claimed.add(joined.index)
                row["status"] = "merged"
                row["note"] = (f"a dark deposit lies where the design puts it but is joined to a larger dark region "
                               f"({joined.length_px * um:.0f} × {joined.width_px * um:.0f} µm"
                               + (", reaching the image's edge" if joined.touches_edge else "") + "): not measured")
            else:
                row["status"] = "missing"
                row["note"] = ("no deposit of a fitting size within "
                               f"{FOUND_TOL_LW:g} line widths ({tol * um:.0f} µm) of where the design puts it [ASSUMED]")
            if frame == "edge":
                row["note"] += "; partly outside the image"
            rows.append(row)
            continue
        d, j = hit
        used.add(d.index)
        hd = _half_depth(fld, d)
        row["status"] = "found"
        notes = []
        if frame == "edge" or d.touches_edge:
            notes.append("partly outside the image")
        aspect = hd["length"] / max(hd["width"], 1e-6)
        row["shape"] = "disc" if aspect <= DISC_ASPECT_MAX else "streak"
        travel_mm = column_travel_mm(f) if f.group == "column" else 0.0
        m, R0, C0 = hd["mask"]
        ys, xs = np.nonzero(m)
        gl = None
        if travel_mm > 1e-9:
            # along the design's lean: the deposit's rear end moved in by half its width there is the base
            tip = reg.to_image(np.asarray(f.paths_mm[0][-1], float))
            u = np.asarray(tip) - np.asarray(ref)
            u = u / max(float(np.linalg.norm(u)), 1e-9)
            gl = _geometry(xs.astype(float) + C0, ys.astype(float) + R0, axis=u, mid=0.4)
            meas = np.asarray(gl["centre"]) + u * (gl["t0"] - 0.5 + min(gl["width"], gl["length"]) / 2.0)
        else:
            meas = np.asarray(hd["centre"])
        dm = reg.to_design(meas) - reg.to_design(ref)
        row["image_x_px"], row["image_y_px"] = _r(meas[0]), _r(meas[1])
        row["offset_x_um"], row["offset_y_um"] = _r(dm[0] * 1000.0), _r(dm[1] * 1000.0)
        row["offset_um"] = _r(math.hypot(dm[0], dm[1]) * 1000.0)
        row["offset_unc_um"] = _r(pos_unc)
        # the width: across the lean (a leaning column), from the area (a vertical column or a pillar: its diameter),
        # else across the deposit's own long axis (paths, traces)
        along = None
        if gl is not None:
            width, along = gl["width"] * um, gl["length"] * um
            row["width_how"] = "across the lean, median over the middle 40 % of its length"
        elif f.group in ("column", "pillar"):
            width = 2.0 * math.sqrt(hd["area"] / math.pi) * um
            row["width_how"] = "diameter of the disc of the same area"
        else:
            width = hd["width"] * um
            row["width_how"] = "across its long axis, median over the middle 60 % of its length"
        length = hd["length"] * um
        row["width_um"], row["length_um"] = _r(width), _r(length)
        row["size_unc_um"] = _r(math.hypot(sunc * width, um))
        row["width_minus_bead_um"] = _r(width - bead_um)
        if arc_um:
            row["width_minus_arc_um"] = _r(width - arc_um)
        # a leaning column's trail along the lean: its extent along the lean less its width (the centre's travel)
        if along is not None:
            trail = max(0.0, along - width)
            row["trail_um"] = _r(trail)
            row["drawn_travel_um"] = _r(travel_mm * 1000.0)
            row["trail_ratio"] = _r(trail / (travel_mm * 1000.0), 3)
            step_um = travel_mm * 1000.0 / max(1, n - 1)
            row["trail_layers"] = _r(trail / step_um, 0) if step_um > 0 else None
            ax = np.asarray(hd["axis"])
            row["trail_angle_deg"] = _r(math.degrees(math.acos(min(1.0, abs(float(ax @ u))))), 1)
        notes.append(f"half depth at {hd['level']:.2f} of the substrate brightness")
        row["note"] = "; ".join(notes)
        rows.append(row)
    return rows


def _extra_rows(res: OverlayResult, fld: _Field, used: set, lw_um: float) -> list:
    """Deposits no feature of any copy took: listed with their size, the nearest feature, and whether they lie in a
    copy's design area."""
    if not res.copies:
        return []
    reg0 = res.copies[0].registration
    um = reg0.um_per_px
    areas = [(cf, _copy_area_px(cf.registration, res.feature_map, lw_um / 1000.0)) for cf in res.copies]
    rows = []
    n = 0
    cand = []
    refs = [(cf, f, _feature_ref_px(cf.registration, f)) for cf in res.copies for f in res.feature_map.features]
    P = np.array([q for _, _, q in refs], float).reshape(-1, 2)
    for d in fld.deposits:
        if d.index in used or d.width_px * um < EXTRA_MIN_LW * lw_um:
            continue
        p = _pt(d.centre_px)
        inside = next((cf for cf, a in areas if a is not None and a.contains(p)), None)
        best = None
        if len(P):
            dist = np.linalg.norm(P - np.asarray(d.centre_px), axis=1)
            i = int(np.argmin(dist))
            best = (float(dist[i]), refs[i][0], refs[i][1])
        cand.append((0 if inside else 1, best[0] if best else 0.0, d, inside, best))
    cand.sort(key=lambda c: (c[0], c[1], c[2].index))
    for _, dist, d, inside, best in cand:
        n += 1
        hd = _half_depth(fld, d)
        cf = inside or (best[1] if best else res.copies[0])
        xy = cf.registration.to_design(np.asarray(hd["centre"]))
        disc = hd["length"] / max(hd["width"], 1e-6) <= DISC_ASPECT_MAX
        w = 2.0 * math.sqrt(hd["area"] / math.pi) if disc else hd["width"]
        rows.append({"kind": "extra", "copy": cf.number if inside else "", "feature_id": f"x{n}", "status": "extra",
                     "shape": "disc" if disc else "streak",
                     "image_x_px": _r(hd["centre"][0]), "image_y_px": _r(hd["centre"][1]),
                     "width_um": _r(w * um), "length_um": _r(hd["length"] * um),
                     "width_how": "diameter of the disc of the same area" if disc else
                     "across its long axis, median over the middle 60 % of its length",
                     "size_unc_um": _r(um), "source_image": res.image.name, "image_sha256": res.image.sha256[:16],
                     "scale_um_per_px": _r(um, 4),
                     "design": f"at design ({xy[0]:.3f}, {xy[1]:.3f}) mm of copy {cf.number}",
                     "note": ("inside the design area" if inside else "outside every copy's design area")
                     + (f"; nearest feature {best[2].id} of copy {best[1].number}, {best[0] * um:.0f} µm away"
                        if best else "")})
    return rows


# --------------------------------------------------------------------------- #
# summary, picture, files
# --------------------------------------------------------------------------- #
def _which_part(rows: list) -> str:
    """Which part of a copy the image shows, by design series: "C0, C1 (all); C2 (2 of 5); outside: C3, C4"."""
    series: dict = {}
    for r in rows:
        series.setdefault(r["series"], []).append(r["status"] != "outside")
    whole = [s for s, v in series.items() if all(v)]
    part = [f"{s} ({sum(v)} of {len(v)})" for s, v in series.items() if any(v) and not all(v)]
    out = [s for s, v in series.items() if not any(v)]
    txt = []
    if whole:
        txt.append(", ".join(whole) + " (all)")
    if part:
        txt.append(", ".join(part))
    if out:
        txt.append("outside: " + ", ".join(out))
    return "; ".join(txt)


def trail_fit(res: OverlayResult, copy: int) -> Optional[dict]:
    """Over a copy's found leaning columns (streaks): the deposit's length along its long axis against the drawn step
    per layer, least squares → the slope (how many steps the trail shows, ours; a column of n layers draws n − 1) and
    the intercept (µm, about one footprint).  None with fewer than 3 columns or fewer than 2 different steps."""
    pts = []
    for r in res.rows:
        if (r["kind"] == "feature" and r["copy"] == copy and r["status"] == "found" and r.get("shape") == "streak"
                and r.get("drawn_travel_um") and r.get("length_um") is not None):
            step = float(r["drawn_travel_um"]) / max(1, int(r["n_layers"]) - 1)
            pts.append((step, float(r["length_um"])))
    if len(pts) < 3 or len({round(p[0], 6) for p in pts}) < 2:
        return None
    A = np.array([[p[0], 1.0] for p in pts])
    y = np.array([p[1] for p in pts])
    (b, a), *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ np.array([b, a])
    sd = float(np.sqrt(np.sum(resid ** 2) / max(1, len(pts) - 2)))
    return {"layers": float(b), "intercept_um": float(a), "residual_um": sd, "n": len(pts)}


def summary_lines(res: OverlayResult) -> list:
    """The short text summary: registration per copy, then per design series (found, shape, width, trail)."""
    img, fm = res.image, res.feature_map
    out = [f"as-printed overlay (ours): {img.name} (sha256 {img.sha256[:12]}) against {fm.source}",
           f"bead widths: {res.profile_label}; {res.deposit_count} dark deposits found"]
    if not res.copies:
        out += [f"  {n}" for n in res.notes]
        return out
    for cf in res.copies:
        reg = cf.registration
        frame = [r for r in res.rows if r["kind"] == "feature" and r["copy"] == cf.number]
        n_in = sum(1 for r in frame if r["status"] != "outside")
        n_found = sum(1 for r in frame if r["status"] == "found")
        n_merged = sum(1 for r in frame if r["status"] == "merged")
        out.append(f"copy {cf.number}: registered on {cf.n_registered} of {cf.n_features} features, residual "
                   f"{cf.rms_um:.1f} µm rms; scale {reg.um_per_px:.4g} µm/px"
                   + (f" ± {cf.scale_unc_pct:.2g} %" if cf.scale_unc_pct is not None else "")
                   + f", rotation {reg.rotation_deg:+.1f}°; {n_in} of {len(frame)} features in the image"
                   + (" (part of the design)" if n_in < len(frame) else "")
                   + f", {n_found} found (matched share {n_found / max(1, n_in):.0%})"
                   + (f", {n_merged} joined to a larger dark region" if n_merged else ""))
        if n_in < len(frame):
            out.append("  in the image: " + _which_part(frame))
        for a in cf.ambiguous:
            out.append(f"  ambiguous: {a}")
    out += [f"  {n}" for n in res.notes]
    for cf in res.copies:
        out.append(f"copy {cf.number}, per series (found / in the image; shape; median width; median trail ÷ drawn):")
        series: dict = {}
        for r in res.rows:
            if r["kind"] == "feature" and r["copy"] == cf.number:
                series.setdefault(r["series"], []).append(r)
        for s, rs in series.items():
            fr = [r for r in rs if r["status"] == "found"]
            n_in = sum(1 for r in rs if r["status"] != "outside")
            shapes = {}
            for r in fr:
                shapes[r["shape"]] = shapes.get(r["shape"], 0) + 1
            w = [r["width_um"] for r in fr if r.get("width_um") is not None]
            tr = [r["trail_ratio"] for r in fr if r.get("trail_ratio") is not None]
            bead = rs[0].get("drawn_bead_um")
            nm = sum(1 for r in rs if r["status"] == "merged")
            out.append(f"  {s}: {len(fr)}/{n_in}" + (f" (+{nm} joined)" if nm else "")
                       + (f"; {', '.join(f'{v} {k}' for k, v in sorted(shapes.items()))}" if shapes else "")
                       + (f"; width {np.median(w):.0f} µm (drawn bead {bead:g} µm)" if w and bead else "")
                       + (f"; trail {np.median(tr):.2f} × drawn" if tr else ""))
        tf = trail_fit(res, cf.number)
        if tf:
            n_design = max((int(r["n_layers"]) for r in res.rows if r["kind"] == "feature" and r["copy"] == cf.number
                            and r.get("drawn_travel_um")), default=0)
            out.append(f"  leaning columns: deposit length = {tf['intercept_um']:.0f} µm + {tf['layers']:.1f} × the "
                       f"drawn step per layer over {tf['n']} columns (residual {tf['residual_um']:.0f} µm): the trails "
                       f"show about {tf['layers']:.0f} of the {max(0, n_design - 1)} steps drawn ({n_design} layers)")
    ex = [r for r in res.rows if r["kind"] == "extra"]
    inside = [r for r in ex if r["copy"] != ""]
    out.append(f"extras: {len(inside)} deposit(s) inside a copy's design area, {len(ex) - len(inside)} outside "
               f"(narrower than {EXTRA_MIN_LW:g} line widths not listed)")
    for r in inside[:12]:
        out.append(f"  {r['feature_id']}: {r['shape']} {r['length_um']:g} × {r['width_um']:g} µm, {r['note']}")
    return out


def overlay_drawing(res: OverlayResult) -> Overlay:
    """The plan's features over the image: the drawn footprint's outline per feature, its id, coloured by status;
    the measured base as a point; extras boxed."""
    ov = Overlay()
    if not res.copies:
        return ov
    fm = res.feature_map
    by = {(r["copy"], r["feature_id"]): r for r in res.rows if r["kind"] == "feature"}
    for cf in res.copies:
        reg = cf.registration
        for f in fm.features:
            r = by.get((cf.number, f.id))
            if r is None or r["status"] == "outside":
                continue
            col = STATUS_COLOURS[r["status"]]
            g = _feature_outline_mm(f, float(r.get("drawn_bead_um") or fm.line_width_um) / 1000.0)
            polys = [g] if hasattr(g, "exterior") else list(getattr(g, "geoms", []))
            for pg in polys:
                xy = reg.to_image(np.asarray(pg.exterior.coords, float))
                ov.polylines.append(([tuple(map(float, p)) for p in xy], col, ""))
            q = _feature_ref_px(reg, f)
            if r["status"] == "found" and r.get("image_x_px") is not None:
                ov.points.append(((float(r["image_x_px"]), float(r["image_y_px"])), "#00E5FF", ""))
            ov.text.append(((float(q[0]) + 4, float(q[1]) + 4), f.id, col))
        c = reg.to_image(np.asarray(fm.features[0].xy_mm, float))
        ov.text.append(((float(c[0]) - 40, float(c[1]) - 60), f"copy {cf.number}", "#FFFFFF"))
    for r in res.rows:
        if r["kind"] != "extra" or r["copy"] == "":
            continue
        x, y = float(r["image_x_px"]), float(r["image_y_px"])
        h = max(6.0, 0.6 * float(r["length_um"]) / res.copies[0].registration.um_per_px)
        ov.boxes.append(((x - h, y - h, x + h, y + h), STATUS_COLOURS["extra"], r["feature_id"]))
    return ov


def rows_csv(rows: list) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(CSV_COLUMNS), lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in CSV_COLUMNS})
    return buf.getvalue()


def thresholds() -> dict:
    """The registered thresholds this listing used (name → value)."""
    return {"DETECT_RATIO": DETECT_RATIO, "BACKGROUND_WINDOW_X": BACKGROUND_WINDOW_X, "FOUND_TOL_LW": FOUND_TOL_LW,
            "DISC_ASPECT_MAX": DISC_ASPECT_MAX, "COPY_MIN_SHARE": COPY_MIN_SHARE,
            "AMBIGUOUS_MARGIN": AMBIGUOUS_MARGIN, "EXTRA_MIN_LW": EXTRA_MIN_LW, "CHAIN_STEP_MM": CHAIN_STEP_MM,
            "CHAIN_GAP_LAYERS": CHAIN_GAP_LAYERS, "PATH_JOIN_MM": PATH_JOIN_MM}


def write_overlay(res: OverlayResult, out_dir: Union[str, Path], *, overwrite: bool = False,
                  max_px: int = 1800) -> dict:
    """overlay.png, differences.csv, summary.txt and provenance.json in `out_dir` (never the image's folder; an
    existing differences.csv only with overwrite) → {"png", "csv", "summary", "provenance"}."""
    from .review import render_overlay
    from .pipeline import _versions
    out = Path(out_dir)
    if res.image.path is not None:
        ip = Path(res.image.path).resolve().parent
        o = out.resolve()
        if o == ip or ip in o.parents:
            raise ValueError(f"{out} is inside the image's folder {ip} — the raw image's folder stays untouched; "
                             "choose a processed folder beside it")
    if (out / "differences.csv").exists() and not overwrite:
        raise FileExistsError(f"{out / 'differences.csv'} exists (overwrite to replace it)")
    out.mkdir(parents=True, exist_ok=True)
    title = (f"{res.image.name} — {res.feature_map.name}: "
             + (", ".join(f"copy {cf.number} {cf.n_registered}/{cf.n_features} registered" for cf in res.copies)
                or "not registered") + " (ours)")
    png = render_overlay(res.image, overlay_drawing(res), max_px=max_px, title=title)
    (out / "overlay.png").write_bytes(png)
    (out / "differences.csv").write_text(rows_csv(res.rows), encoding="utf-8")
    lines = summary_lines(res)
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    prov = {"what": "as-printed overlay: a top view registered on its design by the design's spacing; differences "
                    "per feature (ours) — first looks, not calibration values",
            "image": {"file": res.image.name, "sha256": res.image.sha256, "size_px": [res.image.width,
                                                                                     res.image.height]},
            "design": {"source": res.feature_map.source, "kind": res.feature_map.kind,
                       "features": len(res.feature_map.features), "notes": res.feature_map.notes},
            "bead_widths": res.profile_label,
            "scale_given": res.scale_given.as_dict() if res.scale_given else None,
            "copies": [{"copy": cf.number, "registration": cf.registration.as_dict(),
                        "registered": cf.n_registered, "features": cf.n_features, "rms_um": cf.rms_um,
                        "scale_unc_pct": cf.scale_unc_pct, "mirror_matches": cf.mirror_matches,
                        "shift_matches": cf.shift_matches, "ambiguous": cf.ambiguous, "notes": cf.notes}
                       for cf in res.copies],
            "thresholds": thresholds(), "notes": res.notes, "versions": _versions(),
            "raw_data": "the image was read in place and never modified (sha256 of the file as stored)"}
    (out / "provenance.json").write_text(json.dumps(prov, indent=1, ensure_ascii=False, default=str),
                                         encoding="utf-8")
    return {"png": str(out / "overlay.png"), "csv": str(out / "differences.csv"), "summary": str(out / "summary.txt"),
            "provenance": str(out / "provenance.json")}


# --------------------------------------------------------------------------- #
# the registry of assumed values
# --------------------------------------------------------------------------- #
def _register_assumptions() -> None:
    from ..assumptions import Assumption, register
    mod = __name__

    def val(name):
        return lambda: globals()[name]
    rows = [
        ("DETECT_RATIO", "× substrate", "a pixel of a top view is deposit when darker than this share of the local "
         "substrate brightness (the as-printed overlay's deposits)",
         "ours: the 2026-12-08 overview's deposits read 0.2-0.4 of the substrate, its texture above 0.7 [ASSUMED]",
         "", "inner"),
        ("BACKGROUND_WINDOW_X", "× deposit", "the local substrate brightness is a median over a window this many times "
         "the widest expected deposit", "ours: wide enough that a deposit fills less than half the window [ASSUMED]",
         "", "inner"),
        ("FOUND_TOL_LW", "× line width", "a design feature counts as found when a deposit of a fitting size has its "
         "centre (a streak: its base end) within this many line widths of where the registration puts it",
         "ours [ASSUMED]", "an overlay of a print whose features were measured by hand", "decides"),
        ("DISC_ASPECT_MAX", "length ÷ width", "a deposit no longer than this many times its width is called a disc in "
         "the overlay's listing; longer, a streak", "ours [ASSUMED]", "", "decides"),
        ("COPY_MIN_SHARE", "share", "another copy of the design is reported when at least this share of the first "
         "copy's registered features register on the deposits left", "ours [ASSUMED]", "", "decides"),
        ("AMBIGUOUS_MARGIN", "features", "a mirror-image or one-pitch-shifted placement matching within this many "
         "features of the chosen one makes the overlay's registration ambiguous",
         "ours: the whole-coupon layout fit's margin of 3 [ASSUMED]", "", "decides"),
        ("EXTRA_MIN_LW", "× line width", "deposits narrower than this many line widths are not listed as extras",
         "ours: substrate texture [ASSUMED]", "", "inner"),
        ("CHAIN_STEP_MM", "mm", "when a .lsp's Arcs are chained into drop columns for the overlay, a column's centre "
         "moves at most this far from one layer to the next", "ours: ten times the steepest lean steps printed so far "
         "(about 4.3 µm per layer) [ASSUMED]", "", "inner"),
        ("CHAIN_GAP_LAYERS", "layers", "a drop column may skip this many layers (a drop left out by growth matching) "
         "and stay one column in the overlay's map", "ours [ASSUMED]", "", "inner"),
        ("PATH_JOIN_MM", "mm", "paths of a .lsp whose centre lines come this close over all layers are one feature of "
         "the overlay's map (one connected deposit seen from above)", "ours: about one line width of the presets "
         "[ASSUMED]", "", "inner"),
    ]
    for name, unit, decides, source, measured_by, group in rows:
        register(Assumption(name, mod, val(name), unit, decides, source, measured_by, group))
    from . import layout as _lay
    register(Assumption(
        "PLAN_FOOTPRINT_LW", "ajslice.calib_images.layout", lambda: _lay.PLAN_FOOTPRINT_LW, "× line width",
        "a print's feature (a drop column, a path) registers on a deposit no narrower than the first number times the "
        "design's line width and spreading at most the second times it beyond its drawn geometry",
        "ours: the 2026-10-28 coupon's pillar footprints were 2.9-3.8 line widths, a 2026-12-07 foot disc about 4.3; "
        "both ends left wide [ASSUMED]", "", "inner"))
    register(Assumption(
        "PLAN_LENGTH_SLACK", "ajslice.calib_images.layout", lambda: _lay.PLAN_LENGTH_SLACK, "×",
        "a print's deposit may be this much longer than its drawn footprint and still register on it (scale error, "
        "overspray)", "ours [ASSUMED]", "", "inner"))


_register_assumptions()


__all__ = ["CSV_COLUMNS", "CopyFit", "Deposit", "OverlayResult", "as_printed_overlay", "find_deposits",
           "header_preset", "overlay_drawing", "plan_map", "register_copies", "rows_csv", "series_of",
           "summary_lines", "thresholds", "write_overlay"]
