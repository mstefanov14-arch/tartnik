"""
ajslice.calib_images.classify — the sorting helper: for each image in a folder, the view (top / side / Keyence height
map / overview / angle array) and which coupon row / feature it shows, with a confidence.  It answers meta.md's
"which image shows which coupon feature" as a PROPOSAL written to the output folder — never into the raw folder.

The rules are heuristics (ours, [ASSUMED]) on a ¼-size copy of each image:
  height_map   a black screenshot frame + a saturated blue → orange colour bar (Keyence);
  top          dark deposits on a textured substrate (sharp texture everywhere);
  side         a blurred background with bright thin strands / slabs (the camera looks along the substrate);
  overview     many dark features of several kinds (a low-magnification view of the coupon).
Rows from the dark (top) or bright (side) shapes: long parallel traces + an L → lines L / mark M (+ walls W when three
short thick traces lie above); two long traces side by side → one gap-comb pair G (which one: ranked across the folder
by the opening, see `classify_images`); one big disc → a pad D (spiral bands visible → D4, faint → D8, none → D16, the
rule read off the image that shows all three pads); a row of discs → pads + pillars, pillars (spacing / size ≈ 2.6)
or the angle row's footprints (≈ 4.4).  Side views: ≥ 10 strands → an angle ARRAY; leaning strands → the angle row A;
3 upright strands → the pillar row P; bright slabs → walls W.  Every proposal says its evidence; maintainer confirms.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Union

import numpy as np

from ._img import otsu, smooth
from .types import FeatureMap, Image, ImageClass


def _small(img: Image, step: int = 4) -> np.ndarray:
    return smooth(img.gray(), 1.0)[::step, ::step]


def _dark_blobs(g: np.ndarray, valid: np.ndarray, step: int, frac: float = 0.5) -> list:
    from scipy import ndimage as ndi
    from skimage.measure import regionprops
    # NMC / LFP deposits are near-black on the steel: darker than half the substrate's median brightness
    gs = smooth(g, 1.5)
    med = float(np.median(gs[valid])) if valid.any() else 0.0
    if med <= 0.05:
        return []
    m = valid & (gs < frac * med)
    m = ndi.binary_opening(m, iterations=1)
    lab, n = ndi.label(m)
    H, W = g.shape
    out = []
    for rp in regionprops(lab):
        if rp.area < 25:
            continue
        r0, c0, r1, c1 = rp.bbox
        edge = r0 <= 1 or c0 <= 1 or r1 >= H - 1 or c1 >= W - 1
        out.append({"c": (rp.centroid[1] * step, rp.centroid[0] * step), "maj": rp.axis_major_length * step,
                    "min": max(rp.axis_minor_length, 1.0) * step, "ang": math.degrees(rp.orientation),
                    "area": rp.area * step * step, "solidity": rp.solidity, "edge": edge,
                    "fill": rp.extent})
    return out


def _bright_strands(g: np.ndarray, step: int) -> list:
    from scipy import ndimage as ndi
    from skimage.measure import regionprops
    ridge = g - smooth(g, 12.0)
    noise = 1.4826 * float(np.median(np.abs(ridge - np.median(ridge))))
    m = ridge > max(4.0 * noise, 0.02)
    m = ndi.binary_opening(m, iterations=1)
    lab, n = ndi.label(m)
    out = []
    for rp in regionprops(lab):
        if rp.area < 15:
            continue
        h = (rp.bbox[2] - rp.bbox[0]) * step
        w = (rp.bbox[3] - rp.bbox[1]) * step
        out.append({"c": (rp.centroid[1] * step, rp.centroid[0] * step), "h": h, "w": w,
                    "maj": rp.axis_major_length * step, "min": max(rp.axis_minor_length, 1.0) * step,
                    "ang": math.degrees(rp.orientation), "area": rp.area * step * step})
    return out


def _texture(g: np.ndarray) -> float:
    """High-frequency energy relative to brightness: sharp substrate texture (top views) vs blur (side views)."""
    from scipy import ndimage as ndi
    lap = np.abs(ndi.laplace(g.astype(np.float32)))
    return float(np.median(lap) / max(float(np.median(g)), 1e-3))


def _spiral_band_fraction(img: Image, c, r_px: float) -> float:
    """Share of 72 rays with a light band between 0.15 R and 0.85 R of a dark disc (the pad rule)."""
    from scipy.signal import find_peaks
    from ._img import sample
    g = smooth(img.gray(), max(1.0, r_px / 120.0))
    rs = np.arange(0.15 * r_px, 0.85 * r_px, 0.5)
    inside = sample(g, c[0] + 0.0 * rs, c[1] + rs)
    core = float(np.nanpercentile(inside, 10))
    bg = float(np.nanmedian(sample(g, c[0] + 1.3 * r_px * np.cos(np.linspace(0, 6.28, 36)),
                                   c[1] + 1.3 * r_px * np.sin(np.linspace(0, 6.28, 36)))))
    prom = 0.12 * max(bg - core, 1e-6)
    hits = 0
    for a in np.linspace(0, 2 * np.pi, 72, endpoint=False):
        p = sample(g, c[0] + np.cos(a) * rs, c[1] + np.sin(a) * rs)
        if np.isfinite(p).mean() < 0.9:
            continue
        p = np.where(np.isfinite(p), p, np.nanmedian(p))
        pk, _ = find_peaks(p, prominence=prom, width=max(2.0, r_px / 60.0))
        hits += 1 if len(pk) else 0
    return hits / 72.0


def classify_image(img: Image, feature_map: Optional[FeatureMap] = None) -> ImageClass:
    """One image → ImageClass (view, rows, proposed feature ids, confidence, the evidence in one line)."""
    from .heightmap import find_colorbar, find_map_area
    from .scale import find_scale_bar
    step = 4
    g = _small(img, step)
    frame = img.pixels[::step, ::step].max(axis=2) < 18
    black = float(frame.mean())
    bar = find_scale_bar(img)
    bar_px = round(float(bar[1][0] - bar[0][0]), 1) if bar else None
    ic = ImageClass(img.name, img.sha256, "unknown", scale_bar_px=bar_px)
    if black > 0.3:
        cb = find_colorbar(img)
        mb = find_map_area(img)
        valid = np.zeros_like(frame)
        if mb:
            x0, y0, x1, y1 = [int(v / step) for v in mb]
            valid[y0:y1, x0:x1] = True
        # the colour overlay lifts the deposits' brightness: a milder darkness cut on screenshots [ASSUMED]
        blobs = [b for b in _dark_blobs(g, valid & ~frame, step, frac=0.75) if b["area"] > 2000]
        if cb is None:
            ic.view = "top"
            ic.reason = f"Keyence screenshot ({black:.0%} black frame) without a colour bar: the optical layer"
            ic.confidence = 0.7
        else:
            ic.view = "height_map"
            ic.reason = f"Keyence height-map screenshot: {black:.0%} black frame, colour bar at {tuple(int(v) for v in cb)}"
            ic.confidence = 0.95
        _rows_from_dark(ic, blobs, img, screenshot=True)
        return ic
    tex = _texture(g)
    valid = g > 0.02
    blobs = _dark_blobs(g, valid, step)
    big = [b for b in blobs if b["area"] > 0.0015 * img.width * img.height]
    if float(np.median(g)) < 0.2:                       # a dark frame with bright strands: a side view against shadow
        strands = [s for s in _bright_strands(g, step) if s["h"] > 0.04 * img.height]
        ic.view = "side"
        ic.reason = f"dark background (median {float(np.median(g)):.2f}) with {len(strands)} bright strands"
        ic.confidence = 0.6
        _rows_from_side(ic, strands, img)
        return ic
    if tex >= 0.1 and big:
        ic.view = "top"
        ic.reason = f"sharp substrate texture ({tex:.3f}), {len(big)} dark deposits"
        ic.confidence = 0.8
        _rows_from_dark(ic, big, img)
        return ic
    strands = [s for s in _bright_strands(g, step) if s["h"] > 0.04 * img.height or s["w"] > 0.08 * img.width]
    ic.view = "side"
    ic.reason = f"blurred background (texture {tex:.3f}), {len(strands)} bright strands / slabs"
    ic.confidence = 0.7 if tex < 0.1 else 0.4
    _rows_from_side(ic, strands, img)
    return ic


def _rows_from_dark(ic: ImageClass, blobs: list, img: Image, screenshot: bool = False) -> None:
    if not blobs:
        ic.reason += "; no dark deposit"
        return
    interior = [b for b in blobs if not b["edge"]] or blobs
    long_h = [b for b in interior if b["maj"] / b["min"] > 8 and abs(b["ang"]) > 60]      # horizontal (ang ~ ±90)
    long_v = [b for b in blobs if b["maj"] / b["min"] > 3 and abs(b["ang"]) < 30]          # vertical
    thick_h = [b for b in interior if 2.5 < b["maj"] / b["min"] <= 8 and abs(b["ang"]) > 60]
    discs = [b for b in interior if b["maj"] / b["min"] < 1.6 and b["solidity"] > 0.85]
    Lshape = [b for b in interior if b["solidity"] < 0.55 and b["maj"] / b["min"] < 3]
    kinds = sum(1 for x in (long_h, long_v, thick_h, discs) if x)
    ev = f"{len(long_h)} long horizontal, {len(long_v)} vertical, {len(thick_h)} short thick, {len(discs)} disc(s)"
    if (len(interior) >= 9 and kinds >= 2) or (len(long_v) >= 3 and len(discs) >= 3):
        ic.view = "overview"
        ic.rows = [r for r, ok in (("A", len(discs) >= 3), ("G", len(long_v) >= 4), ("L", len(long_h) >= 2),
                                   ("W", len(thick_h) >= 2), ("M", bool(Lshape))) if ok]
        ic.reason += f"; overview: {ev}"
        ic.confidence = 0.6
        return
    if len(long_h) >= 4 and not Lshape:
        ic.view = "angle_array"
        ic.rows = ["array"]
        ic.reason += f"; {ev}, no L mark: rows of streaks — an angle-array section seen from the top (which: unknown)"
        ic.confidence = 0.45
        return
    if len(long_h) >= 3:
        ic.rows = ["L"] + (["M"] if Lshape else []) + (["W"] if len(thick_h) >= 2 else [])
        ic.features = ["L1", "L2", "L3"] + (["M"] if Lshape else []) + (["W10", "W25", "W50"] if len(thick_h) >= 3 else [])
        ic.reason += f"; {ev}" + ("; an L mark" if Lshape else "")
        ic.confidence = min(0.9, ic.confidence + 0.1)
        return
    if thick_h and not long_v and not discs:
        ic.rows = ["W"]
        ic.features = []
        ic.alternatives = ["W10", "W25", "W50"]
        ic.reason += f"; {ev}: walls (which: by length / width or the map position)"
        ic.confidence = 0.5
        return
    pairs = [b for b in long_v if b["maj"] > 0.5 * img.height]
    if pairs and len(discs) <= 1:
        ic.rows = ["G"]
        ic.reason += f"; {ev}: one gap-comb pair (which: ranked by the opening across the folder)"
        ic.confidence = 0.6
        return
    if discs:
        d = sorted(discs, key=lambda b: b["c"][0])
        if len(d) == 1:
            b = max(d, key=lambda b: b["area"])
            r = math.sqrt(b["area"] / math.pi)
            frac = _spiral_band_fraction(img, b["c"], r)
            if screenshot:
                ic.rows = ["D"] if r > 0.08 * img.width else ["P/A?"]
                ic.alternatives = ["D4", "D8", "D16"] if ic.rows == ["D"] else ["P25", "P50", "P100", "stray deposit"]
                ic.reason += f"; one disc Ø{2 * r:.0f} px (which one: neighbours / colour range; spiral bands on " \
                             f"{frac:.0%} of the rays)"
                ic.confidence = min(ic.confidence, 0.5)
                return
            pid = "D4" if frac > 0.6 else ("D8" if frac > 0.2 else "D16")
            ic.rows = ["D"]
            ic.features = [pid]
            ic.alternatives = [x for x in ("D4", "D8", "D16") if x != pid]
            ic.reason += f"; one pad, spiral bands on {frac:.0%} of the rays (> 60 % D4, 20–60 % D8, < 20 % D16 " \
                         "[ASSUMED, read off the image with all three pads])"
            ic.confidence = 0.55 if 0.15 < frac < 0.25 or 0.55 < frac < 0.65 else 0.65
            return
        # a row of discs: spacing / size tells pads (≈ 2), pillars (≈ 2.6) and the angle row (≈ 4.4)
        rows_y = {}
        roundish = sorted([b for b in interior if b["maj"] / b["min"] < 3.0 and b["solidity"] > 0.7],
                          key=lambda b: b["c"][0])
        for b in roundish:
            rows_y.setdefault(round(b["c"][1] / (0.06 * img.height)), []).append(b)
        groups = sorted(rows_y.values(), key=lambda v: np.mean([b["c"][1] for b in v]))
        rows, feats = [], []
        for grp in groups:
            if len(grp) < 2:
                continue
            xs = sorted(b["c"][0] for b in grp)
            sp = float(np.median(np.diff(xs)))
            sz = float(np.median([math.sqrt(b["area"] / math.pi) * 2 for b in grp]))
            ratio = sp / max(sz, 1.0)
            el = [b["maj"] / b["min"] for b in sorted(grp, key=lambda b: b["c"][0])]
            # the angle row's footprints stretch along x as the lean grows (A90 → A40) [ASSUMED]
            leaning = len(el) >= 3 and (el[-1] - el[0]) > 0.3 and np.all(np.diff(el) > -0.15)
            if leaning:
                rows.append("A")
                feats += ["A90", "A70", "A60", "A50", "A40"][:len(grp)]
            elif ratio < 2.3:
                rows.append("D")
                feats += ["D4", "D8", "D16"][:len(grp)]
            elif ratio < 3.4:
                rows.append("P")
                feats += ["P25", "P50", "P100"][:len(grp)]
            else:
                rows.append("A")
                feats += ["A90", "A70", "A60", "A50", "A40"][:len(grp)]
            ic.reason += f"; row of {len(grp)} discs, spacing/size {ratio:.1f}"
        ic.rows = rows
        ic.features = feats
        ic.confidence = 0.6 if rows else 0.3
        if any(b["edge"] for b in blobs) and rows:
            ic.reason += " (a feature at the edge: which ones exactly → anchors)"
            ic.confidence = min(ic.confidence, 0.5)
        return
    ic.reason += f"; {ev}: no coupon pattern recognised"
    ic.confidence = 0.2


def _rows_from_side(ic: ImageClass, strands: list, img: Image) -> None:
    upright = [s for s in strands if s["h"] > 1.5 * s["w"]]
    slabs = [s for s in strands if s["w"] > 3 * s["h"] and s["w"] > 0.08 * img.width]
    if len(upright) >= 10:
        ic.view = "angle_array"
        ic.rows = ["array"]
        ic.reason += f"; {len(upright)} upright strands: an angle-array section (A–D: which one is not known)"
        ic.confidence = 0.6
        return
    lean = [s for s in upright if 8 < abs(s["ang"]) < 45]
    if len(upright) >= 4 and len(lean) >= 2:
        ic.rows = ["A"]
        ic.features = ["A90", "A70", "A60", "A50", "A40"]
        ic.reason += f"; {len(upright)} strands, {len(lean)} leaning: the angle sweep row"
        ic.confidence = 0.6
        return
    rows = []
    if slabs:
        rows.append("W")
    if 2 <= len(upright) <= 4:
        rows.append("P")
    ic.rows = rows
    ic.features = (["P25", "P50", "P100"] if "P" in rows else []) + (["W10", "W25", "W50"] if "W" in rows else [])
    ic.reason += f"; {len(upright)} upright strands, {len(slabs)} slabs"
    ic.confidence = 0.55 if rows else 0.25


def _pair_rank_key(img: Image) -> tuple:
    """(open fraction, opening / line width, merged width / frame) of the one gap pair in the image (scale-free)."""
    from .design import DesignFeature
    from .measure_more import measure_pair
    from .pipeline import _auto_point
    from .types import FeatureMap, Registration
    f = DesignFeature("G?", "gap", 10, (0.0, 0.0), [[(-0.065, -0.4), (-0.065, 0.4)], [(0.065, -0.4), (0.065, 0.4)]],
                      value=75.0)
    fm = FeatureMap("pair", "classify", [f])
    c = _auto_point(img)
    s = img.height / 0.9                                # ~ the pair's 0.8 mm spans the frame height [ASSUMED]
    reg = Registration("top", s, 0.0, (c[0], c[1]), True, [], None, fm)
    m = measure_pair(img, reg, f, "open", {"line_um": 105.0 * 1000.0 / s * s / 1000.0})
    a = m.alternates
    lw = a.get("line_width_um") or 0.0
    op = a.get("opening_median_um") or 0.0
    tot = a.get("total_width_um") or 0.0
    return (float(a.get("open_fraction") or 0.0), op / lw if lw else 0.0, tot)


def classify_images(folder: Union[str, Path], feature_map: Optional[FeatureMap] = None, *,
                    pattern: str = "*") -> list:
    """Every image file in `folder` (jpg / jpeg / png / tif / tiff / bmp; read only) → [ImageClass], sorted by
    file name.  Images are loaded one at a time.  Gap-comb pairs seen one per image at the same magnification (the
    same scale-bar length) are ranked by their opening (merged ones by the merged bar's width) and given the comb's
    gaps in order when the counts match."""
    from .scale import IMAGE_SUFFIXES, load_image
    files = sorted(p for p in Path(folder).glob(pattern) if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())
    out, pair_keys = [], {}
    for p in files:
        img = load_image(p)
        ic = classify_image(img, feature_map)
        if ic.rows == ["G"] and ic.view == "top":
            try:
                pair_keys[ic.file] = (_pair_rank_key(img), ic.scale_bar_px)
            except Exception:                            # a pair the measure cannot read: leave it unranked
                pass
        out.append(ic)
        del img
    gaps = sorted(f.value for f in (feature_map.features if feature_map else []) if f.group == "gap" and f.value)
    by_bar: dict = {}
    for fname, (key, bar) in pair_keys.items():          # the same magnification: bar lengths within 1 %
        k = next((b for b in by_bar if bar and abs(b - bar) <= 0.01 * bar), bar or 0)
        by_bar.setdefault(k, []).append((key, fname))
    for bar, items in by_bar.items():
        items.sort(key=lambda t: (t[0][0] >= 0.95, t[0][0], t[0][1], t[0][2]))
        if gaps and len(items) == len(gaps):
            for (key, fname), g in zip(items, gaps):
                ic = next(c for c in out if c.file == fname)
                ic.features = [f"G{g:g}"]
                ic.reason += (f"; ranked {items.index((key, fname)) + 1}/{len(items)} by the opening (open on "
                              f"{key[0]:.0%} of the length, opening / line width {key[1]:.2f}, merged width "
                              f"{key[2]:.0f} µm-equivalent) → G{g:g}")
                ic.alternatives = [f"G{x:g}" for x in gaps if x != g][:2]
                ic.confidence = 0.6
        else:
            for key, fname in items:
                ic = next(c for c in out if c.file == fname)
                ic.alternatives = [f"G{x:g}" for x in gaps]
                ic.reason += f"; {len(items)} pair images vs {len(gaps)} comb gaps: not ranked"
    return out


def mapping_rows(classes) -> list:
    """[ImageClass] → rows for the proposed mapping CSV / JSON (file, sha256, view, rows, features, confidence,
    reason, alternatives)."""
    return [c.as_dict() for c in classes]


__all__ = ["classify_image", "classify_images", "mapping_rows"]
