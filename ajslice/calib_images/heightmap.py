"""
ajslice.calib_images.heightmap — Keyence height-map SCREENSHOTS (no CSV / VK4 export exists for the 2026-10-28 set):
the colour scale bar (top-left of the screenshot) is sampled into a colour → z table and every map pixel is looked up
in it.  The bar's labelled range is typed by the user (no OCR).

The Keyence overlay is semi-transparent over the optical image, so a map pixel's brightness is the optical image's
and its HUE carries the height: the lookup matches hue along the bar (the bar's hue runs monotonically blue → cyan →
green → yellow → orange), weighted by chroma.  Pixels with too little chroma (the black frame, the dark NMC where the
Keyence reads nothing, white text) or with a hue outside the bar (the violet Keyence paints BELOW the bar's range)
are invalid (NaN) — counted, never guessed.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from .types import HeightMap, Image


def _hsv(rgb: np.ndarray) -> tuple:
    from skimage.color import rgb2hsv
    h = rgb2hsv(rgb.astype(np.float32) / 255.0)
    return h[..., 0] * 360.0, h[..., 1], h[..., 2]


def find_colorbar(img: Image) -> Optional[tuple]:
    """The colour bar's box (x0, y0, x1, y1) px: the narrow vertical strip of saturated colours on the black frame
    (Keyence: top-left).  None if not found."""
    from scipy import ndimage as ndi
    H, W = img.height, img.width
    sub = img.pixels[: int(H * 0.5), : int(W * 0.15)]
    hue, sat, val = _hsv(sub)
    m = (sat > 0.5) & (val > 0.35)
    lab, n = ndi.label(m)
    best = None
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if h < 80 or w < 6 or h < 5 * w:
            continue
        hs = hue[sl][lab[sl] == i]
        if np.ptp(np.where(hs > 300, hs - 360, hs)) < 120:       # a real bar spans blue → orange
            continue
        if best is None or h * w > best[0]:
            best = (h * w, sl)
    if best is None:
        return None
    sl = best[1]
    return (float(sl[1].start), float(sl[0].start), float(sl[1].stop - 1), float(sl[0].stop - 1))


def find_map_area(img: Image) -> Optional[tuple]:
    """The height-map area's box (x0, y0, x1, y1) px: the largest non-black rectangle of the screenshot."""
    from scipy import ndimage as ndi
    g = img.pixels.max(axis=2)
    m = g > 18
    m = ndi.binary_opening(m, iterations=3)
    lab, n = ndi.label(m)
    if n == 0:
        return None
    sizes = ndi.sum(m, lab, range(1, n + 1))
    i = int(np.argmax(sizes)) + 1
    sl = ndi.find_objects(lab)[i - 1]
    box = (float(sl[1].start), float(sl[0].start), float(sl[1].stop - 1), float(sl[0].stop - 1))
    if (box[2] - box[0]) * (box[3] - box[1]) < 0.05 * img.width * img.height:
        return None
    # a screenshot's map is a rectangle with a black frame around it: shrink by 3 px to stay off the frame edge
    return (box[0] + 3, box[1] + 3, box[2] - 3, box[3] - 3)


def _bar_lut(img: Image, box: Sequence[float], z_range_um: Sequence[float]) -> tuple:
    """(rgb N×3, hue N (unwrapped, deg), z N) from the bar's centre columns, bottom → top."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    w = max(1, x1 - x0 + 1)
    c0, c1 = x0 + int(0.25 * w), x0 + int(0.75 * w) + 1
    strip = img.pixels[y0:y1 + 1, c0:c1].astype(np.float32)
    rgb = np.median(strip, axis=1)[::-1]                     # bottom → top
    hue, sat, val = _hsv(rgb[None, :, :].astype(np.uint8))
    hue = hue[0]
    # unwrap: the bar runs from blue (~240°) down through 0° (red) — keep it monotonic decreasing
    hu = np.where(hue > 300.0, hue - 360.0, hue)
    zlo, zhi = float(z_range_um[0]), float(z_range_um[1])
    z = np.linspace(zlo, zhi, len(rgb))
    return rgb, hu, z


def read_height_map(img: Image, colorbar_box: Optional[Sequence[float]], z_range_um: Sequence[float], *,
                    map_box: Optional[Sequence[float]] = None, max_residual: float = 40.0,
                    min_chroma: float = 0.16, smooth_px: float = 2.0) -> HeightMap:
    """Colour → height.  colorbar_box (x0, y0, x1, y1) px (None: find_colorbar); z_range_um = (bottom label, top
    label) of the bar; map_box (None: find_map_area).  Each map pixel takes the z of the bar row with the nearest HUE
    (interpolated; the overlay is semi-transparent, so brightness is the optical image's), after a light smoothing
    (σ = smooth_px) that averages out the substrate's sparkles; a pixel with chroma below `min_chroma` or a hue more
    than `max_residual`/4 degrees outside the bar's hue range is invalid (NaN).  residual = the hue distance to the bar
    (deg) scaled to 0–441 like an RGB distance (for the API)."""
    from scipy import ndimage as ndi
    if z_range_um is None or len(z_range_um) != 2 or float(z_range_um[1]) <= float(z_range_um[0]):
        raise ValueError("height map: z_range_um = (bottom label, top label) of the colour bar, bottom < top")
    cb = tuple(colorbar_box) if colorbar_box is not None else find_colorbar(img)
    if cb is None:
        raise ValueError("height map: no colour bar found — give its box (x0, y0, x1, y1)")
    mb = tuple(map_box) if map_box is not None else find_map_area(img)
    if mb is None:
        raise ValueError("height map: no map area found — give its box")
    rgb_bar, hu_bar, z_bar = _bar_lut(img, cb, z_range_um)
    # the bar's hue must be monotonic (decreasing bottom → top) to invert it; keep the monotone envelope
    hmono = np.minimum.accumulate(hu_bar)
    keep = np.r_[True, np.diff(hmono) < -1e-3]
    hk, zk = hmono[keep][::-1], z_bar[keep][::-1]           # increasing hue for np.interp
    x0, y0, x1, y1 = [int(round(v)) for v in mb]
    sub = img.pixels[y0:y1 + 1, x0:x1 + 1].astype(np.float32)
    if smooth_px > 0:
        sub = np.stack([ndi.gaussian_filter(sub[..., i], smooth_px) for i in range(3)], axis=2)
    hue, sat, val = _hsv(np.clip(sub, 0, 255).astype(np.uint8))
    hue = np.where(hue > 300.0, hue - 360.0, hue)
    chroma = sat * val
    lo_h, hi_h = float(hk.min()), float(hk.max())
    tol = max_residual / 4.0
    outside = np.maximum(lo_h - hue, 0) + np.maximum(hue - hi_h, 0)
    valid = (chroma >= min_chroma) & (outside <= tol)
    z = np.interp(np.clip(hue, lo_h, hi_h), hk, zk).astype(np.float32)
    z[~valid] = np.nan
    below = int(((chroma >= min_chroma) & (hue > hi_h + tol)).sum())
    notes = [f"colour bar {cb} → {float(z_range_um[0]):g}–{float(z_range_um[1]):g} µm (typed by the user: no OCR); "
             f"map {mb}; hue lookup (the overlay is semi-transparent); {valid.mean() * 100:.0f} % of the map valid"]
    if below:
        notes.append(f"{below} px read BELOW the bar's range (violet) — invalid, not clipped")
    return HeightMap(z, valid, (float(x0), float(y0), float(x1), float(y1)), cb,
                     (float(z_range_um[0]), float(z_range_um[1])), rgb_bar, z_bar,
                     (np.minimum(outside, 110.0) * 4.0).astype(np.float32), notes, source="screenshot")


def level(hm: HeightMap, mask=None, *, order: int = 1, clip_sigma: float = 2.5) -> HeightMap:
    """Subtract a plane (order 1) fitted to the valid pixels in `mask` (default: all valid) — the substrate is often
    tilted in the screenshots (yellow at the top, blue at the bottom).  Two passes, residuals beyond clip_sigma × the
    robust sigma left out of the second."""
    m = hm.valid.copy() if mask is None else (np.asarray(mask, bool) & hm.valid)
    if m.sum() < 10:
        raise ValueError("level: fewer than 10 valid reference pixels")
    yy, xx = np.nonzero(m)
    zz = hm.z_um[yy, xx].astype(np.float64)
    A = np.column_stack([xx, yy, np.ones_like(xx)]).astype(np.float64) if order >= 1 else np.ones((len(xx), 1))
    sel = np.ones(len(zz), bool)
    for _ in range(2):
        coef, *_ = np.linalg.lstsq(A[sel], zz[sel], rcond=None)
        res = zz - A @ coef
        sig = 1.4826 * float(np.median(np.abs(res[sel] - np.median(res[sel])))) or 1e-6
        sel = np.abs(res) < clip_sigma * sig
    H, W = hm.z_um.shape
    Y, X = np.mgrid[0:H, 0:W]
    plane = (coef[0] * X + coef[1] * Y + coef[2]) if order >= 1 else np.full((H, W), coef[0])
    z = (hm.z_um - plane).astype(np.float32)
    out = HeightMap(z, hm.valid.copy(), hm.map_box_px, hm.colorbar_box_px, hm.z_range_um, hm.lut_rgb, hm.lut_z_um,
                    hm.residual, list(hm.notes) + [f"levelled: plane fit on {int(sel.sum())} reference px "
                                                    f"(robust σ {sig:.2f} µm)"], source=hm.source)
    return out
