"""Internal image helpers for ajslice.calib_images (not part of the frozen API)."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np


_SMOOTH_CACHE: dict = {}


def smooth(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing.  v1.2 (item 7): a LARGE READ-ONLY array (a whole-coupon image's cached grey layer) is
    smoothed once per sigma and kept (a few entries), because the measures ask for the same smoothing 100+ times;
    writable arrays are never cached (they may change)."""
    from scipy import ndimage as ndi
    if sigma <= 0:
        return a.astype(np.float32)
    big = a.size >= 1_000_000 and not a.flags.writeable
    if big:
        key = (a.__array_interface__["data"][0], a.shape, float(sigma))
        hit = _SMOOTH_CACHE.get(key)
        if hit is not None and hit[0] is a:
            return hit[1]
    out = ndi.gaussian_filter(a.astype(np.float32), sigma)
    if big:
        if len(_SMOOTH_CACHE) >= 6:
            _SMOOTH_CACHE.pop(next(iter(_SMOOTH_CACHE)))
        _SMOOTH_CACHE[key] = (a, out)
    return out


def roi(shape, x0, y0, x1, y1, pad: float = 0.0) -> tuple:
    """Integer (r0, r1, c0, c1) of a box clipped to the image."""
    H, W = shape[:2]
    c0, c1 = int(max(0, math.floor(min(x0, x1) - pad))), int(min(W, math.ceil(max(x0, x1) + pad)))
    r0, r1 = int(max(0, math.floor(min(y0, y1) - pad))), int(min(H, math.ceil(max(y0, y1) + pad)))
    return r0, r1, c0, c1


def sample(a: np.ndarray, xs: np.ndarray, ys: np.ndarray, order: int = 1) -> np.ndarray:
    """Bilinear samples of a 2-D array at (x, y) px (NaN outside)."""
    from scipy import ndimage as ndi
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    out = ndi.map_coordinates(a, [ys.ravel(), xs.ravel()], order=order, mode="constant", cval=np.nan)
    out = out.reshape(xs.shape)
    bad = (xs < 0) | (ys < 0) | (xs > a.shape[1] - 1) | (ys > a.shape[0] - 1)
    out[bad] = np.nan
    return out


def strip_profiles(a: np.ndarray, p0, p1, half_len_px: float, n_profiles: int, *, avg_px: float = 6.0,
                   step: float = 0.5, frac: tuple = (0.15, 0.85)) -> tuple:
    """Cross profiles of `a` along the segment p0 → p1: (offsets (M,), profiles (n, M), centres (n, 2), unit
    direction u, unit normal v).  Each profile averages `avg_px` along the segment (reduces texture noise)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    u = (p1 - p0) / max(L, 1e-9)
    v = np.array([-u[1], u[0]])
    ts = np.linspace(frac[0], frac[1], max(1, n_profiles)) * L
    offs = np.arange(-half_len_px, half_len_px + 1e-9, step)
    along = np.arange(-avg_px / 2.0, avg_px / 2.0 + 1e-9, 1.0) if avg_px > 1 else np.zeros(1)
    profs = np.empty((len(ts), len(offs)), np.float32)
    cents = np.empty((len(ts), 2))
    for i, t in enumerate(ts):
        c = p0 + u * t
        cents[i] = c
        X = c[0] + u[0] * along[:, None] + v[0] * offs[None, :]
        Y = c[1] + u[1] * along[:, None] + v[1] * offs[None, :]
        s = sample(a, X, Y)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                profs[i] = np.nanmean(s, axis=0)
    return offs, profs, cents, u, v


def crossing(offs: np.ndarray, prof: np.ndarray, level: float, start: int, step: int) -> Optional[float]:
    """First offset from index `start` walking by `step` where prof crosses UP through `level` (dark → bright),
    linearly interpolated; None if it never does."""
    i = start
    n = len(prof)
    while 0 <= i + step < n:
        a, b = prof[i], prof[i + step]
        if np.isfinite(a) and np.isfinite(b) and a < level <= b:
            f = (level - a) / (b - a) if b != a else 0.0
            return float(offs[i] + f * (offs[i + step] - offs[i]))
        i += step
    return None


def robust_bg(prof: np.ndarray, core_lo: int, core_hi: int, margin: int) -> Optional[float]:
    """Background level of a dark-trace profile: the median of the outer parts (beyond the core ± margin)."""
    outer = np.concatenate([prof[:max(0, core_lo - margin)], prof[min(len(prof), core_hi + margin):]])
    outer = outer[np.isfinite(outer)]
    return float(np.median(outer)) if len(outer) >= 4 else None


def fit_circle(xs: np.ndarray, ys: np.ndarray) -> tuple:
    """Algebraic (Kasa) circle fit → (cx, cy, r, rms)."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    A = np.column_stack([xs, ys, np.ones_like(xs)])
    b = xs ** 2 + ys ** 2
    (a0, a1, a2), *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = a0 / 2.0, a1 / 2.0
    r = math.sqrt(max(a2 + cx * cx + cy * cy, 0.0))
    rms = float(np.sqrt(np.mean((np.hypot(xs - cx, ys - cy) - r) ** 2))) if len(xs) else float("nan")
    return float(cx), float(cy), float(r), rms


def otsu(values: np.ndarray) -> float:
    v = values[np.isfinite(values)].astype(np.float64)
    if len(v) < 2:
        return float("nan")
    hist, edges = np.histogram(v, bins=128)
    centers = (edges[:-1] + edges[1:]) / 2.0
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    mt = (hist * centers).sum()
    m1 = (mt - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(centers[int(np.argmax(between))])


def iqr(a) -> float:
    a = np.asarray([x for x in a if x is not None and np.isfinite(x)], float)
    if len(a) < 2:
        return float("nan")
    q1, q3 = np.percentile(a, [25, 75])
    return float(q3 - q1)


def clamp01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))
