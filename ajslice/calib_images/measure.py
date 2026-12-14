"""
ajslice.calib_images.measure — the automatic measures (each with a value, a confidence 0–1, an overlay and a one-line
method).  Optical images: features are DARK on a brighter substrate (NMC / LFP on steel); `dark=False` flips that.

Widths are reported two ways where it matters: "width" = half-depth (the level halfway between the substrate and the
trace's darkest core: includes the overspray halo on optical images — the 2026-10-28 review's "optical half-depth
incl. overspray"), "edge_width" = between the steepest edges.  A Keyence FWHM comes from a height map ("fwhm").

Confidence (ours, [ASSUMED] weights): contrast of the feature against the substrate, the spread of the per-profile
values (IQR / median), the share of profiles that gave a value, and the registration offset; < 0.5 → not
auto-accepted.  Every method line says what was done, so a reviewer can redo it by hand.
"""
from __future__ import annotations

import math
from typing import Optional, Union

import numpy as np

from ._img import clamp01, crossing, fit_circle, iqr, sample, smooth, strip_profiles
from .register import _locate, _smoothed, in_frame, path_centroid, visible
from .types import ACCEPT_CONFIDENCE, MEASURE_KINDS, DesignFeature, HeightMap, Image, Measurement, Overlay, Registration

#: cross-profile half lengths (µm) per group — wide enough for the overspray halo, short of the neighbours
#: (v0.5.2 coupon: lines 250 µm apart, walls 1 mm, comb lines ≥ 85 µm centre to centre within a pair) (ours)
PROFILE_UM = {"line": 105.0, "wall": 230.0, "mark": 105.0, "gap": 0.0, "joint": 105.0, "control": 105.0}
#: expected printed widths (µm) for the core search window (2026-10-28 review values; ×0.4–×2.5 tolerated) (ours)
EXPECT_W_UM = {"line": 56.0, "wall": 150.0, "mark": 60.0, "gap": 105.0, "joint": 60.0, "control": 60.0}

#: kinds a view supports per group (kinds_for)
_KINDS = {
    ("line", "top"): ["width", "edge_width", "length"],
    ("wall", "top"): ["width", "edge_width", "length"],
    ("gap", "top"): ["open", "opening", "width"],
    ("pillar", "top"): ["footprint"],
    ("pad", "top"): ["pad_diameter", "turn_gap"],
    ("pitch", "top"): ["pad_diameter", "turn_gap", "dense"],
    ("pillar", "side"): ["height", "diameter"],
    ("wall", "side"): ["height"],
    ("angle", "side"): ["lean", "stands", "height"],
    ("wall", "height_map"): ["height", "fwhm"],
    ("pillar", "height_map"): ["height"],
    ("angle", "height_map"): ["height"],
    ("pad", "height_map"): ["thickness"],
    ("pitch", "height_map"): ["thickness"],
    ("line", "height_map"): ["height"],
}



def kinds_for(feature: DesignFeature, view: str) -> list:
    """The measure kinds that make sense for a feature group on a view ("top", "side", "height_map")."""
    return list(_KINDS.get((feature.group, view), []))


def _none(f: DesignFeature, kind: str, img: Image, view: str, why: str, unit: str = "µm") -> Measurement:
    return Measurement(f.id, kind, None, unit, 0.0, why, img.name, img.sha256, view, notes=[why])


def _unit(kind: str) -> str:
    return {"lean": "°", "open": "yes/no", "stands": "yes/no", "dense": "yes/no"}.get(kind, "µm")


# --------------------------------------------------------------------------- #
# traces: width / edge width / length
# --------------------------------------------------------------------------- #
def _crossing_left(offs, p, level, start):
    """Walking LEFT from start: the first position where p rises through level (the left edge of a dark trace)."""
    i = start
    while i - 1 >= 0:
        a, b = p[i], p[i - 1]
        if a < level <= b:
            f = (level - a) / (b - a) if b != a else 0.0
            return float(offs[i] + f * (offs[i - 1] - offs[i]))
        i -= 1
    return None


def _trace_profile_stats(g, p0, p1, half_px, n, avg_px, w_lo_px, w_hi_px, frac=(0.12, 0.88)) -> tuple:
    from scipy import ndimage as ndi
    offs, profs, cents, u, v = strip_profiles(g, p0, p1, half_px, n, avg_px=avg_px, frac=frac)
    rows = []
    for k in range(len(profs)):
        prof = profs[k]
        if np.isfinite(prof).mean() < 0.9:
            rows.append(None)
            continue
        prof = np.where(np.isfinite(prof), prof, np.nanmedian(prof))
        p = ndi.gaussian_filter1d(prof, 1.5)
        m = len(p)
        c = m // 2
        win = max(2, int(round(0.6 * w_hi_px / (offs[1] - offs[0]))))
        lo, hi = max(1, c - win), min(m - 1, c + win)
        i0 = lo + int(np.argmin(p[lo:hi]))
        core = float(np.percentile(p[lo:hi], 10))
        q = max(3, m // 8)
        bl, br = float(np.median(p[:q])), float(np.median(p[-q:]))
        if min(bl, br) - core <= 0:
            rows.append(None)
            continue
        a = _crossing_left(offs, p, (core + bl) / 2.0, i0)
        b = crossing(offs, p, (core + br) / 2.0, i0, +1)
        if a is None or b is None:
            rows.append(None)
            continue
        # edges: the steepest descent / ascent within half a width of each half-depth crossing
        gr = np.gradient(ndi.gaussian_filter1d(prof, 1.5))
        hw = 0.5 * (b - a)
        ja = np.nonzero((offs >= a - hw) & (offs <= a + hw))[0]
        jb = np.nonzero((offs >= b - hw) & (offs <= b + hw))[0]
        ew = None
        if len(ja) > 2 and len(jb) > 2:
            il, ir = ja[int(np.argmin(gr[ja]))], jb[int(np.argmax(gr[jb]))]
            ew = float(offs[ir] - offs[il])
        rows.append({"width": b - a, "edge_width": ew, "left": a, "right": b, "centre": (a + b) / 2.0,
                     "contrast": float(min(bl - core, br - core) / max((bl + br) / 2.0, 1e-6)), "c": cents[k]})
    return rows, u, v, cents


def _refine_centreline(g, p0, p1, half_px, avg_px, w_lo_px, w_hi_px) -> tuple:
    """Re-centre a predicted trace: fit a line through the per-profile centres (2 passes)."""
    for _ in range(2):
        rows, u, v, cents = _trace_profile_stats(g, p0, p1, half_px, 15, avg_px, w_lo_px, w_hi_px, frac=(0.15, 0.85))
        pts = [r["c"] + v * r["centre"] for r in rows if r is not None]
        if len(pts) < 4:
            return p0, p1, False
        P = np.asarray(pts)
        t = (P - p0) @ u
        off = (P - p0) @ v
        med = np.median(off)
        keep = np.abs(off - med) < max(3.0, 3 * iqr(off) if np.isfinite(iqr(off)) else 3.0)
        A = np.vstack([t[keep], np.ones(keep.sum())]).T
        (k, b), *_ = np.linalg.lstsq(A, off[keep], rcond=None)
        L = float(np.linalg.norm(p1 - p0))
        p0 = p0 + v * b
        p1 = p0 + u * L + v * (k * L)
    return p0, p1, True


def _trace_ends(g, p0, p1, w_px, avg_px) -> Optional[tuple]:
    """Half-depth ends of a trace along its centreline (extended by 30 % each way): (t0, t1) px from p0."""
    from scipy import ndimage as ndi
    L = float(np.linalg.norm(p1 - p0))
    u = (p1 - p0) / max(L, 1e-9)
    v = np.array([-u[1], u[0]])
    ext = max(1.5 * w_px, 0.12 * L)                    # short of the next feature in the row (walls: 0.4 mm away)
    ts = np.arange(-ext, L + ext, 0.5)
    across = np.linspace(-0.25 * w_px, 0.25 * w_px, 5)
    X = p0[0] + u[0] * ts[:, None] + v[0] * across[None, :]
    Y = p0[1] + u[1] * ts[:, None] + v[1] * across[None, :]
    s = sample(g, X, Y)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            prof = np.nanmean(s, axis=1)
    ok = np.isfinite(prof)
    if ok.mean() < 0.6:
        return None
    ts, prof = ts[ok], prof[ok]                        # clipped at the frame
    if ts[0] > -0.4 * ext or ts[-1] < L + 0.4 * ext:   # not enough substrate beyond an end to see it
        return None
    prof = ndi.gaussian_filter1d(prof, 2.0)
    mid = (ts > 0.3 * L) & (ts < 0.7 * L)
    core = float(np.median(prof[mid]))
    q = max(4, int(0.05 * len(ts)))
    bl, br = float(np.median(prof[:q])), float(np.median(prof[-q:]))
    i0 = int(np.argmin(np.abs(ts - 0.5 * L)))
    a = _crossing_left(ts, prof, (core + bl) / 2.0, i0)
    b = crossing(ts, prof, (core + br) / 2.0, i0, +1)
    if a is None or b is None:
        return None
    return a, b


def _measure_trace(img, reg, f, kind, opts) -> Measurement:
    g = _smoothed(img, 0.0) if opts.get("raw") else img.gray()
    um = reg.um_per_px
    w_exp = EXPECT_W_UM.get(f.group, 60.0)
    half_um = float(opts.get("profile_um") or PROFILE_UM.get(f.group, 120.0))
    half_px = half_um / um
    avg_px = max(4.0, 8.0 / um)
    n = int(opts.get("n_profiles", 40))
    path = np.asarray(f.paths_mm[0], float)
    ends = reg.to_image(path[[0, -1]])
    p0, p1 = np.asarray(ends[0]), np.asarray(ends[1])
    p0, p1, ok = _refine_centreline(g, p0, p1, half_px, avg_px, 0.4 * w_exp / um, 2.5 * w_exp / um)
    ov = Overlay()
    if kind == "length":
        e = _trace_ends(g, p0, p1, w_exp / um, avg_px)
        if e is None:
            return _none(f, kind, img, reg.view, "trace end not found (runs out of the frame or into a neighbour)")
        L = float(np.linalg.norm(p1 - p0))
        u = (p1 - p0) / L
        a, b = p0 + u * e[0], p0 + u * e[1]
        val = (e[1] - e[0]) * um
        ov.lines.append((tuple(a), tuple(b), "#FDB515", f"{f.id} length {val:.0f} µm"))
        ov.points += [(tuple(a), "#FDB515", ""), (tuple(b), "#FDB515", "")]
        conf = 0.75 if ok else 0.5
        return Measurement(f.id, "length", round(val, 1), "µm", conf,
                           f"half-depth ends along the fitted centreline ({um:.3f} µm/px, {reg.scale.source if reg.scale else 'registration'} scale)",
                           img.name, img.sha256, reg.view, ov, {"design_um": round(float(np.linalg.norm(path[-1] - path[0])) * 1000, 1)})
    rows, u, v, cents = _trace_profile_stats(g, p0, p1, half_px, n, avg_px, 0.4 * w_exp / um, 2.5 * w_exp / um)
    good = [r for r in rows if r is not None and r["width"] * um > 0.25 * w_exp and r["width"] * um < 3.0 * w_exp]
    if len(good) < max(3, 0.2 * n):
        return _none(f, kind, img, reg.view, f"too few cross profiles gave a width ({len(good)} of {n})")
    ws = np.array([r["width"] for r in good]) * um
    ews = np.array([r["edge_width"] for r in good if r["edge_width"]]) * um
    con = float(np.median([r["contrast"] for r in good]))
    w, ew = float(np.median(ws)), float(np.median(ews)) if len(ews) else float("nan")
    spread = iqr(ws) / max(w, 1e-6)
    frac = len(good) / float(n)
    conf = clamp01(0.4 * clamp01(con / 0.45) + 0.35 * clamp01(1.0 - spread / 0.4) + 0.25 * frac)
    if not ok:
        conf *= 0.8
    # sampling: a trace only ~10 px wide is blur-dominated (the width reads high) — ≥ 26 px is full credit [ASSUMED]
    res = clamp01((w / um - 6.0) / 20.0)
    conf *= 0.5 + 0.5 * res
    for r in good[:: max(1, len(good) // 12)]:
        a, b = r["c"] + v * r["left"], r["c"] + v * r["right"]
        ov.lines.append((tuple(a), tuple(b), "#FDB515", ""))
    ov.lines.append((tuple(p0), tuple(p1), "#00A0FF", f"{f.id} centre line"))
    val = w if kind == "width" else ew
    ov.text.append((tuple(p1 + v * (half_px * 0.6)), f"{f.id} {kind} {val:.0f} µm", "#FDB515"))
    how = "half-depth" if kind == "width" else "max-gradient edges"
    return Measurement(f.id, kind, round(val, 1), "µm", round(conf, 2),
                       f"{how} width across {len(good)}/{n} profiles (each averaged over {avg_px * um:.0f} µm), median; "
                       f"{um:.3f} µm/px ({reg.scale.source if reg.scale else 'registration'})",
                       img.name, img.sha256, reg.view, ov,
                       {"half_depth_um": round(w, 1), "edge_width_um": round(ew, 1) if np.isfinite(ew) else None,
                        "iqr_um": round(iqr(ws), 1), "contrast": round(con, 3), "n_profiles": len(good),
                        "p10_um": round(float(np.percentile(ws, 10)), 1), "p90_um": round(float(np.percentile(ws, 90)), 1),
                        "width_px": round(w / um, 1)},
                       ["optical half-depth includes the overspray halo"] if f.group == "wall" and kind == "width" else [])


# --------------------------------------------------------------------------- #
# dispatcher
# --------------------------------------------------------------------------- #
def source_of(img: Image, reg: Registration, kind: str, height_map: Optional[HeightMap] = None,
              tilt_deg: Optional[float] = None) -> str:
    """What a measure reads from (the sheet's `source`, `types.SOURCES`): a height map's heights → its own source
    ("native" exported height data, or "screenshot"); a side view's heights, leans and stands → "tilt" when the
    camera's tilt is given, else "side"; anything else (widths, footprints, a side view's shaft diameter) → "sem" for
    an image with an SEM pixel size in its metadata, else "optical"."""
    if height_map is not None and kind in ("height", "thickness", "fwhm"):
        return getattr(height_map, "source", "") or "screenshot"
    if height_map is None and reg is not None and reg.view == "side" and kind != "diameter":
        tilt = reg.tilt_deg if tilt_deg is None else tilt_deg
        return "tilt" if tilt else "side"
    md = getattr(img, "metadata", None) or {}
    return "sem" if md.get("pixel_size_m") else "optical"


def measure(img: Image, reg: Registration, feature: Union[DesignFeature, str], kind: str, *,
            height_map: Optional[HeightMap] = None, dark: bool = True, **opts) -> Measurement:
    """Measure `kind` (a MEASURE_KINDS key) of one feature, located through `reg`.

    Options (keyword): `n_profiles` (profiles along a trace, 40), `profile_um` (half length of a cross profile),
    `tilt_deg` (side views: camera tilt from horizontal, heights ÷ cos; default 0 → the caveat note),
    `substrate_ring_um` (height maps: the reference ring outside a pad / pillar), `base_y_px` (side views: the
    substrate line if known).  A feature this image cannot show (wrong view, out of frame) returns value None,
    confidence 0 and a note saying why — never a guess.  The result's `source` says what it was read from
    (`source_of`)."""
    m = _measure(img, reg, feature, kind, height_map=height_map, dark=dark, **opts)
    if not m.source:
        m.source = source_of(img, reg, m.measure, height_map, opts.get("tilt_deg"))
    return m


def _measure(img: Image, reg: Registration, feature: Union[DesignFeature, str], kind: str, *,
             height_map: Optional[HeightMap] = None, dark: bool = True, **opts) -> Measurement:
    f = reg.feature_map.get(feature) if isinstance(feature, str) else feature
    if kind not in MEASURE_KINDS:
        raise ValueError(f"unknown measure {kind!r} (one of {', '.join(MEASURE_KINDS)})")
    view = reg.view if height_map is None else "height_map"
    if kind not in kinds_for(f, view) and not (kind == "diameter" and f.group == "pillar"):
        return _none(f, kind, img, view, f"{kind} of a {f.group} is not measured on a {view} view", _unit(kind))
    if not visible(img, reg, f):
        return _none(f, kind, img, view, "the feature is outside the frame", _unit(kind))
    if view == "top":
        if f.group in ("line", "wall", "mark", "joint") and kind in ("width", "edge_width", "length"):
            return _measure_trace(img, reg, f, kind, opts)
        if f.group in ("gap", "control"):
            from .measure_more import measure_pair
            return measure_pair(img, reg, f, kind, opts)
        if f.group == "pillar":
            from .measure_more import measure_disc
            m = measure_disc(img, reg, f, "footprint", opts)
            if kind == "diameter":
                m.measure = "diameter"
                m.confidence = min(m.confidence, 0.45)
                m.notes.append("a top view sees the base footprint (mound + overspray), not the shaft — the sheet's "
                               "diameter comes from a side view; not auto-accepted")
            return m
        if f.group in ("pad", "pitch"):
            from .measure_more import measure_pad
            return measure_pad(img, reg, f, kind, opts)
    if view == "side":
        from .measure_more import measure_side
        return measure_side(img, reg, f, kind, opts)
    if view == "height_map":
        from .measure_more import measure_height_map
        return measure_height_map(img, reg, f, kind, height_map, opts)
    return _none(f, kind, img, view, f"{kind} on a {view} view is not implemented", _unit(kind))


def measure_all(img: Image, reg: Registration, *, view: Optional[str] = None, height_map: Optional[HeightMap] = None,
                feature_ids=None, kinds=None) -> list:
    """Every (feature, kind) the view supports for the features in frame → [Measurement]."""
    v = view or ("height_map" if height_map is not None else reg.view)
    out = []
    for f in reg.feature_map.features:
        if feature_ids is not None and f.id not in feature_ids:
            continue
        if not visible(img, reg, f):
            continue
        for k in kinds_for(f, v):
            if kinds is not None and k not in kinds:
                continue
            out.append(measure(img, reg, f, k, height_map=height_map))
    return out


__all__ = ["ACCEPT_CONFIDENCE", "EXPECT_W_UM", "PROFILE_UM", "kinds_for", "measure", "measure_all", "source_of"]
