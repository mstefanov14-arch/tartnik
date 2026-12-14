"""
ajslice.calib_images.tilt_detect — bases and tips of columns found on a tilt view, once the design's grid is placed.

The grid is placed from at least three bases the user names (anchors, or picked bases): an affine grid fitted to them
(`tilt.solve_projection`) predicts every column's base.  Around each predicted base:

1. the column's direction: rays from the base, in the plane of the column's lean axis and the vertical (the image of
   (cos θ·u, sin θ) for θ over `TILT_FAN_DEG`), each followed while it stays brighter than half-way between the
   substrate (`TILT_SUBSTRATE_PCT`) and the deposit at the base (gaps of a few px allowed), up to
   `TILT_MAX_RISE_X` × the design height; the longest run wins;
2. the axis: cross-sections along that run (30–85 % of its length), each one's half-maximum centre, and a line
   through them (one pass of outlier rejection);
3. the tip: the last point up the axis brighter than half the shaft's median brightness (sub-pixel);
4. the base: the foot, where the column's half-width on the side away from its lean grows past `TILT_FOOT_WIDEN` ×
   the shaft's (the deposit around the base), the half-widths taken along the direction conjugate to the axis for a
   disc on the substrate; the base is the middle of that stretch along the axis.  No foot seen:
   the axis point nearest the predicted base, not auto-accepted.

Then the grid is fitted again to the bases that passed every check and the search repeated once.  A detected value
is shown for review, not auto-accepted (`TILT_DETECT_CONFIDENCE`).  Columns brighter
than the substrate are assumed (`bright=False` for dark columns on a bright substrate) [ASSUMED].  Every point says
how it was found; the thresholds are [ASSUMED] (ours).
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from .tilt import TiltPick, TiltProjection, lean_axis_of, solve_projection
from .types import FeatureMap, Image

#: the lean angles (° from the substrate) the direction search tries for every column, on its lean axis [ASSUMED]
TILT_FAN_DEG = (10.0, 125.0)
#: a column is followed up to this many times its design height (its layers × the file's layer height: an estimate
#: that a print can exceed by far) [ASSUMED]
TILT_MAX_RISE_X = 3.0
#: the substrate's level around a column: this percentile of the brightness along the search rays (the rays cross the
#: column, its foot and neighbours too, so their median can sit above the substrate) [ASSUMED]
TILT_SUBSTRATE_PCT = 20.0
#: the foot: the column's half-width on the side away from its lean exceeds this × the shaft's [ASSUMED]
TILT_FOOT_WIDEN = 1.6
#: a detected base farther than this many px (or 4 × the grid's rms, if larger) from the grid's prediction is shown,
#: not auto-accepted [ASSUMED]
TILT_BASE_TOL_PX = 8.0
#: a detection's confidence when every check passes / when one fails: both below `ACCEPT_CONFIDENCE`, so a value from
#: detected points is shown and enters the fit only once ticked in the review (checked against picked points on one
#: print's tilt views: bases and tips a median 1–2 px apart, but the most leaning columns read 1–2° steeper) [ASSUMED]
TILT_DETECT_CONFIDENCE = (0.45, 0.3)


def _sampler(g: np.ndarray):
    from scipy import ndimage as ndi

    def at(xs, ys):
        return ndi.map_coordinates(g, [np.asarray(ys, float).ravel(), np.asarray(xs, float).ravel()], order=1,
                                   mode="nearest").reshape(np.shape(xs))
    return at


def _run_length(q: np.ndarray, level: float, gap: int = 3) -> int:
    """Index of the last sample of the run from the start that stays ≥ level (gaps ≤ `gap` samples allowed)."""
    last, miss = -1, 0
    for i, v in enumerate(q):
        if v >= level:
            last, miss = i, 0
        else:
            miss += 1
            if miss > gap:
                break
    return last


def _half_max_centre(prof: np.ndarray, offs: np.ndarray, peak_window: float) -> Optional[tuple]:
    """(centre, width, peak) of the bright profile's half-maximum span around its peak within ±peak_window."""
    mid = np.abs(offs) <= peak_window
    if not mid.any():
        return None
    i0 = int(np.argmax(np.where(mid, prof, -np.inf)))
    pk = float(prof[i0])
    if pk <= 0:
        return None
    lvl = 0.5 * pk
    i = i0
    while i > 0 and prof[i - 1] >= lvl:
        i -= 1
    j = i0
    while j < len(prof) - 1 and prof[j + 1] >= lvl:
        j += 1
    if i == 0 or j == len(prof) - 1:
        return None

    def cross(a, b):
        va, vb = prof[a], prof[b]
        return offs[a] + (lvl - va) / (vb - va) * (offs[b] - offs[a]) if vb != va else offs[a]
    left, right = cross(i - 1, i), cross(j, j + 1)
    return (0.5 * (left + right), right - left, pk)


def _find_column(at, img_shape, proj: TiltProjection, f, fm: FeatureMap, lean_default, bright: bool,
                 tol_px: float) -> tuple:
    """(TiltPick or None, note) for one column."""
    Hh, Ww = img_shape
    pb = proj.to_image(f.xy_mm[0] * 1000.0, f.xy_mm[1] * 1000.0)
    if not (8 <= pb[0] < Ww - 8 and 8 <= pb[1] < Hh - 8):
        return None, f"{f.id}: predicted outside the image"
    u, _ = lean_axis_of(f, lean_default)
    au = proj.A @ np.asarray(u, float)
    c = proj.c
    cn = float(np.linalg.norm(c))
    if cn < 1e-9:
        return None, f"{f.id}: the view shows no height"
    lh = fm.layer_height_um
    hmax = TILT_MAX_RISE_X * f.n_layers * lh if (lh and f.n_layers) else None
    lmax = int(min(hmax * cn if hmax else 1e9, 0.45 * math.hypot(Hh, Ww)))
    lmax = max(lmax, 30)
    # local levels from the rays themselves (the fan above the base): the substrate (a low percentile of them) and
    # the deposit at the predicted base, so a bright edge or background elsewhere in the image does not set them
    sgn = 1.0 if bright else -1.0
    r = np.arange(0, lmax + 1, 1.0)
    rays = []
    for th in np.arange(TILT_FAN_DEG[0], TILT_FAN_DEG[1] + 1e-9, 1.0):
        v = au * math.cos(math.radians(th)) + c * math.sin(math.radians(th))
        v = v / (np.linalg.norm(v) or 1.0)
        nrm = np.array([-v[1], v[0]])
        raw = np.mean([sgn * at(pb[0] + r * v[0] + s * nrm[0], pb[1] + r * v[1] + s * nrm[1]) for s in (-2, 0, 2)],
                      axis=0)
        rays.append((th, v, raw))
    allv = np.concatenate([x[2] for x in rays])
    bg = float(np.percentile(allv, TILT_SUBSTRATE_PCT))
    pk = float(np.median([np.mean(x[2][:4]) for x in rays]))     # the deposit at the predicted base
    if pk - bg < 1e-3:
        return None, f"{f.id}: nothing brighter than the substrate at the predicted base"
    norm = lambda v: (sgn * v - bg) / (pk - bg)
    best = None
    for th, v, raw in rays:
        q = (raw - bg) / (pk - bg)
        L = _run_length(q, 0.5)
        score = (L, float(q[:L + 1].sum()) if L >= 0 else 0.0)
        if best is None or score > best[0]:
            best = (score, th, v)
    (L, _), th, v = best
    if L < 8:
        return None, f"{f.id}: no column found at its predicted base"
    # axis from the half-maximum centres of cross-sections along the run
    nrm = np.array([-v[1], v[0]])
    w = max(12.0, 0.3 * L)
    offs = np.arange(-w, w + 0.5, 0.5)
    pts = []
    for rr in np.arange(0.3 * L, 0.85 * L + 1e-9, 1.5):
        x0, y0 = pb + rr * v
        prof = norm(at(x0 + offs * nrm[0], y0 + offs * nrm[1]))
        hm = _half_max_centre(prof, offs, 0.5 * w)
        if hm is not None:
            pts.append((rr, hm[0], hm[1], hm[2]))
    if len(pts) < 4:
        return None, f"{f.id}: the column's sides could not be followed"
    P = np.array(pts)
    for _ in range(2):
        cf = np.polyfit(P[:, 0], P[:, 1], 1)
        res = P[:, 1] - np.polyval(cf, P[:, 0])
        mad = 1.4826 * float(np.median(np.abs(res - np.median(res)))) or 1e-6
        keep = np.abs(res) <= max(2.5 * mad, 0.75)
        if keep.sum() < 4 or keep.all():
            break
        P = P[keep]
    cf = np.polyfit(P[:, 0], P[:, 1], 1)
    axis_rms = float(np.sqrt(np.mean((P[:, 1] - np.polyval(cf, P[:, 0])) ** 2)))
    o = pb + cf[1] * nrm                                     # the axis through the offset at r = 0
    v2 = v + cf[0] * nrm
    v2 = v2 / np.linalg.norm(v2)
    n2 = np.array([-v2[1], v2[0]])
    width = float(np.median(P[:, 2]))
    q_shaft = float(np.median(P[:, 3]))
    # tip: the last point up the axis at half the shaft's brightness
    band = max(1.0, width / 4.0)
    rr = np.arange(0.5 * L, lmax + 1e-9, 0.5)
    qa = np.mean([norm(at(o[0] + rr * v2[0] + s * n2[0], o[1] + rr * v2[1] + s * n2[1]))
                  for s in (-band, 0.0, band)], axis=0)
    lvl = 0.5 * q_shaft
    k = _run_length(qa, lvl, gap=4)
    if k < 0:
        return None, f"{f.id}: no tip found"
    r_tip = rr[k]
    if k + 1 < len(qa) and qa[k] != qa[k + 1]:
        r_tip = rr[k] + (qa[k] - lvl) / (qa[k] - qa[k + 1]) * (rr[k + 1] - rr[k])
    tip = o + r_tip * v2
    # base: the foot, where the half-width on the side away from the lean widens (half-widths at half the deposit's
    # brightness at the predicted base); of several such stretches (a neighbour's foot behind), the one nearest the
    # grid's prediction.  The half-widths are taken along the image direction conjugate to the axis for a disc on the
    # substrate (A·w with w ⟂ A⁻¹·axis): along it a foot disc centred on the base is as wide above the base as below,
    # so one side (away from the lean, where a print's fan of deposit does not reach) gives the middle
    a_s = np.linalg.solve(proj.A, v2)
    nf = proj.A @ np.array([-a_s[1], a_s[0]])
    nf = nf / (np.linalg.norm(nf) or 1.0)
    if float(np.dot(nf, au)) > 0:
        nf = -nf                                            # points away from the lean
    hw_offs = np.arange(0.0, 3.0 * w + 0.5, 0.5)

    def half_width(r0):
        x0, y0 = o + r0 * v2
        prof = norm(at(x0 + hw_offs * nf[0], y0 + hw_offs * nf[1]))
        j = _run_length(prof, 0.5, gap=1)
        return hw_offs[j] if j >= 0 else 0.0
    # the shaft's own half-width: a low quartile over its length (a neighbour behind can widen some sections)
    shaft_hw = float(np.percentile([half_width(x) for x in np.arange(0.3 * L, 0.85 * L + 1e-9, 1.5)], 25))
    rs = np.arange(0.3 * L, -0.6 * L - 1e-9, -0.5)
    hws = np.array([half_width(x) for x in rs])
    wide = hws >= TILT_FOOT_WIDEN * max(shaft_hw, 1.0)
    t0 = float(np.dot(pb - o, v2))                         # the predicted base along the axis
    runs, i = [], 0
    while i < len(wide):
        if not wide[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(wide) and (wide[j + 1] or (j + 2 < len(wide) and wide[j + 2])):
            j += 1 if wide[j + 1] else 2
        runs.append((rs[i], rs[j]))
        i = j + 1
    notes = []
    conf_ok, conf_low = TILT_DETECT_CONFIDENCE
    conf = conf_ok
    base = None
    if runs:
        hi_r, lo_r = min(runs, key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - t0))
        base = o + 0.5 * (hi_r + lo_r) * v2
    if base is None:
        base = o + t0 * v2
        conf = conf_low
        notes.append("no foot seen: base = the axis point nearest the grid's prediction")
    off = float(np.linalg.norm(base - pb))
    if off > tol_px:
        conf = conf_low
        notes.append(f"base {off:.1f} px from the grid's prediction (more than {tol_px:.1f})")
    if axis_rms > max(1.5, 0.2 * width):
        conf = conf_low
        notes.append(f"axis residual {axis_rms:.1f} px")
    if r_tip < 2.0 * width:
        conf = conf_low
        notes.append("short: not clearly a column")
    notes.append(f"detected (axis through {len(P)} cross-sections, rms {axis_rms:.2f} px; shaft {width:.1f} px "
                 f"wide; base {off:.1f} px from the grid's prediction)")
    return TiltPick(f.id, (float(base[0]), float(base[1])), (float(tip[0]), float(tip[1])), "", "detected",
                    conf, notes, conf == conf_ok), ""


def detect_tilt_points(img: Image, feature_map: FeatureMap, seeds: Sequence[TiltPick] = (), *,
                       lean_axis: Sequence[float] = (1.0, 0.0), bright: bool = True, iterations: int = 2,
                       feature_ids: Optional[Sequence[str]] = None) -> tuple:
    """([TiltPick] found, [notes]) on one tilt view: the grid placed from the seeds' bases (≥ 3 named features: picked
    bases or anchors), then every column of the design in view searched (`feature_ids` to restrict).  Raises
    ValueError with fewer than three seed bases."""
    from ._img import smooth
    known = set(feature_map.ids())
    sb = [(p.feature_id, p.base_px) for p in seeds if p.feature_id in known and p.base_px is not None]
    seen, uniq = set(), []
    for fid, b in sb:
        if fid not in seen:
            seen.add(fid)
            uniq.append((fid, b))
    if len(uniq) < 3:
        raise ValueError("the detection needs the bases of three features to place the grid (anchors or picks); "
                         f"{len(uniq)} given")
    D = np.array([np.asarray(feature_map.get(fid).xy_mm[:2], float) * 1000.0 for fid, _ in uniq])
    P = np.array([b for _, b in uniq], float)
    proj = solve_projection(D, P, ids=[fid for fid, _ in uniq])
    g = smooth(img.gray(), 1.0)
    at = _sampler(g)
    notes = [f"grid placed from {len(uniq)} named bases (tilt {proj.beta_deg:.2f}°)"]
    feats = [f for f in feature_map.features if feature_ids is None or f.id in set(feature_ids)]
    found: list = []
    for it in range(max(1, iterations)):
        tol = max(TILT_BASE_TOL_PX, 4.0 * proj.rms_px)
        found, missed = [], []
        for f in feats:
            pk, why = _find_column(at, g.shape, proj, f, feature_map, lean_axis, bright, tol)
            if pk is not None:
                pk.image = img.name
                found.append(pk)
            elif why and "outside the image" not in why:
                missed.append(why)
        good = [p for p in found if p.grid_ok]
        if it + 1 < max(1, iterations) and len(good) >= 4:
            D2 = np.array([np.asarray(feature_map.get(p.feature_id).xy_mm[:2], float) * 1000.0 for p in good])
            try:
                proj = solve_projection(D2, np.array([p.base_px for p in good]), ids=[p.feature_id for p in good])
            except ValueError:
                break
    notes.append(f"detected {len(found)} column(s), {sum(1 for p in found if p.grid_ok)} with every "
                 f"check passed; grid refitted on them (tilt {proj.beta_deg:.2f}°, rms {proj.rms_px:.1f} px)")
    if missed:
        notes.append("not found: " + "; ".join(missed[:12]) + (" …" if len(missed) > 12 else ""))
    return found, notes


def compare_points(picks: Sequence[TiltPick], found: Sequence[TiltPick]) -> list:
    """Detected against picked points of the same features: [{feature_id, picked_base, detected_base,
    base_offset_px, picked_tip, detected_tip, tip_offset_px, detected_confidence}]."""
    by = {p.feature_id: p for p in found}
    out = []
    for p in picks:
        d = by.get(p.feature_id)
        if d is None:
            continue
        row = {"feature_id": p.feature_id, "picked_base": list(p.base_px), "detected_base": list(d.base_px),
               "base_offset_px": round(float(math.dist(p.base_px, d.base_px)), 2),
               "detected_confidence": d.confidence}
        if p.tip_px is not None and d.tip_px is not None:
            row.update(picked_tip=list(p.tip_px), detected_tip=list(d.tip_px),
                       tip_offset_px=round(float(math.dist(p.tip_px, d.tip_px)), 2))
        out.append(row)
    return out


__all__ = ["TILT_BASE_TOL_PX", "TILT_DETECT_CONFIDENCE", "TILT_FAN_DEG", "TILT_FOOT_WIDEN", "TILT_MAX_RISE_X",
           "TILT_SUBSTRATE_PCT", "compare_points", "detect_tilt_points"]
