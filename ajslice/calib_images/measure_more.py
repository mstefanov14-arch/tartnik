"""
ajslice.calib_images.measure_more — the gap comb, discs (pillar footprints), pads, side views and height maps
(called by `measure.measure`; not imported directly by the GUI).  Rules and thresholds are (ours) and marked
[ASSUMED] where they are a choice, not a measurement.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ._img import clamp01, crossing, fit_circle, iqr, sample, smooth, strip_profiles
from .register import _locate, _smoothed
from .types import TIP_UNDER_READ, DesignFeature, HeightMap, Image, Measurement, Overlay, Registration

#: gap comb: a pair is "open" when at least this share of the cross profiles along it show a gap rising above the
#: half-depth level (the sheet: "a clear gap between the two lines along the whole length") [ASSUMED]
OPEN_FRACTION = 0.95
#: angle sweep: a column "stands" when its main strand reaches this share of the vertical reference's height and no
#: second strand is as tall as half of it [ASSUMED] (the 2026-10-28 review: A60 ~300 µm stood, A50 ~200 µm split)
STAND_HEIGHT_RATIO = 0.75
#: pads: an open band between turns must rise this share of (substrate − pad core) above the pad's dark level [ASSUMED]
TURN_PROMINENCE = 0.12
#: height maps: a feature's top is "pointed" when, on its own levelled height profile, the area at or above
#: POINTED_LEVELS[1] × its peak is less than POINTED_AREA_RATIO of the area at or above POINTED_LEVELS[0] × the peak.
#: The ratio depends on the shape only: exactly, a cone gives (0.25 / 0.75)² ≈ 0.11, a Gaussian peak 0.21, a
#: paraboloid 0.33, a hemispherical cap 0.47, a flat top close to 1.  Read back from a synthetic coupon screenshot
#: (ours, 5 and 3 µm/px, pillars of 180 µm): cone 0.210 / 0.170, Gaussian 0.220 / 0.210, paraboloid 0.354 / 0.327,
#: hemisphere 0.410 / 0.458, flat discs ≥ 0.72; the cone read 16 % / 10 % low and the Gaussian 7 % / 3 % low, the
#: others within 4 %.  The cut sits between the Gaussian and the paraboloid: a cone or a peak as narrow as a
#: Gaussian's is pointed [ASSUMED] [VERIFY on real height maps]
POINTED_LEVELS = (0.25, 0.75)
POINTED_AREA_RATIO = 0.27
#: fewer pixels than this at or above the lower level: too few to tell the top's shape (not called pointed) [ASSUMED]
POINTED_MIN_PX = 100


def pointed_top(z: np.ndarray) -> tuple:
    """The pointed test on a feature's levelled heights (1-D array of its footprint's pixels, µm): (pointed: bool or
    None when it cannot be told, the area ratio or None, peak µm or None).  `pointed` is None when the peak is not
    above the substrate or fewer than POINTED_MIN_PX pixels reach the lower level."""
    z = np.asarray(z, float)
    z = z[np.isfinite(z)]
    if z.size == 0:
        return None, None, None
    peak = float(z.max())
    if peak <= 0.0:
        return None, None, peak
    lo, hi = POINTED_LEVELS
    n_lo = int(np.count_nonzero(z >= lo * peak))
    if n_lo < POINTED_MIN_PX:
        return None, None, peak
    ratio = float(np.count_nonzero(z >= hi * peak)) / float(n_lo)
    return bool(ratio < POINTED_AREA_RATIO), ratio, peak


def _none(f, kind, img, view, why, unit="µm") -> Measurement:
    return Measurement(f.id, kind, None, unit, 0.0, why, img.name, img.sha256, view, notes=[why])


def _crossing_left(offs, p, level, start):
    i = start
    while i - 1 >= 0:
        a, b = p[i], p[i - 1]
        if a < level <= b:
            f = (level - a) / (b - a) if b != a else 0.0
            return float(offs[i] + f * (offs[i - 1] - offs[i]))
        i -= 1
    return None


# --------------------------------------------------------------------------- #
# gap comb (top view)
# --------------------------------------------------------------------------- #
def measure_pair(img: Image, reg: Registration, f: DesignFeature, kind: str, opts: dict) -> Measurement:
    """open / opening / width of a gap-comb pair: cross profiles over both lines along the pair's middle line."""
    from scipy import ndimage as ndi
    if len(f.paths_mm) < 2:
        return _none(f, kind, img, reg.view, "the pair's two lines are not on the feature map", "µm")
    um = reg.um_per_px
    g = img.gray()
    a0, a1 = np.asarray(f.paths_mm[0], float)[[0, -1]]
    b0, b1 = np.asarray(f.paths_mm[1], float)[[0, -1]]
    m0, m1 = reg.to_image((a0 + b0) / 2.0), reg.to_image((a1 + b1) / 2.0)
    spacing_um = float(np.linalg.norm(b0 - a0)) * 1000.0           # design centre spacing
    w_exp = float(opts.get("line_um", 105.0))                       # printed line width expected (10 layers, NMC)
    half_px = (spacing_um / 2.0 + 1.6 * w_exp + 30.0) / um
    # keep the cross profiles inside the frame (a high-magnification view may be narrower than the profile)
    mid = 0.5 * (np.asarray(m0, float) + np.asarray(m1, float))
    u0 = (np.asarray(m1, float) - np.asarray(m0, float))
    u0 = u0 / max(float(np.linalg.norm(u0)), 1e-9)
    v0 = np.array([-u0[1], u0[0]])
    room = []
    for sgn in (-1.0, 1.0):
        for k, lim in ((0, img.width - 1.0), (1, img.height - 1.0)):
            d = sgn * v0[k]
            if abs(d) > 1e-6:
                room.append(((lim if d > 0 else 0.0) - mid[k]) / d)
    room = [r for r in room if r > 0]
    if room:
        half_px = min(half_px, 0.97 * min(room))
    if half_px * um < spacing_um / 2.0 + w_exp:
        return _none(f, kind, img, reg.view, "the pair does not fit across the frame", "yes/no" if kind == "open" else "µm")
    avg_px = max(4.0, 10.0 / um)
    n = int(opts.get("n_profiles", 60))
    # clip the pair to the frame: profiles outside it come back NaN and are skipped
    for _ in range(2):                                              # re-centre on the darkness centroid
        offs, profs, cents, u, v = strip_profiles(g, m0, m1, half_px, 15, avg_px=avg_px, frac=(0.1, 0.9))
        cs, ts = [], []
        for k, pr in enumerate(profs):
            if np.isfinite(pr).mean() < 0.95:
                continue
            pr = np.where(np.isfinite(pr), pr, np.nanmedian(pr))
            q = max(3, len(pr) // 10)
            bg = 0.5 * (np.median(pr[:q]) + np.median(pr[-q:]))
            wgt = np.clip(bg - pr, 0, None) ** 2
            if wgt.sum() <= 0:
                continue
            cs.append(float((wgt * offs).sum() / wgt.sum()))
            ts.append(float((cents[k] - m0) @ u))
        if len(cs) < 4:
            break
        kk, bb = np.polyfit(ts, cs, 1)
        L = float(np.linalg.norm(m1 - m0))
        m0, m1 = m0 + v * bb, m0 + u * L + v * (bb + kk * L)
    offs, profs, cents, u, v = strip_profiles(g, m0, m1, half_px, n, avg_px=avg_px, frac=(0.1, 0.9))
    sp_px = spacing_um / um
    rows = []
    for k, pr in enumerate(profs):
        if np.isfinite(pr).mean() < 0.95:
            continue
        pr = np.where(np.isfinite(pr), pr, np.nanmedian(pr))
        p = ndi.gaussian_filter1d(pr, 1.5)
        q = max(3, len(p) // 10)
        bl, br = float(np.median(p[:q])), float(np.median(p[-q:]))
        c = len(p) // 2
        d = int(round(0.5 * sp_px / (offs[1] - offs[0])))
        wl = int(round(0.9 * w_exp / um / (offs[1] - offs[0])))
        il = max(1, c - d - wl) + int(np.argmin(p[max(1, c - d - wl):c + 1]))
        ir = c + int(np.argmin(p[c:min(len(p) - 1, c + d + wl)]))
        core = float(min(p[il], p[ir]))
        core_l, core_r = float(np.percentile(p[max(0, il - 3):il + 4], 20)), float(np.percentile(p[max(0, ir - 3):ir + 4], 20))
        bg = 0.5 * (bl + br)
        half = 0.5 * (core + bg)
        mid = p[il:ir + 1] if ir > il else p[il:il + 1]
        gmax = float(mid.max())
        is_open = ir - il > 2 and gmax > half
        outer_l = _crossing_left(offs, p, 0.5 * (core_l + bl), il)
        outer_r = crossing(offs, p, 0.5 * (core_r + br), ir, +1)
        row = {"open": is_open, "gmax": gmax, "half": half, "contrast": (bg - core) / max(bg, 1e-6), "c": cents[k],
               "outer_l": outer_l, "outer_r": outer_r, "il": float(offs[il]), "ir": float(offs[ir])}
        if is_open:
            jm = il + int(np.argmax(mid))
            x1 = crossing(offs, p, half, il, +1)
            x2 = _crossing_left(offs, p, half, ir)
            if x1 is not None and x2 is not None and x2 > x1:
                row["opening"] = (x2 - x1)
                if outer_l is not None:
                    row["w_l"] = x1 - outer_l
                if outer_r is not None:
                    row["w_r"] = outer_r - x2
            del jm
        if outer_l is not None and outer_r is not None:
            row["total"] = outer_r - outer_l
        rows.append(row)
    if len(rows) < max(5, 0.2 * n):
        return _none(f, kind, img, reg.view, f"too few cross profiles inside the frame ({len(rows)} of {n})",
                     "yes/no" if kind == "open" else "µm")
    frac_open = float(np.mean([r["open"] for r in rows]))
    con = float(np.median([r["contrast"] for r in rows]))
    ops = np.array([r["opening"] for r in rows if "opening" in r]) * um
    wls = np.array([r[k] for r in rows for k in ("w_l", "w_r") if k in r]) * um
    tot = np.array([r["total"] for r in rows if "total" in r]) * um
    ov = Overlay()
    for r in rows[:: max(1, len(rows) // 14)]:
        if r["outer_l"] is not None and r["outer_r"] is not None:
            ov.lines.append((tuple(r["c"] + v * r["outer_l"]), tuple(r["c"] + v * r["outer_r"]),
                             "#00C853" if r["open"] else "#FF3D00", ""))
    ov.lines.append((tuple(m0), tuple(m1), "#00A0FF", f"{f.id} pair middle"))
    # resolution: an opening of ~10 µm must span a few px to be seen at all; at coarse sampling a "closed" or "open"
    # call is uncertain (full credit at ≥ 6 px per 10 µm, none at ≤ 2) [ASSUMED]
    res = clamp01((10.0 / um - 2.0) / 4.0)
    alt = {"open_fraction": round(frac_open, 3), "n_profiles": len(rows), "contrast": round(con, 3),
           "px_per_10um": round(10.0 / um, 2),
           "opening_median_um": round(float(np.median(ops)), 1) if len(ops) else None,
           "opening_p10_p90_um": [round(float(x), 1) for x in np.percentile(ops, [10, 90])] if len(ops) else None,
           "line_width_um": round(float(np.median(wls)), 1) if len(wls) else None,
           "total_width_um": round(float(np.median(tot)), 1) if len(tot) else None,
           "design_gap_um": f.value, "design_centre_um": round(spacing_um, 1)}
    how = (f"{len(rows)} cross profiles over the pair (each {avg_px * um:.0f} µm along it), half-depth level between "
           f"the substrate and the darker core; {um:.3f} µm/px ({reg.scale.source if reg.scale else 'registration'})")
    if kind == "open":
        is_open = frac_open >= OPEN_FRACTION
        clear = abs(frac_open - 0.5) * 2.0
        conf = clamp01(0.55 * clear + 0.45 * clamp01(con / 0.4)) * (0.4 + 0.6 * res)
        note = [] if is_open or frac_open == 0 else [f"open on {frac_open:.0%} of the length (bridged elsewhere)"]
        if res < 1.0:
            note.append(f"coarse sampling ({um:.2f} µm/px): openings below ~{4 * um:.0f} µm may not show")
        if not is_open and frac_open < 0.05 and alt["total_width_um"]:
            note.append(f"merged: one bar of ~{alt['total_width_um']:.0f} µm")
        ov.text.append((tuple(m1 + v * half_px * 0.5), f"{f.id} {'open' if is_open else 'closed'} "
                                                       f"({frac_open:.0%} of the length)", "#FDB515"))
        return Measurement(f.id, "open", bool(is_open), "yes/no", round(conf, 2),
                           f"open where the gap rises above the half-depth level; open = ≥ {OPEN_FRACTION:.0%} of the "
                           f"length [ASSUMED]; " + how, img.name, img.sha256, reg.view, ov, alt, note)
    if kind == "opening":
        if not len(ops):
            # "no opening" is only as good as the sampling: at coarse µm/px a narrow opening cannot show [ASSUMED]
            return Measurement(f.id, "opening", 0.0 if frac_open == 0 else None, "µm",
                               round(0.6 * (0.4 + 0.6 * res), 2) if frac_open == 0 else 0.2,
                               "no open profile: opening 0 (merged)" if frac_open == 0 else "too few open profiles",
                               img.name, img.sha256, reg.view, ov, alt)
        val = float(np.median(ops))
        spread = iqr(ops) / max(val, 1.0)
        conf = clamp01(0.4 * clamp01(con / 0.4) + 0.3 * clamp01(1.0 - spread / 0.6) + 0.3 * frac_open)
        conf *= 0.4 + 0.6 * clamp01((val / um - 2.0) / 8.0)       # the opening itself in px [ASSUMED]
        ov.text.append((tuple(m1 + v * half_px * 0.5), f"{f.id} opening {val:.0f} µm", "#FDB515"))
        return Measurement(f.id, "opening", round(val, 1), "µm", round(conf, 2),
                           f"opening between the inner half-depth crossings, median over the {len(ops)} open profiles; "
                           + how, img.name, img.sha256, reg.view, ov, alt,
                           [] if frac_open >= OPEN_FRACTION else [f"open on {frac_open:.0%} of the length only"])
    # width: ONE line of the pair (the sheet's gap / width row)
    if len(wls) < 6:
        return Measurement(f.id, "width", None, "µm", 0.0, "the two lines are merged: no single-line width",
                           img.name, img.sha256, reg.view, ov, alt,
                           [f"merged bar ~{alt['total_width_um']:.0f} µm"] if alt["total_width_um"] else [])
    val = float(np.median(wls))
    conf = clamp01(0.45 * clamp01(con / 0.4) + 0.35 * clamp01(1.0 - iqr(wls) / max(val, 1) / 0.4)
                   + 0.2 * frac_open) * (0.5 + 0.5 * clamp01((val / um - 6.0) / 20.0))
    return Measurement(f.id, "width", round(val, 1), "µm", round(conf, 2),
                       "one line of the pair: outer to inner half-depth crossing, median over both lines where open; "
                       + how, img.name, img.sha256, reg.view, ov, alt)


# --------------------------------------------------------------------------- #
# discs: pillar footprints, pads (top view)
# --------------------------------------------------------------------------- #
def _radial(g: np.ndarray, c, r_max_px: float, n_rays: int = 72, step: float = 0.5, avg_deg: float = 3.0):
    rs = np.arange(0.0, r_max_px, step)
    angs = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
    out = np.empty((n_rays, len(rs)), np.float32)
    for i, a in enumerate(angs):
        da = np.radians(np.linspace(-avg_deg / 2, avg_deg / 2, 3))
        X = c[0] + np.cos(a + da)[:, None] * rs[None, :]
        Y = c[1] + np.sin(a + da)[:, None] * rs[None, :]
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[i] = np.nanmean(sample(g, X, Y), axis=0)
    return rs, angs, out


def _disc_edge(img: Image, reg: Registration, f: DesignFeature, r_max_um: float, core_um: float, opts: dict):
    """Centre (refined), half-depth edge points, circle fit, contrast of a dark disc."""
    from scipy import ndimage as ndi
    um = reg.um_per_px
    loc = _locate(img, reg, f, float(opts.get("search_um", 150.0)))
    c = np.asarray(loc["centre"] if loc else reg.to_image(np.asarray(f.xy_mm, float)), float)
    g = smooth(img.gray(), max(1.0, 1.5 / max(um, 0.3)))
    res = None
    for _ in range(2):
        rs, angs, R = _radial(g, c, r_max_um / um)
        pts, cons = [], []
        for i in range(len(angs)):
            p = R[i]
            if np.isfinite(p).mean() < 0.9:
                continue
            p = np.where(np.isfinite(p), p, np.nanmedian(p))
            p = ndi.gaussian_filter1d(p, 1.0)
            core = float(np.percentile(p[rs * um <= core_um], 30)) if (rs * um <= core_um).any() else float(p[0])
            bg = float(np.median(p[int(0.85 * len(p)):]))
            if bg - core <= 0:
                continue
            # the deposit's outer edge: walking INWARD from the substrate, the first place the profile stays below
            # the half-depth level for ≥ 6 µm (substrate specks are shorter; light bands inside a pad are skipped)
            lev = 0.5 * (core + bg)
            run_px = max(3, int(round(6.0 / um / (rs[1] - rs[0]))))
            dark = p < lev
            j = None
            k = len(p) - 1
            while k - run_px >= 0:
                if dark[k - run_px + 1:k + 1].all():
                    j = k
                    break
                k -= 1
            if j is None or j >= len(p) - 2:
                continue
            while j + 1 < len(p) and p[j + 1] < lev:
                j += 1
            if j >= len(p) - 2:
                continue
            fr = (lev - p[j]) / (p[j + 1] - p[j]) if p[j + 1] != p[j] else 0.0
            r = rs[j] + fr * (rs[1] - rs[0])
            pts.append((c[0] + r * math.cos(angs[i]), c[1] + r * math.sin(angs[i])))
            cons.append((bg - core) / max(bg, 1e-6))
        if len(pts) < 12:
            return None
        P = np.asarray(pts)
        cx, cy, rr, rms = fit_circle(P[:, 0], P[:, 1])
        d = np.hypot(P[:, 0] - cx, P[:, 1] - cy)
        keep = np.abs(d - np.median(d)) < max(3.0, 3.0 * iqr(d))
        cx, cy, rr, rms = fit_circle(P[keep, 0], P[keep, 1])
        res = {"c": (cx, cy), "r_px": rr, "rms_px": rms, "pts": P[keep], "n": int(keep.sum()), "n_rays": len(angs),
               "contrast": float(np.median(cons)), "loc": loc}
        if math.dist(c, (cx, cy)) < 0.5:
            break
        c = np.array([cx, cy])
    return res


def measure_disc(img: Image, reg: Registration, f: DesignFeature, kind: str, opts: dict) -> Measurement:
    """Pillar footprint on a top view: circle fit to the dark disc's half-depth edge (72 rays)."""
    um = reg.um_per_px
    e = _disc_edge(img, reg, f, float(opts.get("r_max_um", 200.0)), 25.0, opts)
    if e is None:
        return _none(f, kind, img, reg.view, "no dark disc edge found")
    d = 2.0 * e["r_px"] * um
    conf = clamp01(0.4 * clamp01(e["contrast"] / 0.4) + 0.35 * clamp01(1.0 - e["rms_px"] / max(e["r_px"], 1) / 0.12)
                   + 0.25 * e["n"] / e["n_rays"])
    ov = Overlay(circles=[(e["c"], e["r_px"], "#FDB515", f"{f.id} Ø{d:.0f} µm")],
                 points=[((float(x), float(y)), "#00A0FF", "") for x, y in e["pts"][::6]])
    return Measurement(f.id, kind, round(d, 1), "µm", round(conf, 2),
                       f"circle fit to the half-depth edge on {e['n']}/{e['n_rays']} rays (rms {e['rms_px'] * um:.1f} "
                       f"µm); {um:.3f} µm/px ({reg.scale.source if reg.scale else 'registration'})",
                       img.name, img.sha256, reg.view, ov, {"rms_um": round(e["rms_px"] * um, 2),
                                                            "contrast": round(e["contrast"], 3)},
                       ["top view: the base footprint (mound + overspray), not the shaft"])


def measure_pad(img: Image, reg: Registration, f: DesignFeature, kind: str, opts: dict) -> Measurement:
    """pad_diameter (circle fit), turn_gap (open bands between spiral turns on radial profiles), dense (yes/no)."""
    from scipy import ndimage as ndi
    from scipy.signal import find_peaks, peak_widths
    um = reg.um_per_px
    R_design_um = (f.radius_mm or 0.2) * 1000.0
    e = _disc_edge(img, reg, f, float(opts.get("r_max_um", 1.9 * R_design_um)), 0.5 * R_design_um, opts)
    if e is None:
        return _none(f, kind, img, reg.view, "no pad edge found", "yes/no" if kind == "dense" else "µm")
    D = 2.0 * e["r_px"] * um
    ov = Overlay(circles=[(e["c"], e["r_px"], "#FDB515", f"{f.id} Ø{D:.0f} µm")])
    q_fit = clamp01(1.0 - e["rms_px"] / e["r_px"] / 0.08)
    base_conf = clamp01(0.4 * clamp01(e["contrast"] / 0.4) + 0.35 * q_fit + 0.25 * e["n"] / e["n_rays"])
    # v1.2: a ragged edge (rms > 8 % of the radius) is not a circle — the fit quality scales the whole
    # confidence, so a contrasty but non-circular blob is listed for a zoom instead of being accepted
    base_conf *= 0.4 + 0.6 * q_fit
    if kind == "pad_diameter":
        return Measurement(f.id, kind, round(D, 1), "µm", round(base_conf, 2),
                           f"circle fit to the outer half-depth edge on {e['n']}/{e['n_rays']} rays (rms "
                           f"{e['rms_px'] * um:.1f} µm), incl. overspray; {um:.3f} µm/px "
                           f"({reg.scale.source if reg.scale else 'registration'})", img.name, img.sha256, reg.view,
                           ov, {"rms_um": round(e["rms_px"] * um, 2), "design_um": round(2 * R_design_um, 1)})
    # turn gaps: light bands inside the pad between 0.15 R and 0.85 R on 72 rays
    # smoothing on a PHYSICAL scale (≈ 2.5 µm), so a speckled band is one band at any magnification (ours)
    g = smooth(img.gray(), max(0.8, 2.5 / max(um, 0.1)))
    rs, angs, Rp = _radial(g, e["c"], 1.25 * e["r_px"], n_rays=72, avg_deg=2.0)
    bg = float(np.nanmedian(Rp[:, rs >= 1.15 * e["r_px"]]))
    inside = (rs >= 0.15 * e["r_px"]) & (rs <= 0.85 * e["r_px"])
    core = float(np.nanpercentile(Rp[:, inside], 10))
    prom = TURN_PROMINENCE * max(bg - core, 1e-6)
    widths, rays_with = [], 0
    for i in range(len(angs)):
        p = Rp[i][inside]
        if np.isfinite(p).mean() < 0.9:
            continue
        p = ndi.gaussian_filter1d(np.where(np.isfinite(p), p, np.nanmedian(p)), max(0.8, 1.5 / um / (rs[1] - rs[0])))
        pk, props = find_peaks(p, prominence=prom, width=max(2.0, 4.0 / um / (rs[1] - rs[0])))
        if len(pk):
            rays_with += 1
            w = peak_widths(p, pk, rel_height=0.5)[0] * (rs[1] - rs[0]) * um
            widths.extend(float(x) for x in w)
            for j, ww in zip(pk, w):
                r = rs[inside][j]
                ov.points.append(((e["c"][0] + r * math.cos(angs[i]), e["c"][1] + r * math.sin(angs[i])),
                                  "#00C853", ""))
    frac = rays_with / float(len(angs))
    gap = float(np.median(widths)) if widths else 0.0
    alt = {"rays_with_open_band": round(frac, 3), "n_bands": len(widths), "prominence_rule": TURN_PROMINENCE,
           "gap_iqr_um": round(iqr(widths), 1) if widths else None, "pad_diameter_um": round(D, 1)}
    how = (f"radial profiles (72 rays, 0.15–0.85 R): light bands between the dark turns with a prominence ≥ "
           f"{TURN_PROMINENCE:.0%} of (substrate − pad core) [ASSUMED], width at half prominence, median; "
           f"{um:.3f} µm/px")
    if kind == "dense":
        dense = frac < 0.2
        conf = clamp01(0.5 * abs(frac - 0.2) / 0.2 + 0.5 * clamp01(e["contrast"] / 0.4)) if frac < 0.4 else \
            clamp01(0.5 + 0.5 * clamp01(e["contrast"] / 0.4))
        return Measurement(f.id, "dense", bool(dense), "yes/no", round(min(conf, 0.9), 2),
                           f"dense = open bands on < 20 % of the rays [ASSUMED]; " + how, img.name, img.sha256,
                           reg.view, ov, alt)
    if not widths or frac < 0.2:
        return Measurement(f.id, "turn_gap", 0.0, "µm", round(0.5 * base_conf, 2),
                           "no open band between turns on most rays (dense or not resolved); " + how, img.name,
                           img.sha256, reg.view, ov, alt, ["0 = dense OR below the optical resolution here"])
    conf = clamp01(0.35 * clamp01(frac / 0.6) + 0.35 * clamp01(1.0 - iqr(widths) / max(gap, 1.0) / 0.8)
                   + 0.3 * clamp01(e["contrast"] / 0.4))
    return Measurement(f.id, "turn_gap", round(gap, 1), "µm", round(conf, 2), how, img.name, img.sha256, reg.view,
                       ov, alt)


# --------------------------------------------------------------------------- #
# side views: heights, shaft diameter, lean, stands
# --------------------------------------------------------------------------- #
def _ridge_map(g: np.ndarray, sigma_bg: float) -> np.ndarray:
    return g - smooth(g, sigma_bg)


def _column_axis_profile(img, reg, f, up_um: float, down_um: float, half_w_um: float):
    """Brightness of the column's ridge along image-vertical through its base: (ys px, ridge signal, x per y)."""
    um = reg.um_per_px
    g = smooth(img.gray(), 1.5)
    base = reg.to_image(np.array([f.xy_mm[0], 0.0]))
    xs = np.arange(-half_w_um / um, half_w_um / um + 1e-9, 1.0)
    ys = np.arange(base[1] - up_um / um, base[1] + down_um / um, 1.0)
    out, xc = [], []
    for y in ys:
        row = sample(g, base[0] + xs, np.full_like(xs, y))
        if not np.isfinite(row).all():
            out.append(np.nan)
            xc.append(np.nan)
            continue
        side = np.r_[row[:6], row[-6:]]
        j = int(np.argmax(row[6:-6])) + 6
        out.append(float(row[max(0, j - 3):j + 4].mean() - np.median(side)))
        xc.append(float(base[0] + xs[j]))
    return ys, np.asarray(out), np.asarray(xc), base


def _mirror_base(ys, r, base_y, search_px, max_d):
    """The substrate line as the mirror axis between the column and its reflection: the y maximising the
    correlation of the ridge profile above with the one below (flipped)."""
    best = (None, -2.0)
    for yb in np.arange(base_y - search_px, base_y + search_px + 1e-9, 1.0):
        i = int(round(yb - ys[0]))
        d = min(int(max_d), i, len(r) - 1 - i)
        if d < 10:
            continue
        up = r[i - d:i][::-1]
        dn = r[i + 1:i + 1 + d]
        ok = np.isfinite(up) & np.isfinite(dn)
        if ok.sum() < 10 or np.std(up[ok]) < 1e-6 or np.std(dn[ok]) < 1e-6:
            continue
        cc = float(np.corrcoef(up[ok], dn[ok])[0, 1])
        if cc > best[1]:
            best = (float(yb), cc)
    return best


def measure_side(img: Image, reg: Registration, f: DesignFeature, kind: str, opts: dict) -> Measurement:
    """Side views (the camera looks along the coupon's y; "up" = image up).  height: from the substrate line (the
    mirror axis between the column and its reflection, searched ± 60 µm around the anchored base) to the top of the
    ridge; diameter: the shaft's half-maximum width at mid-height; lean / stands: centre-line fit of the main strand."""
    from scipy import ndimage as ndi
    um = reg.um_per_px
    tilt = opts.get("tilt_deg", reg.tilt_deg)
    caveat = ("viewing-angle caveat: heights are image heights × the x scale; the camera's tilt and the row's yaw "
              "are not known (+3–20 % possible, the 2026-10-28 review)") if not tilt else \
        f"heights ÷ cos({float(tilt):g}°) for the given camera tilt [VERIFY]"
    cos_t = math.cos(math.radians(float(tilt))) if tilt else 1.0
    lh = (reg.feature_map.layer_height_um if reg.feature_map else None) or 2.0
    h_guess = min(max(f.n_layers * 4.5, 120.0), 900.0)              # ≤ 4.5 µm per layer [ASSUMED] search height
    if f.group == "angle":
        return _measure_lean(img, reg, f, kind, opts, h_guess, caveat, cos_t)
    if f.group == "wall":
        return _measure_wall_side(img, reg, f, kind, opts, caveat, cos_t)
    ys, r, xc, base = _column_axis_profile(img, reg, f, h_guess + 80.0, h_guess + 80.0, 60.0)
    ok = np.isfinite(r)
    if ok.mean() < 0.7:
        return _none(f, kind, img, "side", "the column runs out of the frame")
    rr = ndi.gaussian_filter1d(np.where(ok, r, 0.0), 2.0)
    # the noise floor: the profile in the top 15 % of the window (above any coupon column of this height) [ASSUMED]
    top_part = rr[: max(10, int(0.15 * len(rr)))]
    noise = max(1.4826 * float(np.median(np.abs(top_part - np.median(top_part)))), 1e-3)
    floor = float(np.median(top_part))
    yb, cc = _mirror_base(ys, rr, base[1], 60.0 / um, (h_guess + 40.0) / um)
    if yb is None:
        yb, cc = float(base[1]), 0.0
    ib = int(round(yb - ys[0]))
    shaft = rr[max(0, ib - int(h_guess / um)):ib]
    sig = float(np.percentile(shaft, 75)) - floor if len(shaft) else 0.0
    if sig <= 4.0 * noise or sig <= 0.02:
        return _none(f, kind, img, "side", "no bright column above the base")
    th = floor + 0.5 * sig
    # walk up from the base: the top is where the ridge falls below half its signal for good (≥ 12 px)
    above = rr[:ib][::-1]
    top_i = None
    run = 0
    # skip the dark contact zone / base mound just above the substrate line (≤ max(40 µm, 30 % of the search
    # height)) to the first bright shaft row; the mound still counts in the height
    skip_um = max(40.0, 0.3 * h_guess)
    j0 = next((j for j, val in enumerate(above[: int(skip_um / um) + 1]) if val >= th), None)
    if j0 is None:
        return _none(f, kind, img, "side", f"no bright shaft within {skip_um:.0f} µm above the substrate line")
    for j, val in enumerate(above):
        if j < j0:
            continue
        if val < th:
            run += 1
            if run >= 12:
                top_i = j - run + 1
                break
        else:
            run = 0
    if top_i is None or top_i < 3:
        return _none(f, kind, img, "side", "the column's top was not found (runs out of the frame?)")
    y_top = yb - top_i
    h_px = yb - y_top
    ov = Overlay()
    if kind == "height":
        h = h_px * um / cos_t
        conf = clamp01(0.45 * clamp01(cc / 0.8) + 0.35 * clamp01((sig / max(noise, 1e-6)) / 12.0) + 0.2)
        ov.lines.append(((float(base[0]) - 40, yb), (float(base[0]) + 40, yb), "#00A0FF", "substrate (mirror axis)"))
        ov.lines.append(((float(base[0]), yb), (float(base[0]), y_top), "#FDB515", f"{f.id} {h:.0f} µm"))
        return Measurement(f.id, "height", round(h, 1), "µm", round(conf, 2),
                           f"side view: substrate = mirror axis between the column and its reflection (correlation "
                           f"{cc:.2f}), top = ridge below half its signal for ≥ 12 px; {um:.3f} µm/px (x scale)",
                           img.name, img.sha256, "side", ov,
                           {"base_y_px": round(yb, 1), "top_y_px": round(y_top, 1), "mirror_corr": round(cc, 3),
                            "anchor_base_y_px": round(float(base[1]), 1),
                            "height_from_anchor_um": round((float(base[1]) - y_top) * um / cos_t, 1),
                            "per_layer_um": round(h_px * um / cos_t / f.n_layers, 3)}, [caveat])
    if kind == "diameter":
        g = smooth(img.gray(), 1.0)
        ws = []
        for y in np.linspace(yb - 0.35 * h_px, yb - 0.65 * h_px, 9):
            x0 = float(np.interp(y, ys[np.isfinite(xc)], xc[np.isfinite(xc)]))
            xs = np.arange(-60.0 / um, 60.0 / um, 0.5)
            XX = np.broadcast_to(x0 + xs[None, :], (5, len(xs)))
            YY = np.broadcast_to(y + np.arange(-2, 3, dtype=float)[:, None], (5, len(xs)))
            row = np.nanmean(sample(g, XX, YY), axis=0)
            if not np.isfinite(row).all():
                continue
            row = ndi.gaussian_filter1d(row, 1.0)
            q = max(4, len(row) // 8)
            bgv = 0.5 * (np.median(row[:q]) + np.median(row[-q:]))
            j = int(np.argmax(row[q:-q])) + q
            pk = float(row[max(0, j - 2):j + 3].mean())
            lev = 0.5 * (pk + bgv)
            if pk - bgv <= 2 * noise:
                continue
            a = j
            while a > 0 and row[a] > lev:
                a -= 1
            b = j
            while b < len(row) - 1 and row[b] > lev:
                b += 1
            if a == 0 or b == len(row) - 1:
                continue
            fa = (lev - row[a]) / (row[a + 1] - row[a]) if row[a + 1] != row[a] else 0
            fb = (row[b - 1] - lev) / (row[b - 1] - row[b]) if row[b - 1] != row[b] else 0
            w = (b - 1 + fb) - (a + fa)
            ws.append(w * 0.5 * um)
            ov.lines.append(((x0 + xs[0] + (a + fa) * 0.5, y), (x0 + xs[0] + (b - 1 + fb) * 0.5, y), "#FDB515", ""))
        if len(ws) < 3:
            return _none(f, kind, img, "side", "the shaft's width was not found at mid-height")
        d = float(np.median(ws))
        conf = clamp01(0.4 * clamp01((sig / max(noise, 1e-6)) / 12.0) + 0.3 * clamp01(1 - iqr(ws) / max(d, 1) / 0.5)
                       + 0.1 * len(ws) / 9.0)
        return Measurement(f.id, "diameter", round(d, 1), "µm", round(conf, 2),
                           f"side view: shaft width at half maximum (bright shaft − background), 9 rows at 35–65 % of "
                           f"the height, median; {um:.3f} µm/px (x scale)", img.name, img.sha256, "side", ov,
                           {"iqr_um": round(iqr(ws), 1), "n_rows": len(ws)},
                           ["the shaft is blurred in the side views (the review: 27–60 µm)"])
    return _none(f, kind, img, "side", f"{kind} of a {f.group} is not measured on a side view")


def _measure_wall_side(img, reg, f, kind, opts, caveat, cos_t) -> Measurement:
    """Wall height on a side view: the top edge of the bright slab above the anchored base, median over its middle."""
    return _none(f, kind, img, "side", "wall heights on side views are not automated: the slabs are seen from an "
                                       "oblique angle and the top edge cannot be told from the far face [VERIFY by "
                                       "hand]")


def _measure_lean(img, reg, f, kind, opts, h_guess, caveat, cos_t) -> Measurement:
    """Lean / stands / height of an angle column on a side view: the bright strands above the base; the main strand's
    centre line by PCA of its ridge pixels (the bottom 15 % and the foot mound left out)."""
    from scipy import ndimage as ndi
    um = reg.um_per_px
    base = reg.to_image(np.array([f.xy_mm[0], 0.0]))
    lean_px = abs(f.lean_dx_mm) * f.n_layers * 1000.0 / um
    x0, x1 = base[0] - 90.0 / um, base[0] + lean_px + 260.0 / um
    y0, y1 = base[1] - (h_guess + 80.0) / um, base[1] + 25.0 / um
    H, W = img.height, img.width
    c0, c1, r0, r1 = int(max(0, x0)), int(min(W, x1)), int(max(0, y0)), int(min(H, y1))
    if c1 - c0 < 20 or r1 - r0 < 20:
        return _none(f, kind, img, "side", "the column is outside the frame", "°" if kind == "lean" else "µm")
    g = smooth(img.gray(), 1.5)
    ridge = _ridge_map(g, max(14.0, 70.0 / um))[r0:r1, c0:c1]
    noise = 1.4826 * float(np.median(np.abs(ridge - np.median(ridge))))
    m = ridge > max(3.0 * noise, 0.015)
    m = ndi.binary_opening(m, iterations=1)
    m = ndi.binary_closing(m, iterations=2)
    lab, n = ndi.label(m)
    if n == 0:
        return _none(f, kind, img, "side", "no bright strand above the base", "°" if kind == "lean" else "µm")
    bx, by = base[0] - c0, base[1] - r0
    comps = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        ys, xs = np.nonzero(lab[sl] == i)
        ys, xs = ys + sl[0].start, xs + sl[1].start
        if len(ys) < 30:
            continue
        foot = np.min(np.hypot(xs - bx, ys - by))
        if foot > 70.0 / um:                         # a strand must start near this column's base
            continue
        height = (by - ys.min()) * um
        comps.append((height, len(ys), xs, ys, foot))
    if not comps:
        return _none(f, kind, img, "side", "no strand starts at this column's base", "°" if kind == "lean" else "µm")
    comps.sort(key=lambda t: -t[0])
    h, npx, xs, ys, foot = comps[0]
    hh = (by - ys) * um
    sel = (hh > 0.15 * h) & (hh < 0.95 * h)
    if sel.sum() < 15:
        sel = np.ones(len(xs), bool)
    X = np.column_stack([xs[sel], ys[sel]]).astype(float)
    mu = X.mean(axis=0)
    _, s, vt = np.linalg.svd(X - mu, full_matrices=False)
    d = vt[0]
    if d[1] > 0:
        d = -d                                         # point up the image
    # lean from the substrate in the image plane: "up" is image up (camera roll = the registration's rotation, 0
    # [ASSUMED]), so the substrate direction is the image horizontal — NOT the receding line through the bases
    roll = math.radians(reg.rotation_deg)
    sub = np.array([math.cos(roll), math.sin(roll)])
    ang = math.degrees(math.acos(min(1.0, abs(float(d @ sub)) / max(float(np.linalg.norm(d)), 1e-9))))
    lean = ang if float(d @ sub) >= 0 else 180.0 - ang       # > 90°: leaning to −x
    second = comps[1][0] if len(comps) > 1 else 0.0
    # split: ridges crossing horizontal cuts at 30 / 45 / 60 % of the main strand's height, in the column's window
    from scipy.signal import find_peaks
    cuts_multi = 0
    for fr in (0.30, 0.45, 0.60):
        yy = int(round(by - fr * h / um))
        if not 0 <= yy < ridge.shape[0]:
            continue
        # where the main strand crosses this row, and a window of ± 110 µm around it [ASSUMED]
        if abs(d[1]) < 1e-6:
            continue
        xm = mu[0] + d[0] * (yy - mu[1]) / d[1]
        a_, b_ = int(max(0, xm - 110.0 / um)), int(min(ridge.shape[1], xm + 110.0 / um))
        if b_ - a_ < 10:
            continue
        rowp = ndi.gaussian_filter1d(ridge[max(0, yy - 3):yy + 4, a_:b_].mean(axis=0), 2.0)
        pk, pr = find_peaks(rowp, prominence=max(3.0 * noise, 0.4 * float(rowp.max())),
                            distance=max(3, int(25.0 / um)))
        if len(pk) >= 2:
            cuts_multi += 1
    split_cuts = cuts_multi >= 2
    ov = Overlay()
    top = mu + d * (np.max((X - mu) @ d))
    bot = mu + d * (np.min((X - mu) @ d))
    ov.lines.append(((float(bot[0] + c0), float(bot[1] + r0)), (float(top[0] + c0), float(top[1] + r0)), "#FDB515",
                     f"{f.id} {lean:.1f}°"))
    ov.boxes.append(((float(xs.min() + c0), float(ys.min() + r0), float(xs.max() + c0), float(ys.max() + r0)),
                     "#00A0FF", f"{f.id} strand {h / cos_t:.0f} µm"))
    elong = float(s[0] / max(s[1], 1e-6))
    alt = {"strand_height_um": round(h / cos_t, 1), "n_strands": len(comps), "split_cuts": int(cuts_multi),
           "second_strand_height_um": round(second / cos_t, 1), "elongation": round(elong, 2),
           "base_px": [round(float(base[0]), 1), round(float(base[1]), 1)]}
    if kind == "lean":
        # a low fan / mound (elongation < ~2.5) has no centre line: its "lean" stays below 0.5 (not auto-accepted)
        conf = clamp01(0.6 * clamp01((elong - 2.5) / 4.0) + 0.2 * clamp01(sel.sum() / 300.0) +
                       0.2 * (1.0 if len(comps) == 1 else 0.5))
        return Measurement(f.id, "lean", round(lean, 1), "°", round(conf, 2),
                           "side view: main strand = the tallest bright component starting at the base (background-"
                           "subtracted, > 4 σ); centre line by PCA of its pixels at 15–95 % of its height; angle from "
                           "the substrate line (projection)", img.name, img.sha256, "side", ov, alt, [caveat])
    if kind == "height":
        return Measurement(f.id, "height", round(h / cos_t, 1), "µm", 0.45,
                           "side view: top of the main strand above the anchored base (no mirror refinement on leaning "
                           "columns)", img.name, img.sha256, "side", ov, alt, [caveat])
    # stands: the main strand reaches STAND_HEIGHT_RATIO × the reference height and no second strand is half as tall
    ref = opts.get("reference_height_um")
    if ref is None:
        return Measurement(f.id, "stands", None, "yes/no", 0.0, "needs the vertical reference column's height "
                           "(reference_height_um) — measured on the same image", img.name, img.sha256, "side", ov, alt)
    ratio = (h / cos_t) / float(ref)
    split = second >= 0.5 * h or split_cuts
    stands = ratio >= STAND_HEIGHT_RATIO and not split and elong >= 3.0
    margin = abs(ratio - STAND_HEIGHT_RATIO)
    conf = clamp01(0.4 + 0.6 * clamp01(margin / 0.2)) if not split else 0.7
    alt.update(height_ratio=round(ratio, 3), reference_height_um=round(float(ref), 1), split=bool(split))
    return Measurement(f.id, "stands", bool(stands), "yes/no", round(conf, 2),
                       f"stands = main strand ≥ {STAND_HEIGHT_RATIO:.0%} of the vertical reference's height, one "
                       f"dominant strand (no second ≥ 50 %), elongated [ASSUMED]; ratio {ratio:.2f}", img.name,
                       img.sha256, "side", ov, alt, [caveat])


# --------------------------------------------------------------------------- #
# height maps (Keyence screenshots)
# --------------------------------------------------------------------------- #
def _top_shape(f: DesignFeature, val: float, zin: np.ndarray, floor_um: float, hm: HeightMap, alt: dict,
               notes: list) -> list:
    """Every height read on a height map: its feature's maximum and 99th percentile (levelled, after the 3 × 3 median)
    go into `alt` beside the value as read, with the pointed test (`pointed_top`).  A pointed top read on a screenshot
    is flagged TIP_UNDER_READ (returned) with a note giving the three values: it is reported, not auto-accepted, and
    stays out of the fit.  A pointed top in exported height data is only noted.  A flat or rounded top: nothing but
    the two numbers in `alt` (its value, confidence and notes are as before)."""
    zf = np.asarray(zin, float)
    zf = zf[np.isfinite(zf)]
    if zf.size == 0:
        return []
    mx, p99 = float(zf.max()), float(np.percentile(zf, 99))
    alt.update(height_max_um=round(mx, 1), height_p99_um=round(p99, 1))
    if val < floor_um:                                  # the top was not captured: no shape to judge
        return []
    pointed, ratio, _peak = pointed_top(zf)
    alt.update(pointed=pointed, pointed_area_ratio=None if ratio is None else round(ratio, 3))
    if not pointed:
        return []
    lo, hi = POINTED_LEVELS
    shape = (f"its area at ≥ {hi:.0%} of the peak is {ratio:.0%} of its area at ≥ {lo:.0%} (pointed below "
             f"{POINTED_AREA_RATIO:.0%})")
    if hm.source == "native":
        notes.append(f"pointed top ({shape}): read from exported height data, used — {val:.1f} µm as read, "
                     f"p99 {p99:.1f} µm, max {mx:.1f} µm")
        return []
    notes.append(f"{TIP_UNDER_READ}: {f.id} has a pointed top ({shape}) and a colour-map screenshot reads a narrow "
                 f"tip low — {val:.1f} µm as read, p99 {p99:.1f} µm, max {mx:.1f} µm; left out of the fit (a tilt view "
                 "or exported height data measures it)")
    return [TIP_UNDER_READ]


def measure_height_map(img: Image, reg: Registration, f: DesignFeature, kind: str, hm: HeightMap,
                       opts: dict) -> Measurement:
    """Heights from a height map: the feature's footprint = the dark deposit found at the registered position (the
    screenshot shows the optical image under the colours); the substrate = a ring outside it, levelled by a plane;
    wall: the plateau (median of the levelled z above half the feature's 98th percentile); pillar: the peak (98th
    percentile of the footprint core); pad: mean inside 0.8 R; fwhm: wall width at half the plateau."""
    from scipy import ndimage as ndi
    from .heightmap import level
    if hm is None:
        return _none(f, kind, img, "height_map", "no height map read for this image")
    loc = _locate(img, reg, f, float(opts.get("search_um", 120.0)), local_norm=True)
    if loc is None:
        return _none(f, kind, img, "height_map", "the feature's dark footprint was not found where registered")
    x0, y0, x1, y1 = [int(v) for v in hm.map_box_px]
    # the footprint: the dark component found by _locate, as a mask in map coordinates
    g = _smoothed(img)
    bx0, by0, bx1, by1 = [int(round(v)) for v in loc["bbox"]]
    pad = int(max(10, 0.6 * max(bx1 - bx0, by1 - by0)))
    r0, r1, c0, c1 = max(y0, by0 - pad), min(y1 + 1, by1 + pad + 1), max(x0, bx0 - pad), min(x1 + 1, bx1 + pad + 1)
    from ._img import otsu
    from .register import _local_norm
    sub = _local_norm(g[r0:r1, c0:c1])
    th = otsu(sub)
    fp = sub < th
    lab, n = ndi.label(fp)
    cyx = (int(round(loc["centre"][1])) - r0, int(round(loc["centre"][0])) - c0)
    if not (0 <= cyx[0] < fp.shape[0] and 0 <= cyx[1] < fp.shape[1]) or lab[cyx] == 0:
        ids = np.bincount(lab.ravel())
        ids[0] = 0
        k = int(np.argmax(ids))
    else:
        k = int(lab[cyx])
    fp = ndi.binary_fill_holes(lab == k)
    if fp.sum() < 20:
        return _none(f, kind, img, "height_map", "footprint too small")
    eq = math.sqrt(fp.sum() / math.pi)                              # equivalent radius px
    ring = ndi.binary_dilation(fp, iterations=int(max(6, 0.6 * eq))) & ~ndi.binary_dilation(fp, iterations=int(max(3, 0.25 * eq)))
    zsub = hm.z_um[r0 - y0:r1 - y0, c0 - x0:c1 - x0]
    vsub = hm.valid[r0 - y0:r1 - y0, c0 - x0:c1 - x0]
    from .types import HeightMap as HM
    local = HM(zsub.copy(), vsub.copy(), (float(c0), float(r0), float(c1 - 1), float(r1 - 1)), hm.colorbar_box_px,
               hm.z_range_um, hm.lut_rgb, hm.lut_z_um, hm.residual[r0 - y0:r1 - y0, c0 - x0:c1 - x0], [],
               source=hm.source)
    if (ring & vsub).sum() < 30:
        return _none(f, kind, img, "height_map", "too few valid substrate pixels around the feature")
    lv = level(local, ring)
    z = ndi.median_filter(np.nan_to_num(lv.z_um, nan=np.nan), size=3)
    zin = z[fp & vsub]
    zin = zin[np.isfinite(zin)]
    if len(zin) < 10:
        return _none(f, kind, img, "height_map", "the height map has no valid pixels on the feature (Keyence lost the "
                                                 "dark deposit)")
    valid_frac = float(len(zin)) / float(fp.sum())
    ring_sd = float(np.nanstd(lv.z_um[ring & vsub]))
    ov = Overlay()
    ys, xs = np.nonzero(fp)
    ov.boxes.append(((float(xs.min() + c0), float(ys.min() + r0), float(xs.max() + c0), float(ys.max() + r0)),
                     "#00A0FF", f"{f.id} footprint"))
    rng = hm.z_range_um[1] - hm.z_range_um[0]
    base_conf = clamp01(0.5 * clamp01(valid_frac / 0.6) + 0.5 * clamp01(1.0 - ring_sd / max(0.08 * rng, 1e-6)))
    alt = {"valid_fraction": round(valid_frac, 3), "substrate_sd_um": round(ring_sd, 2),
           "z_range_um": list(hm.z_range_um)}
    how = (f"height map (colour → z via the bar, {hm.z_range_um[0]:g}–{hm.z_range_um[1]:g} µm typed), levelled by a "
           f"plane on a substrate ring around the dark footprint")
    # a top the height map did not capture reads like the substrate: below max(6 σ of the substrate ring,
    # 1 µm per layer — walls / pillars on the coupon grew 1.7–3.6 µm per layer in NMC and LFP) it is shown but never
    # auto-accepted [ASSUMED]
    floor_um = max(6.0 * ring_sd, 1.0 * float(f.n_layers))
    lost_note = (f"the height map did not capture this feature's top (reads ≤ {floor_um:.0f} µm, like the "
                 "substrate) — Keyence loses thin / dark NMC features")
    if kind == "height" and f.group in ("pillar", "angle"):
        core = ndi.binary_erosion(fp, iterations=int(max(1, 0.3 * eq)))
        zc = z[core & vsub]
        zc = zc[np.isfinite(zc)]
        if len(zc) < 3:
            zc = zin
        top9 = np.sort(zc)[-9:]
        val = float(np.mean(top9))                      # the tip: the 9 highest px after a 3 × 3 median [ASSUMED]
        alt.update(n_core_px=int(len(zc)), p98_um=round(float(np.percentile(zc, 98)), 1),
                   max_um=round(float(zc.max()), 1))
        conf = clamp01(base_conf * (0.6 + 0.4 * clamp01(len(zc) / 30.0)))
        notes = ["Keyence reads little on dark NMC: the tip is a few pixels"]
        if val < floor_um:
            conf, notes = min(conf, 0.2), [lost_note]
        flags = _top_shape(f, val, zin, floor_um, hm, alt, notes)
        return Measurement(f.id, "height", round(val, 1), "µm", round(conf, 2),
                           how + "; pillar: the tip = mean of the 9 highest levelled px in the footprint core",
                           img.name, img.sha256, "height_map", ov, alt, notes, flags=flags)
    if kind in ("height", "fwhm"):                      # walls, lines: a ridge along the footprint's own axis
        ys_, xs_ = np.nonzero(fp)
        P = np.column_stack([xs_, ys_]).astype(float)
        mu = P.mean(axis=0)
        _, _, vt = np.linalg.svd(P - mu, full_matrices=False)
        ax, nx = vt[0], vt[1]
        t = (P - mu) @ ax
        w_half = float(np.percentile(np.abs((P - mu) @ nx), 98)) * 1.6 + 4.0
        ridges, widths = [], []
        zf = np.where(np.isfinite(z), z, np.nan)
        for tt in np.linspace(np.percentile(t, 10), np.percentile(t, 90), 40):
            c = mu + ax * tt
            offs = np.arange(-w_half, w_half + 1e-9, 0.5)
            prof = sample(zf, c[0] + nx[0] * offs, c[1] + nx[1] * offs)
            if np.isfinite(prof).mean() < 0.7:
                continue
            rtop = float(np.nanpercentile(prof, 95))
            ridges.append(rtop)
            above = np.nonzero(np.nan_to_num(prof, nan=-1e9) >= 0.5 * rtop)[0]
            if len(above) >= 2:
                widths.append(float(offs[above.max()] - offs[above.min()]))
        if len(ridges) < 8:
            return _none(f, kind, img, "height_map", "too few cross sections of the wall in the height map")
        ridges = np.asarray(ridges)
        val = float(np.median(ridges))
        alt.update(ridge_p10_um=round(float(np.percentile(ridges, 10)), 1),
                   ridge_p90_um=round(float(np.percentile(ridges, 90)), 1), neck_um=round(float(ridges.min()), 1),
                   n_sections=int(len(ridges)))
        c0_, c1_ = mu - ax * np.percentile(-t, 90), mu + ax * np.percentile(t, 90)
        ov.lines.append(((float(c0_[0] + c0), float(c0_[1] + r0)), (float(c1_[0] + c0), float(c1_[1] + r0)),
                         "#FDB515", f"{f.id} ridge {val:.0f} µm"))
        if kind == "height":
            conf = base_conf
            notes = []
            if val < floor_um:
                conf, notes = min(conf, 0.2), [lost_note]
            flags = _top_shape(f, val, zin, floor_um, hm, alt, notes)
            return Measurement(f.id, "height", round(val, 1), "µm", round(conf, 2),
                               how + "; wall: the ridge (95th percentile of each of 40 cross sections along the "
                               "footprint's axis), median along the wall", img.name, img.sha256, "height_map", ov,
                               alt, notes, flags=flags)
        if not reg.scale or reg.scale.source == "feature size":
            return _none(f, kind, img, "height_map", "no real scale for this screenshot (2 anchors needed)")
        if len(widths) < 8 or val < floor_um:
            return _none(f, kind, img, "height_map", "too few cross sections above half height")
        wv = float(np.median(widths)) * reg.um_per_px
        return Measurement(f.id, "fwhm", round(wv, 1), "µm", round(base_conf * 0.8, 2),
                           how + f"; width at half the ridge per cross section, median; {reg.um_per_px:.3f} µm/px "
                           f"({reg.scale.source})", img.name, img.sha256, "height_map", ov, alt)
    if kind == "thickness":
        inner = ndi.binary_erosion(fp, iterations=int(max(1, 0.2 * eq)))
        centre = ndi.binary_erosion(fp, iterations=int(max(1, 0.5 * eq)))
        zi = z[inner & vsub]
        zi = zi[np.isfinite(zi)]
        if len(zi) < 10:
            return _none(f, kind, img, "height_map", "too few valid pixels inside the pad")
        zc_ = z[centre & vsub]
        zc_ = zc_[np.isfinite(zc_)]
        zall = z[fp & vsub]
        zall = zall[np.isfinite(zall)]
        # the value: the mean over the pad's whole dark footprint vs the substrate ring — the method the 2026-10-28
        # review documents ("Keyence mean inside the pad vs a substrate ring"); the interior (0.8 R) and centre
        # (0.5 R) means are kept as alternates (the dense interior reads higher than the sloping rim)
        val = float(np.mean(zall))
        alt.update(interior_0p8R_um=round(float(np.mean(zi)), 2), median_um=round(float(np.median(zall)), 2),
                   centre_0p5R_um=round(float(np.mean(zc_)), 2) if len(zc_) else None, n_px=int(len(zall)))
        return Measurement(f.id, "thickness", round(val, 2), "µm", round(base_conf, 2),
                           how + "; pad: mean of the levelled z over the dark footprint (the substrate ring = 0)",
                           img.name, img.sha256, "height_map", ov, alt,
                           [f"interior (0.8 R) mean {np.mean(zi):.1f} µm, centre (0.5 R) mean "
                            f"{(np.mean(zc_) if len(zc_) else float('nan')):.1f} µm"])
    return _none(f, kind, img, "height_map", f"{kind} of a {f.group} is not measured on a height map")
