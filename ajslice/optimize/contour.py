"""
ajslice.optimize.contour — F1 `contour_harmonics`: fewer, larger scallops / lobes on a contour so they stay visible
(the trashbin's scalloped rim; design specification). module.

process rule: "Removing details should NOT be done, it should instead be redesigned to maintain the general
appearance." A scalloped rim whose scallops are narrower than the ink can print merges into a smooth wall — the
operator rebuilds it with FEWER, LARGER scallops of the same shape, never a smooth circle.

Method (ours; fix rounds 1–2 with the parent 2026-10-31):
1. the operator works once per run of identical layers (stack.layer_runs) and writes the same section back to every
   layer of the run, so the output keeps the input's runs (the plan merges them);
2. every closed contour (outer boundaries and holes) is resampled by ARC LENGTH as z(s) = x + iy; its base outline is
   the low-pass of z (harmonics below half the ripple order) and d(s) = the offset from the base along its outward
   normal — so a scalloped square, hexagon or rounded rectangle counts as well as a scalloped circle (fix round 2);
3. a scallop family needs a real periodic ripple, gated on the ORIGINAL geometry relative to its own size (never on
   the bead): N ≥ 6 periods, ≥ DOMINANCE × every other harmonic from N/2 to 2N (a regular period), ≥ PEAK_SNR × the
   median, peak-to-valley ≥ DEPTH_FRAC of the base's equivalent radius (perimeter / 2π), on a curved outline (a
   polygon / star simplifies to its corners: not scallops), on ≥ 25 % of its contour family's layers; anything else is
   left as it is (the very same stack comes back);
4. the printable period p_min = 2 × L + clearance_at(n) (L = the 1-layer line width, the design width; the preset's
   clearance_at(n) carries the bead growth, n = the family's layer count). A family whose period (base perimeter / N)
   is below p_min gets N′ = the largest count that prints, a multiple of the base's rotational symmetry (a square 4, a
   hexagon 6), ≥ 2 per side and ≥ 6 in all, preferably a divisor of N (24 → 12 / 8 / 6);
5. when even that minimum does not print the operator changes nothing and says so in plain words, with the part
   heights at which the minimum and all N scallops would print; `detail_reasons` gives the same sentence to the
   diagnosis as a "DETAIL" warning.  v1.1 A6 (maintainer note 6: "the trash bin (500 micron tall, and 640) both resulted
   in no redesign"): ONE function, `printable_scallops`, decides the count in F1, in `detail_reasons` and in the
   heights it suggests (`suggested_height_mm`: the exact threshold + RESLICE_MARGIN, rounded UP to 2 significant
   digits — the "≈ 0.64 mm" maintainer typed was a 640.4 µm threshold on 300-LFP); the heights are in
   `Reason.detail["suggested_heights_um"]` / `["suggestions"]` and `height_for_min_mm` (the "Try N µm tall"
   button);
6. every new lobe is the same lobe (one waveform per family: harmonics N…4N of d along the base, crest-aligned and
   averaged), evenly spaced along the base outline, the same shape only bigger but within the part's size:
   depth = min(the original's depth-to-period ratio × the new period, the original crest + `crest_margin_l` × L)
   above the mean outline, floored at `amp_min_l` × L (both 1 line by default; the floor wins a conflict); valleys
   on the mean outline, crests outward (maintainer: "more material and thicker walls is fine", but "the overall volume is
   key" — parent 2026-10-31, replacing round 1's "inside the original envelope", which smoothed the look away);
7. a hole keeps its cavity (its own lobes), cut back only where the wall to the outer boundary would be thinner than
   one printed line (more material is fine — maintainer);
8. `vase=True` (or stack.meta["vase"]) returns each rebuilt outer boundary as a one-bead outline (vase mode).
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Optional

import numpy as np

from .contracts import OpReport, SectionStack
from .registry import register

#: rays per contour for r(θ) (ours)
SAMPLES = 720
#: a harmonic is a scallop order when it is ≥ PEAK_SNR × the median of the others and ≥ max(PEAK_MIN_UM, PEAK_MIN_FRAC ×
#: the mean radius) [ASSUMED] (ours)
PEAK_SNR = 6.0
PEAK_MIN_UM = 0.25
PEAK_MIN_FRAC = 0.02
#: … and ≥ this many times every other harmonic at or above N/2 (fix round, parent 2026-10-31) [ASSUMED] (ours)
DOMINANCE = 3.0
#: the lowest scallop order: 3, 4, 5 lobes are a base shape (a triangle, a square), not a ring of scallops (parent)
MIN_ORDER = 6
#: a contour that simplifies to ≤ this many vertices per lobe is a polygon / star, not scallops (ours)
POLY_VERTS_PER_LOBE = 3.5
#: a family is scalloped when the scallops show on ≥ this share of its layers (and ≥ 3 layers) (ours)
FAMILY_MIN_SHARE = 0.25
#: the shallowest rebuilt scallop, in line widths (`amp_min_l`; parent 2026-10-31 fix round 3: 1.0 — still prints and
#: stays visible; the plan's 1.5 L is the caller's choice)
AMP_MIN_L = 1.0
#: crests may go at most this many line widths past the original's crest outline (parent 2026-10-31: the cup's
#: uncapped 6-point star grew 56 % wider and 3.6× the material)
CREST_MARGIN_L = 1.0
#: lobe waveform: harmonics of N kept (N, 2N, …) (ours)
WAVE_HARMONICS = 4


def _cancelled(cancel) -> None:
    if cancel is not None and cancel():
        from ..progress import Cancelled
        raise Cancelled("contour_harmonics cancelled")


def _polys(geom) -> list:
    if geom is None or geom.is_empty:
        return []
    return [g for g in getattr(geom, "geoms", [geom]) if g.geom_type == "Polygon" and not g.is_empty]


def radial_profile(ring_xy: np.ndarray, center, n: int = SAMPLES) -> np.ndarray:
    """r(θ) of a closed ring about `center` at n uniform angles: the farthest crossing of each ray (NaN where a ray
    misses — the centre is outside the contour)."""
    P = np.asarray(ring_xy, dtype=float)[:, :2] - np.asarray(center, dtype=float)
    if np.allclose(P[0], P[-1]):
        P = P[:-1]
    Q = np.roll(P, -1, axis=0)
    E = Q - P
    th = np.arange(n) * (2 * math.pi / n)
    d = np.column_stack([np.cos(th), np.sin(th)])
    den = d[:, 0:1] * E[None, :, 1] - d[:, 1:2] * E[None, :, 0]               # cross(d, e)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (P[None, :, 0] * E[None, :, 1] - P[None, :, 1] * E[None, :, 0]) / den      # cross(p, e) / cross(d, e)
        s = (P[None, :, 0] * d[:, 1:2] - P[None, :, 1] * d[:, 0:1]) / den              # cross(p, d) / cross(d, e)
    ok = (np.abs(den) > 1e-18) & (s >= -1e-12) & (s <= 1 + 1e-12) & (t > 0)
    t = np.where(ok, t, -np.inf)
    r = t.max(axis=1)
    r[~np.isfinite(r)] = np.nan
    return r


def harmonic_spectrum(r: np.ndarray) -> np.ndarray:
    """Complex harmonic coefficients c_m of r(θ) (r(θ) = Σ Re(c_m e^{imθ}) for m ≥ 0; c_0 = the mean)."""
    n = len(r)
    F = np.fft.rfft(r) / n
    F[1:] *= 2.0
    return F


def dominant_order(r: np.ndarray, *, m_min: int = MIN_ORDER, min_amp_mm: float = 0.0) -> Optional[dict]:
    """The scallop order of r(θ): {"N", "amp" (mm, the harmonic's amplitude), "snr", "rbar"} or None when the contour
    has no real periodic feature (see the module notes):
    * N ≥ `m_min` (6: a square / triangle base is a shape, not a scallop family);
    * amplitude ≥ PEAK_MIN_FRAC (2 %) of the mean radius, ≥ `min_amp_mm` (a quarter bead) and ≥ PEAK_MIN_UM;
    * ≥ PEAK_SNR × the median harmonic and ≥ DOMINANCE × every other harmonic at or above N/2 (the base shape's own
      low harmonics may be larger), and not a multiple of a stronger, coarser harmonic (the 8, 12 … of a square).
    Candidates are ranked by curvature (amplitude × m²) — scallops are ripples on a base shape."""
    if r is None or np.any(~np.isfinite(r)):
        return None
    F = harmonic_spectrum(r)
    a = np.abs(F)
    rbar = float(a[0])
    hi = len(r) // 4
    if rbar <= 0 or hi <= m_min + 2:
        return None
    band = a[m_min:hi + 1]
    ms = np.arange(m_min, hi + 1)
    thr = max(PEAK_MIN_UM / 1000.0, PEAK_MIN_FRAC * rbar, float(min_amp_mm))
    for m in (ms[np.argsort(-(band * ms.astype(float) ** 2))]).tolist()[:12]:
        peak = float(a[m])
        if peak < thr:
            continue
        if any(m % j == 0 and m // j >= 3 and a[m // j] > peak for j in range(2, m // 3 + 1)):
            continue                                        # a harmonic of a coarser base shape
        harm = {q for j in range(1, 6) for q in (j * m - 1, j * m, j * m + 1)}
        others = [float(a[q]) for q in range(max(m_min, m // 2), hi + 1) if q not in harm]
        if others and peak < DOMINANCE * max(others):
            continue                                        # not dominant: a rough outline, not scallops
        mask = np.array([q not in harm and not (q < m and a[q] > peak) for q in ms])
        noise = float(np.median(band[mask])) if mask.any() else 0.0
        if peak < PEAK_SNR * max(noise, 1e-12):
            continue
        return {"N": int(m), "amp": peak, "snr": peak / max(noise, 1e-12), "rbar": rbar}
    return None


def is_polygonal(ring, rbar: float, N: int, tol_frac: float = 0.002) -> bool:
    """A cheap pre-gate: an outline that simplifies (Douglas–Peucker at `tol_frac` × its size — a quarter of the
    shallowest scallops that count) to at most POLY_VERTS_PER_LOBE vertices per lobe has no room for N curved
    scallops (a square, a triangle) (ours)."""
    n = len(ring.simplify(tol_frac * rbar).coords) - 1
    return n <= POLY_VERTS_PER_LOBE * N


# --------------------------------------------------------------------------- #
# scallops along arc length (fix round 2: a scalloped square / hexagon counts, not only near-circles)
# --------------------------------------------------------------------------- #
#: arc-length samples per contour (a power of two; more for very long outlines) (ours)
ARC_SAMPLES = 4096
#: a scallop family is ≥ this deep (peak to valley) relative to the base outline's equivalent radius (perimeter / 2π)
#: — gated on the ORIGINAL geometry, never on the bead (parent fix round 2: "depth ≥ ~1 %") [ASSUMED] (ours)
DEPTH_FRAC = 0.008
#: the fewest scallops a rebuilt edge keeps: 2 per side of the base's symmetry, at least 6 in all (parent: "your call")
MIN_TOTAL_LOBES = 6
MIN_PER_SIDE = 2


def _ccw_xy(ring) -> np.ndarray:
    from shapely.geometry import Polygon
    from shapely.geometry.polygon import orient
    return np.asarray(orient(Polygon(ring), 1.0).exterior.coords)[:-1, :2]


def concave_valleys(z: np.ndarray, P: float, N: int) -> int:
    """How many concave stretches the outline (z sampled evenly along its length P, smoothed to harmonics ≤ 4N + 1) has —
    bending inward at least half as sharply as the equal-perimeter circle bends outward. Scallops meet in concave
    valleys; a rounded hexagon / square has none (ours)."""
    M = len(z)
    Z = np.fft.fft(z)
    m = np.fft.fftfreq(M, 1.0 / M)
    Z[np.abs(m) > 4 * N + 1] = 0.0
    w = 2j * math.pi * m / P
    z1, z2 = np.fft.ifft(Z * w), np.fft.ifft(Z * w * w)
    kappa = np.imag(np.conj(z1) * z2) / np.maximum(np.abs(z1), 1e-18) ** 3
    neg = kappa < -0.5 * 2 * math.pi / P
    return int(np.sum(neg & ~np.roll(neg, 1)))


def arc_scallops(ring, *, min_order: int = MIN_ORDER) -> Optional[dict]:
    """Scallops along the arc length of a closed ring: the ring resampled by arc length as z(s) = x + iy, a base
    outline = its low-pass (harmonics below half the scallop order), d(s) = the offset from the base along the base's
    outward normal; a scallop family = a dominant periodic d(s) of N ≥ `min_order` periods (≥ DOMINANCE × every other
    harmonic from N/2 to 2N, ≥ PEAK_SNR × the median), ≥ DEPTH_FRAC of the base's equivalent radius deep.
    Returns {N, perimeter, req, depth, crest, coef (harmonics N…4N of d), base, normal, s, s0, dominance} or None."""
    xy = _ccw_xy(ring)
    if len(xy) < 8:
        return None
    seg = np.hypot(*np.diff(np.vstack([xy, xy[:1]]), axis=0).T)
    sc = np.concatenate([[0.0], np.cumsum(seg)])
    P = float(sc[-1])
    if P <= 0:
        return None
    M = ARC_SAMPLES
    while M < 8 * len(xy) and M < 16384:
        M *= 2
    su = np.linspace(0.0, P, M, endpoint=False)
    z = np.interp(su, sc, np.r_[xy[:, 0], xy[0, 0]]) + 1j * np.interp(su, sc, np.r_[xy[:, 1], xy[0, 1]])
    Z = np.fft.fft(z) / M
    m = np.fft.fftfreq(M, 1.0 / M).astype(int)
    A = np.abs(Z[1:M // 2]) + np.abs(Z[::-1][:M // 2 - 1])           # |Z_k| + |Z_-k|, k = 1 …
    ks = np.arange(max(2, min_order - 1), M // 8)
    if len(ks) == 0:
        return None
    tried = set()
    order = ks[np.argsort(-(A[ks - 1] * ks.astype(float) ** 2))][:10].tolist()
    # base cuts per candidate: half the order first; closer to it when the base's own corners leak into the band just
    # above a low cut (a rounded square with N a multiple of 4)
    for k, cut in [(k, max(2, (k * f) // 6)) for k in order for f in (3, 4, 5)]:
        if cut in tried:
            continue
        tried.add(cut)
        Zb = Z.copy()
        Zb[np.abs(m) > cut] = 0.0
        base = np.fft.ifft(Zb) * M
        db = np.roll(base, -1) - np.roll(base, 1)
        t = db / np.maximum(np.abs(db), 1e-18)
        nrm = -1j * t                                                    # outward for a CCW outline
        d = np.real((z - base) * np.conj(nrm))
        D = np.fft.rfft(d) / M * 2.0                                     # detection: along the outline itself
        a = np.abs(D)
        lo, hi = max(min_order, k - 3), min(len(a) - 1, k + 3)
        if hi < lo:
            continue
        N = int(lo + np.argmax(a[lo:hi + 1]))
        harm = {q for j in range(1, 6) for q in (j * N - 1, j * N, j * N + 1)}
        others = [a[q] for q in range(max(3, N // 2), min(len(a) - 1, 2 * N) + 1) if q not in harm]
        if not others or a[N] < DOMINANCE * max(others):
            continue
        band = a[3:min(len(a), 4 * N + 2)]
        if a[N] < PEAK_SNR * max(float(np.median(band)), 1e-15):
            continue
        if N <= 2 * MIN_ORDER and concave_valleys(z, P, N) < N / 2:
            continue                                     # a few convex lobes: a rounded polygon, not scallops
        sb = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(np.r_[base, base[:1]])))])
        Pb = float(sb[-1])                                               # the BASE outline's length
        if Pb <= 0:
            continue
        reqb = Pb / (2 * math.pi)
        # the lobe's profile as a function of the length along the BASE (its true shape there); the detection stays
        # on the outline's own arc length (scallops are spaced evenly along the outline itself)
        su_b = np.linspace(0.0, Pb, M, endpoint=False)
        d_b = np.interp(su_b, sb[:-1], d, period=Pb)
        D_b = np.fft.rfft(d_b) / M * 2.0
        coef = [D_b[j * N] if j * N < len(D_b) else 0.0 for j in range(1, WAVE_HARMONICS + 1)]
        phi = np.arange(1024) * (2 * math.pi / 1024)
        w = sum(np.real(c * np.exp(1j * (j + 1) * phi)) for j, c in enumerate(coef))
        depth = float(w.max() - w.min())
        if depth < DEPTH_FRAC * reqb:
            continue
        base = np.interp(su_b, sb[:-1], base.real, period=Pb) + 1j * np.interp(su_b, sb[:-1], base.imag, period=Pb)
        nrm = np.interp(su_b, sb[:-1], nrm.real, period=Pb) + 1j * np.interp(su_b, sb[:-1], nrm.imag, period=Pb)
        nrm = nrm / np.maximum(np.abs(nrm), 1e-18)
        sb = np.r_[su_b, Pb]
        cen = base.mean()
        ang = np.angle(base - cen)
        right = np.real(base - cen) > 0
        i0 = int(np.argmin(np.where(right, np.abs(ang), np.inf)))
        return {"N": N, "perimeter": Pb, "req": reqb, "depth": depth, "crest": float(w.max()), "coef": coef,
                "base": base, "normal": nrm, "s": sb[:-1], "s0": float(sb[i0]), "dominance": float(a[N] / max(others)),
                "arc_length": P}
    return None


def base_symmetry(base: np.ndarray) -> int:
    """Rotational symmetry of a base outline (2…12 — a square 4, a hexagon 6), 1 for a near-circle."""
    cen = base.mean()
    r = np.abs(base - cen)
    th = np.angle(base - cen)
    order = np.argsort(th)
    tt = np.linspace(-math.pi, math.pi, 720, endpoint=False)
    rr = np.interp(tt, th[order], r[order], period=2 * math.pi)
    F = np.abs(np.fft.rfft(rr)) / len(rr) * 2
    rbar = float(np.mean(rr))
    amp, mm = max((F[q], q) for q in range(2, 13))
    return int(mm) if amp >= 0.005 * rbar else 1


def _count_min(sym: int, min_total: int = MIN_TOTAL_LOBES) -> int:
    sym = max(1, int(sym))
    n_min = max(int(min_total), MIN_PER_SIDE * sym if sym > 1 else 0)
    return int(math.ceil(n_min / sym) * sym)


def choose_count(N: int, perimeter_mm: float, p_min_mm: float, sym: int = 1,
                 min_total: int = MIN_TOTAL_LOBES) -> tuple[int, bool]:
    """The new scallop count (parent fix rounds 1 and 2): a multiple of the base's symmetry (the same count on every
    side group), at least `min_total` and 2 per side, at most what prints (perimeter / p_min), fewer than N;
    preferably a divisor of N (the original's spacing). Returns (N′, fits) — (the minimum, False) when nothing prints."""
    sym = max(1, int(sym))
    n_min = _count_min(sym, min_total)
    fit = int(math.floor(perimeter_mm / max(p_min_mm, 1e-12) + 1e-9))
    cands = [n for n in range(min(fit, N - 1), n_min - 1, -1) if n % sym == 0]
    if not cands:
        return n_min, False
    divs = [n for n in cands if N % n == 0]
    return (divs[0] if divs else cands[0]), True


def choose_order(N: int, perimeter_mm: float, p_min_mm: float, min_lobes: int = MIN_TOTAL_LOBES) -> tuple[int, bool]:
    """choose_count for a round base (the first fix round's name)."""
    return choose_count(N, perimeter_mm, p_min_mm, 1, min_lobes)


def printable_period_mm(n_layers: int, profile: Any) -> float:
    """p_min = 2 L + clearance_at(n): the narrowest scallop period that prints on a family `n_layers` tall (L = the
    1-layer line width, the design width; clearance_at carries the bead growth) — module notes step 4."""
    from ..preview.coverage import bead_width_mm
    return 2.0 * bead_width_mm(profile, 1) + profile.clearance_at_mm(max(1, int(n_layers)))


def printable_scallops(N: int, perimeter_mm: float, n_layers: int, profile: Any, *, sym: int = 1,
                       min_total: int = MIN_TOTAL_LOBES) -> dict:
    """THE printable-scallop test (v1.1 A6, maintainer note 6: "the trash bin (500 micron tall, and 640) both resulted in no
    redesign"): how many of an outline's N scallops print at this size with this profile.  F1, `detail_reasons` and
    the heights the diagnosis suggests ("Try N µm tall") all call this one function, so a height it promises is a
    height at which F1 rebuilds that count.

    `perimeter_mm` = the base outline's length, `n_layers` = the family's layer count, `sym` = the base's rotational
    symmetry.  Returns {"N", "N_new" (the count F1 draws; N when every scallop prints), "fits" (N_new prints),
    "change" (F1 redraws: N_new < N), "too_fine" (the N drawn do not print), "p_min" (mm), "period" (mm)}."""
    N = max(1, int(N))
    p_min = printable_period_mm(n_layers, profile)
    period = float(perimeter_mm) / N
    if period >= p_min - 1e-12:
        return {"N": N, "N_new": N, "fits": True, "change": False, "too_fine": False, "p_min": p_min, "period": period}
    N_new, fits = choose_count(N, float(perimeter_mm), p_min, sym, min_total)
    return {"N": N, "N_new": int(N_new), "fits": bool(fits), "change": bool(fits and N_new < N), "too_fine": True,
            "p_min": p_min, "period": period}


def _prints_count(n_target: int, N: int, perimeter_mm: float, n_layers: int, profile: Any, sym: int,
                  min_total: int = MIN_TOTAL_LOBES) -> bool:
    """True when F1 keeps at least `n_target` scallops of this outline (all N when n_target ≥ N) — printable_scallops."""
    ps = printable_scallops(N, perimeter_mm, n_layers, profile, sym=sym, min_total=min_total)
    return bool(ps["fits"]) and ps["N_new"] >= min(int(n_target), ps["N"])


def height_for_count(n_target: int, perimeter_mm: float, height_mm: float, n_layers: int, profile: Any, *,
                     N: Optional[int] = None, sym: int = 1) -> float:
    """The part height (mm) at which `n_target` scallops along this outline print: the smallest uniform scale f at
    which `printable_scallops` (the outline f × as long, f × as many layers) keeps ≥ n_target of its N scallops
    (N = n_target when not given), × the height now.  The exact threshold — `suggested_height_mm` rounds it up."""
    N = int(n_target) if N is None else int(N)

    def ok(f: float) -> bool:
        return _prints_count(n_target, N, f * perimeter_mm, max(1, int(round(f * n_layers))), profile, sym)
    lo, hi = 1e-4, 1.0
    while not ok(hi):
        hi *= 2.0
        if hi > 1e6:
            return float("inf")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi * height_mm


#: a suggested height lies this share above the exact threshold before it is rounded up: re-slicing the model at the
#: new size moves the measured outline by a few tenths of a percent (layer planes at new heights, chords) [ASSUMED] (ours)
RESLICE_MARGIN = 0.01
#: suggested heights are rounded UP to this many significant digits — the number the user reads is the number that
#: holds (maintainer typed the "≈ 0.64 mm" of a 640.4 µm threshold, note 6) (ours)
SUGGEST_SIG_DIGITS = 2


def round_up_sig(x: float, digits: int = SUGGEST_SIG_DIGITS) -> float:
    """x rounded UP to `digits` significant digits (0.6404 → 0.65; 7.204 → 7.3)."""
    if not (x > 0) or not math.isfinite(x):
        return x
    e = math.floor(math.log10(x)) - (int(digits) - 1)
    q = 10.0 ** e
    v = math.ceil(x / q - 1e-9) * q
    return float(f"{v:.{max(0, -e)}f}") if e < 0 else float(v)


def suggested_height_mm(n_target: int, perimeter_mm: float, height_mm: float, n_layers: int, profile: Any, *,
                        N: Optional[int] = None, sym: int = 1) -> float:
    """The height (mm) the diagnosis suggests for keeping `n_target` scallops: the exact threshold
    (`height_for_count`) + RESLICE_MARGIN, rounded UP to SUGGEST_SIG_DIGITS significant digits, and checked with
    `printable_scallops` at that height (stepped up if the check fails)."""
    N = int(n_target) if N is None else int(N)
    x = height_for_count(n_target, perimeter_mm, height_mm, n_layers, profile, N=N, sym=sym)
    if not math.isfinite(x) or height_mm <= 0:
        return x
    h = round_up_sig(x * (1.0 + RESLICE_MARGIN))
    for _ in range(50):
        f = h / height_mm
        if _prints_count(n_target, N, f * perimeter_mm, max(1, int(round(f * n_layers))), profile, sym):
            return h
        h = round_up_sig(h * 1.0 + 10.0 ** (math.floor(math.log10(h)) - (SUGGEST_SIG_DIGITS - 1)))
    return h


def straight_edged(ring, depth: float, N: int) -> bool:
    """A polygon / star, sharp or with small rounded corners: simplified (Douglas–Peucker at 2 % of the ripple's depth)
    it keeps ≤ 2.5 vertices per lobe, or half its length lies on straight edges longer than half a lobe; curved
    scallops, even faceted ones, do neither (ours)."""
    xy = np.asarray(ring.simplify(0.02 * max(depth, 1e-9)).coords)[:, :2]
    if len(xy) - 1 <= 2.5 * N:
        return True
    seg = np.hypot(*np.diff(xy, axis=0).T)
    P = float(seg.sum())
    return P > 0 and float(seg[seg >= 0.5 * P / N].sum()) >= 0.5 * P


class _Contour:
    __slots__ = ("k", "pi", "role", "ring", "poly", "area", "arc", "key")

    def __init__(self, k, pi, role, ring, poly):
        self.k, self.pi, self.role, self.ring, self.poly = k, pi, role, ring, poly
        self.area = poly.area
        self.arc = None
        self.key = None


def _analyse(c: _Contour, cache: dict) -> None:
    xy = np.asarray(c.ring.coords)
    cen0 = c.poly.centroid
    key = (c.role == "E", len(xy), tuple(np.round(c.poly.bounds, 4)), round(cen0.x, 4), round(cen0.y, 4),
           round(c.area, 7))
    c.key = key
    if key in cache:
        c.arc = cache[key]
        return
    arc = None
    r_area = math.sqrt(max(c.area, 0.0) / math.pi)
    # cheap gate: a straight-edged outline too coarse for MIN_ORDER curved lobes cannot carry scallops
    if r_area > 0 and not is_polygonal(c.ring, r_area, MIN_ORDER):
        arc = arc_scallops(c.ring)
        if arc is not None and straight_edged(c.ring, arc["depth"], arc["N"]):
            arc = None                                    # a polygon / star outline, not scallops
    cache[key] = arc
    c.arc = arc


def _families(contours: list) -> dict:
    """Union-find over (run, contour): same role, consecutive runs, overlapping filled contours."""
    parent = list(range(len(contours)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    by_k: dict = {}
    for i, c in enumerate(contours):
        by_k.setdefault(c.k, []).append(i)
    ks = sorted(by_k)
    for ka, kb in zip(ks, ks[1:]):
        if kb - ka > 1:
            continue
        for i in by_k[kb]:
            ci = contours[i]
            for j in by_k[ka]:
                cj = contours[j]
                if cj.role[0] != ci.role[0] or not ci.poly.intersects(cj.poly):
                    continue
                if ci.poly.intersection(cj.poly).area >= 0.3 * min(ci.area, cj.area):
                    parent[find(i)] = find(j)
    fams: dict = {}
    for i in range(len(contours)):
        fams.setdefault(find(i), []).append(i)
    return fams


def _runs(stack: SectionStack) -> list:
    """Runs of identical layers (B3's stack.layer_runs, 0.1 µm); one run per layer when it is not available."""
    try:
        from .stack import layer_runs
        return list(layer_runs(stack))
    except Exception:                                   # pragma: no cover - a stand-in stack
        return [(k, k + 1) for k in range(stack.n_layers)]


def _lobe(cs: list) -> np.ndarray:
    """One lobe shape per family (harmonics N…4N of the members' d(s), crest at phase 0, averaged, in [-1, 1])."""
    phi = np.arange(4096) * (2 * math.pi / 4096)
    acc = np.zeros_like(phi)
    for c in cs:
        w = sum(np.real(co * np.exp(1j * (j + 1) * phi)) for j, co in enumerate(c.arc["coef"]))
        w = np.roll(w, -int(np.argmax(w)))
        acc += (w - 0.5 * (w.max() + w.min())) / max(0.5 * (w.max() - w.min()), 1e-18)
    acc /= max(1, len(cs))
    return (acc - 0.5 * (acc.max() + acc.min())) / max(0.5 * (acc.max() - acc.min()), 1e-18)


def _rebuild_ring(arc: dict, lobe: np.ndarray, N_new: int, depth_new: float):
    """The ring with N′ copies of the lobe evenly spaced along its base outline (a crest at the base's angle-0 point),
    valleys on the base (the mean outline), crests `depth_new` outward of it."""
    from shapely.geometry import Polygon
    s, P = arc["s"], arc["perimeter"]
    ph = (2 * math.pi * N_new * (s - arc["s0"]) / P) % (2 * math.pi)
    w = np.interp(ph, np.arange(4096) * (2 * math.pi / 4096), lobe, period=2 * math.pi)
    d_new = depth_new * (1.0 + w) / 2.0
    z = arc["base"] + arc["normal"] * d_new
    return Polygon(np.column_stack([z.real, z.imag])).buffer(0)


def _scallop_plans(stack: SectionStack, profile: Any, runs: list, cancel=None):
    """Contours (once per run), their families and one decision per scallop family."""
    from shapely.geometry import Polygon
    from ..preview.coverage import bead_width_mm
    L = bead_width_mm(profile, 1)
    cache: dict = {}
    contours: list = []
    rep_polys: dict = {}
    for ri, (k0, k1) in enumerate(runs):
        _cancelled(cancel)
        polys = _polys(stack.sections[k0])
        rep_polys[ri] = polys
        for pi, P in enumerate(polys):
            c = _Contour(ri, pi, "E", P.exterior, Polygon(P.exterior))
            _analyse(c, cache)
            contours.append(c)
            for hj, ring in enumerate(P.interiors):
                c = _Contour(ri, pi, f"H{hj}", ring, Polygon(ring))
                _analyse(c, cache)
                contours.append(c)
    run_len = {ri: k1 - k0 for ri, (k0, k1) in enumerate(runs)}
    fams = _families(contours)
    plans: dict = {}
    for root, idx in fams.items():
        cs = [contours[i] for i in idx]
        dets = [c.arc["N"] for c in cs if c.arc]
        if not dets:
            continue
        N = Counter(dets).most_common(1)[0][0]
        with_n = [c for c in cs if c.arc and abs(c.arc["N"] - N) <= max(1, N // 50)]
        n_layers = sum(run_len[r] for r in {c.k for c in cs})
        if sum(run_len[r] for r in {c.k for c in with_n}) < max(3, FAMILY_MIN_SHARE * n_layers):
            continue                                    # a few stray layers are not a scallop family
        ref = min(with_n, key=lambda c: c.arc["perimeter"])
        P_min = ref.arc["perimeter"]
        sym = base_symmetry(ref.arc["base"])
        ps = printable_scallops(N, P_min, n_layers, profile, sym=sym)       # the one printable test (v1.1 A6)
        rec = {"N": N, "n_layers": n_layers, "p_min": ps["p_min"], "perimeter": P_min, "period": P_min / N,
               "role": cs[0].role[0], "members": [i for i in idx if contours[i] in with_n], "sym": sym,
               "k0": runs[min(c.k for c in with_n)][0], "k1": runs[max(c.k for c in with_n)][1],
               "depth": float(np.median([c.arc["depth"] for c in with_n])),
               # the look to keep: peak-to-valley over period (the same shape, only bigger)
               "aspect": float(np.median([c.arc["depth"] * c.arc["N"] / c.arc["perimeter"] for c in with_n])),
               "crest": float(np.median([c.arc["crest"] for c in with_n]))}
        rec.update(N_new=ps["N_new"], change=ps["change"], fits=ps["fits"], too_fine=ps["too_fine"])
        plans[root] = rec
    fam_of = {i: root for root, idx in fams.items() for i in idx}
    pos = {(c.k, c.pi, c.role): i for i, c in enumerate(contours)}
    for root, rec in plans.items():                     # a hole follows its outer boundary (one count)
        if rec["role"] != "H":
            continue
        outer = Counter(fam_of.get(pos.get((contours[i].k, contours[i].pi, "E"))) for i in rec["members"])
        o = outer.most_common(1)[0][0] if outer else None
        if o in plans and abs(plans[o]["N"] - rec["N"]) <= 1:
            rec.update(N_new=plans[o]["N_new"], change=plans[o]["change"], fits=plans[o]["fits"], linked_to=o)
    return contours, rep_polys, plans, pos, L


def scallop_depth(aspect: float, period: float, crest: float, L: float, amp_min_l: float = AMP_MIN_L,
                  crest_margin_l: float = CREST_MARGIN_L) -> tuple[float, str]:
    """The rebuilt scallop's depth above the mean outline (mm) and what set it: "shape" (the original's depth / period
    × the new period), "cap" (the original crest + `crest_margin_l` lines) or "floor" (`amp_min_l` lines; it wins a
    conflict with the cap)."""
    d, why = aspect * period, "shape"
    cap = crest + crest_margin_l * L
    if cap < d:
        d, why = cap, "cap"
    if d < amp_min_l * L:
        d, why = amp_min_l * L, "floor"
    return d, why


def _plain(rec: dict, stack: SectionStack, profile: Any) -> dict:
    """The plain sentence + numbers for a scallop family that is too fine at this size (DETAIL)."""
    height = (float(max(stack.z_mm)) + 0.5 * float(stack.layer_height_mm)) if stack.z_mm else \
        stack.n_layers * float(stack.layer_height_mm)
    from ..preview.coverage import bead_width_mm
    L = bead_width_mm(profile, 1)
    n_min = _count_min(rec["sym"])
    # v1.1 A6: the suggested heights come from the same printable test as F1 (`printable_scallops`), rounded UP so the
    # number shown (text, "Try N µm tall") is a height at which F1 rebuilds that count
    x = suggested_height_mm(n_min, rec["perimeter"], height, rec["n_layers"], profile, N=rec["N"], sym=rec["sym"])
    y = suggested_height_mm(rec["N"], rec["perimeter"], height, rec["n_layers"], profile, N=rec["N"], sym=rec["sym"])
    # at those heights the scallops get the rebuild's depth rule (the same shape, ≥ one line deep) — period decides

    def depth_at(n: int, hh: float) -> float:
        if not math.isfinite(hh):
            return 0.0
        f = hh / height
        return scallop_depth(rec["aspect"], f * rec["perimeter"] / n, f * rec["crest"], L)[0]
    where = "scalloped edge" if rec["role"] == "E" else "scalloped inner edge"
    head = (f"At this size the {where} ({rec['N']} scallops, {rec['period'] * 1000:.0f} µm apart) is finer than one "
            "printed line, so it prints as a smooth outline.")
    if rec.get("fits"):
        tail = (f" Optimizing keeps {rec['N_new']} larger scallops; all {rec['N']} need the part ≈ {y:.2g} mm "
                "tall.")
    else:
        tail = f" Keeping {n_min} scallops needs the part ≈ {x:.2g} mm tall; all {rec['N']} need ≈ {y:.2g} mm."
    sugg = []
    for n_s, hh in ((n_min, x), (rec["N"], y)):
        if math.isfinite(hh) and hh > height * (1 + 1e-9) and not any(s["count"] == n_s for s in sugg):
            sugg.append({"count": int(n_s), "height_um": round(hh * 1000.0, 1), "scale": round(hh / height, 6),
                         "basis": "contour.printable_scallops at that size, same profile (+1 % re-slice margin, "
                                  "rounded up) (ours)"})
    return {"plain": head + tail, "N": rec["N"], "period_um": round(rec["period"] * 1000, 1),
            "depth_um": round(rec["depth"] * 1000, 2), "p_min_um": round(rec["p_min"] * 1000, 1),
            "printable_count": rec["N_new"] if rec.get("fits") else 0, "count_min": n_min,
            "height_for_min_mm": x, "height_for_all_mm": y, "height_mm": round(height, 3),
            "suggested_heights_um": [s["height_um"] for s in sugg], "suggestions": sugg,
            "profile": f"{getattr(profile, 'nozzle_um', '?')} at {float(profile.critical_angle_deg):g}°",
            "depth_for_min_um": round(depth_at(n_min, x) * 1000, 1), "depth_for_all_um": round(depth_at(rec["N"], y) * 1000, 1),
            "aspect": round(rec["aspect"], 3), "base_symmetry": rec["sym"]}


def _sample_runs(stack: SectionStack, max_runs: int) -> list:
    """Contiguous blocks of layers for a quick look (the diagnosis): runs of the very same section (object or WKB),
    merged into ≤ about `max_runs` blocks, each read from its first layer — no shape comparison (B3's layer_runs
    compares shapes within 0.1 µm, which takes tens of seconds on a 250-layer tapered part)."""
    n = stack.n_layers
    secs = stack.sections
    starts = [0]
    for k in range(1, n):
        a, b = secs[k], secs[k - 1]
        if not (a is b or (a is not None and b is not None and a.wkb == b.wkb)):
            starts.append(k)
    step = n / max(1, int(max_runs))
    keep = []
    for k0 in starts:
        if not keep or k0 >= keep[-1] + step:
            keep.append(k0)
    return [(k0, k1) for k0, k1 in zip(keep, keep[1:] + [n])]


def detail_reasons(stack: SectionStack, profile: Any, *, max_runs: int = 24) -> list:
    """DETAIL reasons for the diagnosis (fix round 2): every scallop family finer than one printed line at this size —
    code "DETAIL", severity "warn", the plain sentence in detail["plain"], suggested_ops ("contour_harmonics",).
    A quick look: ≤ about `max_runs` blocks of layers, each read from its first layer (`_sample_runs`)."""
    from .contracts import Reason
    _, _, plans, _, _ = _scallop_plans(stack, profile, _sample_runs(stack, max_runs))
    out = []
    for rec in sorted(plans.values(), key=lambda r: (r["role"] != "E", -r["n_layers"])):
        if not rec.get("too_fine"):
            continue
        if rec["role"] == "H" and rec.get("linked_to") in plans:
            continue                                    # the outer edge's reason covers its inner wall
        out.append(Reason(code="DETAIL", k0=int(rec["k0"]), k1=int(rec["k1"]) - 1, severity="warn",
                          detail=_plain(rec, stack, profile), suggested_ops=("contour_harmonics",)))
    return out


def contour_harmonics(stack: SectionStack, profile: Any, *, intent: str = "preserve", vase: Optional[bool] = None,
                      min_lobes: int = MIN_TOTAL_LOBES, amp_min_l: float = AMP_MIN_L,
                      crest_margin_l: float = CREST_MARGIN_L, cancel=None,
                      **opts: Any) -> tuple[SectionStack, OpReport]:
    """F1 (module notes; parent fix rounds 1–2). Pure: `stack` is not changed; a stack without a scallop family that
    can be redrawn comes back as the very same object (with the reason in the report).
    * scallops found along ARC LENGTH as the offset from a smoothed base outline (squares, hexagons … count);
    * worked once per run of identical layers (stack.layer_runs): the output repeats the same runs;
    * N′ = a multiple of the base's symmetry, ≥ 2 per side and ≥ 6, at most what prints, preferably a divisor of N;
    * every lobe is the same lobe (one per family), evenly spaced along the base outline, the same shape only bigger:
      depth = min(original depth / period × the new period, original crest + `crest_margin_l` × L), at least
      `amp_min_l` × L (the floor wins a conflict); valleys on the mean outline, crests outward (the report gives the
      volume);
    * a hole keeps its cavity, cut back only where the wall to the outer boundary would be thinner than one line;
    * `vase=True` (or stack.meta["vase"]) → each rebuilt outer boundary as a one-bead outline."""
    import shapely
    from shapely.geometry import Polygon
    vase = bool(stack.meta.get("vase", False)) if vase is None else bool(vase)
    h = float(stack.layer_height_mm)
    runs = _runs(stack)
    contours, rep_polys, plans, pos, L = _scallop_plans(stack, profile, runs, cancel)
    if min_lobes != MIN_TOTAL_LOBES:                    # a caller's own minimum count
        for rec in plans.values():
            if rec.get("too_fine") and "linked_to" not in rec:
                ps = printable_scallops(rec["N"], rec["perimeter"], rec["n_layers"], profile, sym=rec["sym"],
                                        min_total=min_lobes)
                rec.update(N_new=ps["N_new"], fits=ps["fits"], change=ps["change"])
    new_ring: dict = {}
    for root, rec in plans.items():
        if not rec["change"]:
            continue
        cs = [contours[i] for i in rec["members"]]
        lobe = _lobe(cs)
        rec["amp"], rec["why"] = {}, Counter()
        for c, i in zip(cs, rec["members"]):
            depth_new, why = scallop_depth(rec["aspect"], c.arc["perimeter"] / rec["N_new"], c.arc["crest"], L,
                                           float(amp_min_l), float(crest_margin_l))
            new_ring[i] = _rebuild_ring(c.arc, lobe, rec["N_new"], depth_new)
            rec["amp"][i] = depth_new / 2.0
            rec["why"][why] += 1
            if c.arc["crest"] + float(crest_margin_l) * L < float(amp_min_l) * L:
                rec["why"]["floor_over_cap"] += 1
    out_secs = list(stack.sections)
    added = removed = v0 = 0.0
    for ri, (k0, k1) in enumerate(runs):
        _cancelled(cancel)
        polys = rep_polys[ri]
        v0 += sum(P.area for P in polys) * h * (k1 - k0)
        ids = [[pos.get((ri, pi, "E"))] + [pos.get((ri, pi, f"H{j}")) for j in range(len(P.interiors))]
               for pi, P in enumerate(polys)]
        if not any(i in new_ring for row in ids for i in row):
            continue
        parts = []
        for pi, P in enumerate(polys):
            ei = ids[pi][0]
            ext = new_ring.get(ei, Polygon(P.exterior))
            if vase and ei in new_ring:
                inner = ext.buffer(-L)
                parts.append(ext.difference(inner) if not inner.is_empty else ext)
                continue
            wall_in = ext.buffer(-L, quad_segs=8)       # the cavity may come no closer than one printed line
            part = ext
            for j, ring in enumerate(P.interiors):
                hole = new_ring.get(ids[pi][j + 1], Polygon(ring))
                hole = hole.intersection(wall_in) if not wall_in.is_empty else hole
                if not hole.is_empty:
                    part = part.difference(hole)
            parts.append(part)
        new = shapely.union_all(parts)
        old = stack.sections[k0]
        added += new.difference(old).area * h * (k1 - k0)
        removed += old.difference(new).area * h * (k1 - k0)
        for k in range(k0, k1):
            out_secs[k] = new                            # the run stays one run
    changed = [r for r in plans.values() if r["change"]]
    main = max(changed, key=lambda r: (r["role"] == "E", r["n_layers"])) if changed else None
    rep = OpReport(op="contour_harmonics", params={"line_width_um": round(L * 1000, 2), "vase": vase,
                                                  "min_lobes": int(min_lobes), "amp_min_l": float(amp_min_l),
                                                  "crest_margin_l": float(crest_margin_l), "intent": intent})
    if main is None:
        fine = [r for r in plans.values() if r.get("too_fine") and "linked_to" not in r]
        if fine:                                         # too fine even for the fewest scallops: explain, no change
            m0 = max(fine, key=lambda r: (r["role"] == "E", r["n_layers"]))
            det = _plain(m0, stack, profile)
            rep.summary = det["plain"]
            rep.params.update({k: v for k, v in det.items() if k != "plain"})
            rep.elements_before = rep.elements_after = {"lobes": m0["N"]}
            rep.warnings = ["no printable scallop count at this size — the edge prints smooth"]
        elif plans:
            m0 = max(plans.values(), key=lambda r: r["n_layers"])
            rep.summary = (f"Scallops kept as they are: {m0['N']} lobes, each {m0['period'] * 1000:.0f} µm wide — "
                           f"printable (≥ {m0['p_min'] * 1000:.0f} µm)")
            rep.elements_before = rep.elements_after = {"lobes": m0["N"]}
        else:
            rep.summary = "No scalloped contour found — nothing to change"
        rep.details = ["a scallop family = a dominant periodic ripple of ≥ 6 along an outline (offset from its smoothed "
                       "base), ≥ 0.8 % of its size deep, on a curved (not straight-edged) outline"]
        return stack, rep                                # unchanged: the very same stack
    where = "Rim" if main["role"] == "E" else "Inner contour"
    sym = ("evenly spaced, the edge's symmetry kept" if (main["N"] % main["N_new"] == 0 or main["sym"] > 1)
           else "evenly spaced")
    depth_um = 2000.0 * max(main["amp"].values())
    wide_um = main["perimeter"] / main["N_new"] * 1000
    v_ratio = (v0 + added - removed) / v0 if v0 > 0 else 1.0
    why = max(("shape", "cap", "floor"), key=lambda w: main["why"].get(w, 0))
    shape = {"shape": "of the same shape", "cap": f"(depth capped {float(crest_margin_l):g} line past the original "
             "crests)", "floor": f"({float(amp_min_l):g} line deep at least)"}[why]
    rep.summary = (f"{where}: {main['N']} scallops → {main['N_new']} larger ones {shape} (each "
                   f"{wide_um:.0f} µm wide, {depth_um:.0f} µm deep, {sym}; printable from "
                   f"{main['p_min'] * 1000:.0f} µm); material {v_ratio:.2f}× the original")
    if any(r["why"].get("floor_over_cap") for r in changed):
        rep.warnings.append(f"the {float(amp_min_l):g}-line minimum depth wins over the {float(crest_margin_l):g}-line "
                            "crest cap: crests go further out than the cap")
    rep.params.update({"N": main["N"], "N_new": main["N_new"], "p_min_um": round(main["p_min"] * 1000, 1),
                       "period_um": round(main["period"] * 1000, 1), "base_symmetry": main["sym"],
                       "amplitude_um": round(max(main["amp"].values()) * 1000, 2), "depth_um": round(depth_um, 1),
                       "aspect_before": round(main["aspect"], 3),
                       "aspect_after": round(depth_um / max(wide_um, 1e-9), 3),
                       "volume_ratio": round(v_ratio, 3), "added_mm3": float(added), "removed_mm3": float(removed),
                       "depth_set_by": why, "crest_um": round(main["crest"] * 1000, 2),
                       "families": [{"role": r["role"], "N": r["N"], "N_new": r["N_new"], "layers": r["n_layers"],
                                     "p_min_um": round(r["p_min"] * 1000, 1), "period_um": round(r["period"] * 1000, 1)}
                                    for r in changed]})
    rep.details = [f"why: {main['N']} scallops are {main['period'] * 1000:.0f} µm apart; two printed lines "
                   f"({2 * L * 1000:.0f} µm) and the gap that stays open at {main['n_layers']} layers "
                   f"({profile.clearance_at_um(main['n_layers']):.0f} µm) need {main['p_min'] * 1000:.0f} µm",
                   "every scallop is the same scallop, evenly spaced along the edge, the original's shape only bigger "
                   f"(depth / width {main['aspect']:.2f}), crests at most {float(crest_margin_l):g} line past the "
                   f"original's, at least {float(amp_min_l):g} line deep; valleys on the mean outline, crests outward; "
                   "the cavity is kept, the wall ≥ one printed "
                   f"line ({L * 1000:.0f} µm)" + ("; vase mode: one-line outline" if vase else "")]
    rep.added_mm3, rep.removed_mm3 = float(added), float(removed)
    rep.elements_before = {"lobes": main["N"], "lobe_families": len(changed)}
    rep.elements_after = {"lobes": main["N_new"], "lobe_families": len(changed)}
    new_stack = SectionStack(sections=out_secs, z_mm=list(stack.z_mm), layer_height_mm=stack.layer_height_mm,
                             name=stack.name, pillars=list(stack.pillars),
                             meta={**stack.meta, "ops": list(stack.meta.get("ops", []))
                                   + [{"op": "contour_harmonics", "params": dict(rep.params)}]})
    return new_stack, rep


register("contour_harmonics", contour_harmonics)
