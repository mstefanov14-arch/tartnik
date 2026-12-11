"""
ajslice.calib_images.layout — registration of a WHOLE-coupon image from the coupon's own layout (v1.2 item 7).

With one image of the whole coupon there is no scale bar to click and, often, no metadata: the printed features
themselves carry the scale.  `register_layout` finds the dark deposits (blobs), then votes for the similarity
(scale, rotation, translation) that places the most coupon features on blobs of a compatible shape, in the image as
it is and in its left-right mirror.  A Hough vote per (scale, rotation) keeps it fast (no pair loops); the best
hypotheses are re-fitted by least squares on one-to-one matches, and the orientation with the most features within a
tight tolerance wins.  Nothing here guesses silently: the result carries the runner-up's count, so the caller can say
"ambiguous".  The rows of the coupon are near-mirror-symmetric point sets, so the mirror decision rests on the rows'
relative offsets and the L mark (a margin of a few features, reported).

All tolerances are `[ASSUMED]` (ours).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .register import FOOTPRINT_MM, _blobs, path_centroid, similarity_fit
from .types import FeatureMap, Image, Registration, Scale

#: scale search range (µm per pixel) when nothing gives the scale
SCALE_RANGE_UM = (1.5, 12.0)


@dataclass
class LayoutFit:
    """The outcome of `register_layout`."""
    registration: Optional[Registration]
    mirrored: bool                         # True: the registration is in the LEFT-RIGHT MIRRORED image's pixels
    n_matched: int                         # features within the tight tolerance of a blob
    n_features: int                        # features considered
    rms_um: Optional[float]
    runner_up: int                         # the best count of the other orientation / a different assignment
    matched_ids: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    scale: Optional[Scale] = None
    ambiguous: bool = False


def _feature_arrays(fm: FeatureMap, groups=None):
    feats = [f for f in fm.features if f.group != "angle" and (groups is None or f.group in groups)
             and f.group in ("line", "wall", "gap", "pillar", "pad", "pitch", "mark")]
    D = np.array([path_centroid(f) for f in feats], float)
    D[:, 1] = -D[:, 1]                                   # design y up → image y down
    size = []
    for f in feats:                                     # (kind, min minor mm, max major mm, length mm)
        if f.group in FOOTPRINT_MM:
            lo, hi = FOOTPRINT_MM[f.group]
            size.append(("disc", lo, hi * 1.3, 0.0))
        else:
            L = math.dist(f.paths_mm[0][0], f.paths_mm[0][-1]) if f.paths_mm else 0.0
            size.append(("mark" if f.group == "mark" else "bar", 0.0, 0.45 if f.group == "gap" else 0.3, L))
    return feats, D, size


def _compat_matrix(size, blobs, um: float) -> np.ndarray:
    k = um / 1000.0
    maj = np.array([b[2] for b in blobs]) * k
    mnr = np.array([b[3] for b in blobs]) * k
    out = np.zeros((len(size), len(blobs)), bool)
    for i, (kind, lo, hi, L) in enumerate(size):
        if kind == "disc":
            out[i] = (lo <= mnr) & (maj <= hi) & (maj / np.maximum(mnr, 1e-6) < 2.2)
        elif kind == "mark":
            out[i] = (0.4 <= maj) & (maj <= 1.2)
        else:
            out[i] = (0.8 * L <= maj) & (maj <= 1.45 * L + 0.05) & (mnr <= hi)
    return out


def _match(Q: np.ndarray, B: np.ndarray, comp: np.ndarray, tol: np.ndarray) -> list:
    """Greedy one-to-one (feature, blob) pairs: nearest compatible blob within each feature's tolerance."""
    d = np.linalg.norm(Q[:, None, :] - B[None, :, :], axis=2)
    d = np.where(comp, d, np.inf)
    pairs, used = [], set()
    for i in np.argsort(d.min(axis=1)):
        for j in np.argsort(d[i]):
            if not np.isfinite(d[i, j]) or d[i, j] > tol[i]:
                break
            if j in used:
                continue
            used.add(int(j))
            pairs.append((int(i), int(j)))
            break
    return pairs


def _refit(D, B, size, blobs, s, th, t, tol_px_fn, rounds: int = 3):
    """Least-squares re-fit on the one-to-one matches, a few rounds with a shrinking tolerance."""
    best = None
    for k in range(rounds):
        um = 1000.0 / s
        comp = _compat_matrix(size, blobs, um)
        c, sn = math.cos(math.radians(th)), math.sin(math.radians(th))
        Q = (s * np.array([[c, -sn], [sn, c]]) @ D.T).T + np.asarray(t)
        dist_from_mid = np.linalg.norm(Q - Q.mean(axis=0), axis=1)
        tol = tol_px_fn(um, k) + 0.02 * dist_from_mid
        pairs = _match(Q, B, comp, tol)
        if len(pairs) < 3:
            break
        Di = np.array([[D[i][0], -D[i][1]] for i, _ in pairs])        # back to design y-up for similarity_fit
        Ii = np.array([B[j] for _, j in pairs])
        s2, th2, t2, rms = similarity_fit(Di, Ii, True)
        s, th, t = s2, th2, t2
        best = (s, th, t, rms, pairs)
    return best


def _hough(D, size, blobs, B, scales_um, thetas, bin_px_fn):
    """Vote (scale, rotation, translation); returns hypotheses [(votes, s_px_per_mm, θ, (tx, ty))] best first."""
    hyps = []
    for um in scales_um:
        s = 1000.0 / um
        comp = _compat_matrix(size, blobs, um)
        ii, jj = np.nonzero(comp)
        if len(ii) < 3:
            continue
        b = bin_px_fn(um)
        for th in thetas:
            c, sn = math.cos(math.radians(th)), math.sin(math.radians(th))
            P = (s * np.array([[c, -sn], [sn, c]]) @ D.T).T
            diff = B[jj] - P[ii]
            kx = np.floor(diff[:, 0] / b).astype(np.int64)
            ky = np.floor(diff[:, 1] / b).astype(np.int64)
            kx -= kx.min()
            ky -= ky.min()
            ny = int(ky.max()) + 3
            nx = int(kx.max()) + 3
            if nx * ny > 4_000_000:
                continue
            h = np.bincount((kx + 1) * ny + (ky + 1), minlength=nx * ny).reshape(nx, ny).astype(np.float32)
            # 3 × 3 sum (a feature just across a bin edge still votes for the same peak)
            hs = sum(np.roll(np.roll(h, a, 0), c2, 1) for a in (-1, 0, 1) for c2 in (-1, 0, 1))
            k = int(np.argmax(hs))
            v = float(hs.flat[k])
            ax, ay = divmod(k, ny)
            sel = (np.abs(kx + 1 - ax) <= 1) & (np.abs(ky + 1 - ay) <= 1)
            t = diff[sel].mean(axis=0)
            hyps.append((v, s, float(th), (float(t[0]), float(t[1]))))
    hyps.sort(key=lambda h: -h[0])
    return hyps


def register_layout(img: Image, fm: FeatureMap, *, um_per_px: Optional[float] = None,
                    max_rotation_deg: float = 8.0, scale_range_um=SCALE_RANGE_UM, groups=None,
                    allow_mirror: bool = True, top_k: int = 12) -> LayoutFit:
    """Register a whole-coupon top view (or colour-map V image) to the feature map from the layout alone.
    `um_per_px` given: that scale is searched within ±6 % (a bar or metadata can be a few % off, the 2026-10-28
    review); else the scale is searched over `scale_range_um`.  Returns the best of the image and its left-right
    mirror (`mirrored`)."""
    feats, D, size = _feature_arrays(fm, groups)
    if len(feats) < 4:
        return LayoutFit(None, False, 0, len(feats), None, 0, notes=["too few features on the map for a layout fit"])
    step = 2
    results = []
    W = img.width
    base_blobs = [b for b in _blobs(img, step) if not b[6]]
    if len(base_blobs) < 4:
        return LayoutFit(None, False, 0, len(feats), None, 0, notes=["too few dark deposits found in the image"])
    if um_per_px is not None:
        scales = [um_per_px * f for f in np.arange(0.94, 1.0601, 0.02)]
    else:
        lo, hi = scale_range_um
        scales = list(lo * np.exp(np.arange(0, math.log(hi / lo) + 1e-9, 0.03)))
    thetas = np.arange(-max_rotation_deg, max_rotation_deg + 1e-9, 1.0)

    def tol_fn(um, k):
        return max([60.0, 40.0, 28.0][min(k, 2)] / um, 4.0)

    for mirror in ((False, True) if allow_mirror else (False,)):
        blobs = [((W - 1 - b[0]) if mirror else b[0],) + tuple(b[1:]) for b in base_blobs]
        B = np.array([(b[0], b[1]) for b in blobs], float)
        hyps = _hough(D, size, blobs, B, scales, thetas, lambda um: max(70.0 / um, 6.0))
        seen, fits = [], []
        for v, s, th, t in hyps[:top_k * 6]:
            if any(abs(s / s2 - 1) < 0.03 and abs(th - th2) < 2.5 and math.dist(t, t2) < 60 for s2, th2, t2 in seen):
                continue
            seen.append((s, th, t))
            fit = _refit(D, B, size, blobs, s, th, t, tol_fn)
            if fit is not None:
                fits.append((len(fit[4]), -fit[3], fit, v))
            if len(seen) >= top_k:
                break
        if fits:
            fits.sort(key=lambda r: (r[0], r[1]), reverse=True)
            results.append((mirror, fits[0], fits[1:] if len(fits) > 1 else []))
    if not results:
        return LayoutFit(None, False, 0, len(feats), None, 0,
                         notes=["no placement of the coupon's layout matched the dark deposits"])
    results.sort(key=lambda r: (r[1][0], r[1][1]), reverse=True)
    mirror, (n, _, fit, _), others = results[0]
    s, th, t, rms, pairs = fit
    runner = 0
    for r in results[1:]:
        runner = max(runner, r[1][0])
    for _, (n2, _, f2, _) in [(None, o) for o in others]:
        if abs(f2[1] - th) > 1.5 or abs(f2[0] / s - 1) > 0.03:
            runner = max(runner, n2)                        # a different placement in the same orientation
    um = 1000.0 / s
    matched = [feats[i].id for i, _ in pairs]
    ambiguous = (n - runner) < 3
    notes = [f"layout fit: {n} of {len(feats)} features on dark deposits (rms {rms * um:.1f} µm); the other "
             f"orientation / placement matched {runner}"]
    reg = Registration("top", s, th, (float(t[0]), float(t[1])), True, [], rms, fm,
                       Scale(um, "layout", f"the registration's least-squares fit to the design positions of {n} "
                                           f"features ({um:.4g} µm/px)", None),
                       f"layout: Hough vote + least squares on {n} features"
                       + (", left-right mirrored image" if mirror else ""))
    return LayoutFit(reg, mirror, n, len(feats), rms * um, runner, matched, notes, reg.scale, ambiguous)


__all__ = ["LayoutFit", "SCALE_RANGE_UM", "register_layout"]
