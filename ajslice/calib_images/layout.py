"""
ajslice.calib_images.layout — registration of a WHOLE-coupon image from the coupon's own layout (v1.2).

With one image of the whole coupon there is no scale bar to click and, often, no metadata: the printed features
themselves carry the scale.  `register_layout` finds the dark deposits (blobs), then votes for the similarity
(scale, rotation, translation) that places the most coupon features on blobs of a compatible shape, in the image as
it is and in its left-right mirror.  A Hough vote per (scale, rotation) keeps it fast (no pair loops); the best
hypotheses are re-fitted by least squares on one-to-one matches, and the orientation with the most features within a
tight tolerance wins.  Nothing here guesses silently: the result carries the runner-up's count, so the caller can say
"ambiguous".  The rows of the coupon are near-mirror-symmetric point sets, so the mirror decision rests on the rows'
relative offsets and the L mark (a margin of a few features, reported).

All tolerances are `[ASSUMED]` (ours).

Prints that are not coupons (`overlay.plan_map`: a `.lsp` the program wrote, or a plan) bring two more groups:
"column" (a drop column; vertical → a disc at its base, leaning → a streak that starts at its base and runs along the
lean, as long as the layers that printed) and "path" (a deposited path: a footprint about its centre line).  A column's
reference point is its BASE: an elongated deposit offers both of its ends (each moved in by half its width) as the
base, so a print that ran fewer layers than designed still registers on its bases.  A caller may pass its own deposits
(`blobs`, e.g. found against the local background).  Without these groups and without `blobs` nothing changes.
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
#: groups of a print's design that are not coupon rows (`overlay.plan_map`)
PLAN_GROUPS = ("column", "path")
#: a plan feature's printed footprint, as multiples of the design's line width: its narrowest (a faint drop or trace may
#: print narrower than one line) and the most it may spread beyond its drawn geometry on each side (a tall pillar's foot
#: disc) [ASSUMED] (ours: the 2026-10-28 coupon's pillar footprints were 2.9-3.8 line widths, a 2026-12-07 foot disc
#: about 4.3; both ends left wide)
PLAN_FOOTPRINT_LW = (0.5, 8.0)
#: a plan feature's deposit may be longer than drawn by this share (scale error, overspray) [ASSUMED]
PLAN_LENGTH_SLACK = 1.15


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
    # (feature id, index of the matched deposit in the deposit list searched — the caller's `blobs` when given)
    matched_blobs: list = field(default_factory=list)


def _feature_arrays(fm: FeatureMap, groups=None):
    feats = [f for f in fm.features if f.group != "angle" and (groups is None or f.group in groups)
             and f.group in ("line", "wall", "gap", "pillar", "pad", "pitch", "mark") + PLAN_GROUPS]
    D = np.array([_ref_point(f) for f in feats], float).reshape(-1, 2)
    D[:, 1] = -D[:, 1]                                   # design y up → image y down
    size = []
    for f in feats:                                     # (kind, min minor mm, max major mm, length mm)
        if f.group in PLAN_GROUPS:
            size.append(_plan_size(f, fm))
        elif f.group in FOOTPRINT_MM:
            lo, hi = FOOTPRINT_MM[f.group]
            size.append(("disc", lo, hi * 1.3, 0.0))
        else:
            L = math.dist(f.paths_mm[0][0], f.paths_mm[0][-1]) if f.paths_mm else 0.0
            size.append(("mark" if f.group == "mark" else "bar", 0.0, 0.45 if f.group == "gap" else 0.3, L))
    return feats, D, size


def _ref_point(f) -> tuple:
    """The design point a feature registers on: a plan column's base, else `path_centroid`."""
    if f.group == "column":
        return tuple(map(float, f.xy_mm))
    return path_centroid(f)


def column_travel_mm(f) -> float:
    """How far a plan column's centre travels from its first layer to its last (mm; 0 = vertical)."""
    if f.paths_mm and len(f.paths_mm[0]) >= 2:
        return float(math.dist(f.paths_mm[0][0], f.paths_mm[0][-1]))
    return abs(float(f.lean_dx_mm or 0.0)) * max(0, int(f.n_layers) - 1)


def path_extent_mm(f) -> tuple:
    """(length along, width across) of a plan path's centre lines in their principal axes, mm."""
    pts = np.array([p for pl in f.paths_mm for p in pl], float).reshape(-1, 2)
    if len(pts) < 2:
        return (0.0, 0.0)
    c = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    t = c @ vt[0]
    v = c @ vt[1] if vt.shape[0] > 1 else np.zeros(len(c))
    return (float(np.ptp(t)), float(np.ptp(v)))


def _plan_size(f, fm) -> tuple:
    """(kind, min minor mm, max minor mm, min major mm, max major mm) of a plan feature's printed footprint."""
    lw = float(fm.line_width_um or 55.0) / 1000.0      # a map without a line width: preset 300's line [ASSUMED]
    lo, spread = PLAN_FOOTPRINT_LW[0] * lw, PLAN_FOOTPRINT_LW[1] * lw
    if f.group == "column":
        d = 2.0 * float(f.radius_mm or 0.0) + spread
        travel = column_travel_mm(f)
        if travel < lo:
            return ("pdisc", lo, d * PLAN_LENGTH_SLACK, lo, d * PLAN_LENGTH_SLACK)
        return ("streak", lo, d * PLAN_LENGTH_SLACK, lo, (travel + d) * PLAN_LENGTH_SLACK)
    L, W = path_extent_mm(f)
    return ("region", lo, (W + spread) * PLAN_LENGTH_SLACK + lo, max(lo, 0.6 * L),
            (L + spread) * PLAN_LENGTH_SLACK + lo)


def _compat_matrix(size, blobs, um: float, ends: Optional[np.ndarray] = None) -> np.ndarray:
    """Which feature may sit on which deposit.  `ends` (one bool per entry of `blobs`): the entry is a deposit's end
    offered as a column's base (only a leaning column may sit there), else its centre (every other feature)."""
    k = um / 1000.0
    maj = np.array([b[2] for b in blobs]) * k
    mnr = np.array([b[3] for b in blobs]) * k
    out = np.zeros((len(size), len(blobs)), bool)
    for i, sz in enumerate(size):
        kind = sz[0]
        if kind in ("pdisc", "streak", "region"):
            _, mlo, mhi, jlo, jhi = sz
            out[i] = (mlo <= mnr) & (mnr <= mhi) & (jlo <= maj) & (maj <= jhi)
            if kind == "pdisc":
                out[i] &= maj / np.maximum(mnr, 1e-6) < 2.2
        else:
            _, lo, hi, L = sz
            if kind == "disc":
                out[i] = (lo <= mnr) & (maj <= hi) & (maj / np.maximum(mnr, 1e-6) < 2.2)
            elif kind == "mark":
                out[i] = (0.4 <= maj) & (maj <= 1.2)
            else:
                out[i] = (0.8 * L <= maj) & (maj <= 1.45 * L + 0.05) & (mnr <= hi)
        if ends is not None:
            out[i] &= ends if kind == "streak" else ~ends
    return out


def _candidates(blobs: list, size: list) -> tuple:
    """The points the features may sit on: every deposit's centre, and — when a leaning plan column is on the map —
    both ends of every deposit, each moved in by half its width (where a streak's base is).  Returns (points N × 2,
    owner index per point, ends flags, the deposits repeated per point).  Without a leaning column: the centres only
    (exactly the deposits as before)."""
    C = np.array([(b[0], b[1]) for b in blobs], float).reshape(-1, 2)
    if not any(sz[0] == "streak" for sz in size):
        return C, None, None, blobs
    pts, own, ends, rep = [tuple(p) for p in C], list(range(len(blobs))), [False] * len(blobs), list(blobs)
    for j, b in enumerate(blobs):
        for e in _blob_ends(b):
            pts.append(e)
            own.append(j)
            ends.append(True)
            rep.append(b)
    return np.asarray(pts, float), np.asarray(own, int), np.asarray(ends, bool), rep


def _blob_ends(b) -> list:
    """A deposit's two ends along its long axis, each moved in by half its width: the deposit's own ends when it gives
    them (entry 7), else from its moments (orientation = the angle of the long axis from the image rows' axis)."""
    if len(b) > 7 and b[7]:
        return [tuple(map(float, e)) for e in b[7]]
    th = math.radians(b[4])
    u = (math.sin(th), math.cos(th))
    h = max(0.0, (b[2] - b[3]) / 2.0)
    return [(b[0] + u[0] * h, b[1] + u[1] * h), (b[0] - u[0] * h, b[1] - u[1] * h)]


def _match(Q: np.ndarray, B: np.ndarray, comp: np.ndarray, tol: np.ndarray, owner=None) -> list:
    """Greedy one-to-one (feature, blob) pairs: nearest compatible blob within each feature's tolerance.  `owner`:
    the deposit each point of B belongs to (two points of one deposit are never both used)."""
    d = np.linalg.norm(Q[:, None, :] - B[None, :, :], axis=2)
    d = np.where(comp, d, np.inf)
    pairs, used = [], set()
    for i in np.argsort(d.min(axis=1)):
        for j in np.argsort(d[i]):
            if not np.isfinite(d[i, j]) or d[i, j] > tol[i]:
                break
            o = int(j) if owner is None else int(owner[j])
            if o in used:
                continue
            used.add(o)
            pairs.append((int(i), int(j)))
            break
    return pairs


def _refit(D, B, size, blobs, s, th, t, tol_px_fn, rounds: int = 3, ends=None, owner=None):
    """Least-squares re-fit on the one-to-one matches, a few rounds with a shrinking tolerance."""
    best = None
    for k in range(rounds):
        um = 1000.0 / s
        comp = _compat_matrix(size, blobs, um, ends)
        c, sn = math.cos(math.radians(th)), math.sin(math.radians(th))
        Q = (s * np.array([[c, -sn], [sn, c]]) @ D.T).T + np.asarray(t)
        dist_from_mid = np.linalg.norm(Q - Q.mean(axis=0), axis=1)
        tol = tol_px_fn(um, k) + 0.02 * dist_from_mid
        pairs = _match(Q, B, comp, tol, owner)
        if len(pairs) < 3:
            break
        Di = np.array([[D[i][0], -D[i][1]] for i, _ in pairs])        # back to design y-up for similarity_fit
        Ii = np.array([B[j] for _, j in pairs])
        s2, th2, t2, rms = similarity_fit(Di, Ii, True)
        s, th, t = s2, th2, t2
        best = (s, th, t, rms, pairs)
    return best


def _hough(D, size, blobs, B, scales_um, thetas, bin_px_fn, ends=None):
    """Vote (scale, rotation, translation); returns hypotheses [(votes, s_px_per_mm, θ, (tx, ty))] best first.
    `ends` (a deposit's two ends offered as a column's base): each end votes one half, so a deposit gives a feature at
    most one vote (a short deposit's two ends fall in one peak)."""
    hyps = []
    for um in scales_um:
        s = 1000.0 / um
        comp = _compat_matrix(size, blobs, um, ends)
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
            wts = None if ends is None else np.where(ends[jj], 0.5, 1.0)
            h = np.bincount((kx + 1) * ny + (ky + 1), weights=wts, minlength=nx * ny).reshape(nx, ny).astype(np.float32)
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
                    allow_mirror: bool = True, top_k: int = 12, blobs: Optional[list] = None) -> LayoutFit:
    """Register a whole-coupon top view (or colour-map V image) to the feature map from the layout alone.
    `um_per_px` given: that scale is searched within ±6 % (a bar or metadata can be a few % off, the 2026-10-28
    review); else the scale is searched over `scale_range_um`.  Returns the best of the image and its left-right
    mirror (`mirrored`).  `blobs`: the deposits to match, [(cx, cy, major px, minor px, angle deg, area px, touches the
    edge[, (end, end)])] (default: the image's dark blobs, those touching the edge left out); `matched_blobs` indexes
    this list."""
    feats, D, size = _feature_arrays(fm, groups)
    if len(feats) < 4:
        return LayoutFit(None, False, 0, len(feats), None, 0, notes=["too few features on the map for a layout fit"])
    step = 2
    results = []
    W = img.width
    base_blobs = [b for b in _blobs(img, step) if not b[6]] if blobs is None else list(blobs)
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

    owners = {}
    for mirror in ((False, True) if allow_mirror else (False,)):
        blobs_m = [_mirrored_blob(b, W) if mirror else b for b in base_blobs]
        B, owner, ends, cand = _candidates(blobs_m, size)
        owners[mirror] = owner
        hyps = _hough(D, size, cand, B, scales, thetas, lambda um: max(70.0 / um, 6.0), ends)
        seen, fits = [], []
        for v, s, th, t in hyps[:top_k * 6]:
            if any(abs(s / s2 - 1) < 0.03 and abs(th - th2) < 2.5 and math.dist(t, t2) < 60 for s2, th2, t2 in seen):
                continue
            seen.append((s, th, t))
            fit = _refit(D, B, size, cand, s, th, t, tol_fn, ends=ends, owner=owner)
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
    own = owners.get(mirror)
    mb = [(feats[i].id, int(j if own is None else own[j])) for i, j in pairs]
    return LayoutFit(reg, mirror, n, len(feats), rms * um, runner, matched, notes, reg.scale, ambiguous, mb)


def _mirrored_blob(b, W: int) -> tuple:
    """A deposit in the left-right mirrored image (its long axis and its ends mirrored too)."""
    out = (W - 1 - b[0], b[1], b[2], b[3], -b[4]) + tuple(b[5:7])
    if len(b) > 7:
        out += (tuple((W - 1 - e[0], e[1]) for e in b[7]) if b[7] else b[7],) + tuple(b[8:])
    return out


__all__ = ["LayoutFit", "PLAN_GROUPS", "SCALE_RANGE_UM", "column_travel_mm", "path_extent_mm", "register_layout"]
