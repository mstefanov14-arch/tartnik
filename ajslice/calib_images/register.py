"""
ajslice.calib_images.register — overlay the coupon's feature map on an image, and find the features.

`register` fits a similarity transform (scale, rotation, translation; design y up → image y down) to 2–3 anchors the
user places (image point ↔ design point).  `refine_registration` snaps it to the dark features it predicts.
`auto_register` (top views, scale known) matches dark blobs to the design without anchors.  `detect_features` then
says which coupon feature is where in the image.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from ._img import clamp01, otsu, roi, smooth
from .types import Anchor, DesignFeature, Detected, FeatureMap, Image, Registration, Scale

#: printed footprint sizes (mm) the detector expects, per group, for a dark blob to be that feature on a TOP view —
#: from the 2026-10-28 NMC review (pillar footprints 160–215 µm, pads Ø 490–530 µm, lines 54–59 µm, walls 123–181 µm,
#: comb lines 103–109 µm), widened ×0.5–×2 [ASSUMED] (ours)
FOOTPRINT_MM = {"pillar": (0.06, 0.35), "pad": (0.25, 0.75), "pitch": (0.25, 0.75), "angle": (0.06, 0.5)}
WIDTH_MM = {"line": 0.06, "wall": 0.15, "gap": 0.105, "mark": 0.06, "joint": 0.06, "control": 0.06}


# --------------------------------------------------------------------------- #
# design points
# --------------------------------------------------------------------------- #
def path_centroid(f: DesignFeature) -> tuple:
    """Length-weighted centroid of a feature's layer-0 paths (lines, walls, the L mark, comb pairs); the reference
    point for round features."""
    if f.group in ("pillar", "pad", "pitch", "angle") or not f.paths_mm:
        return tuple(map(float, f.xy_mm))
    sx = sy = sl = 0.0
    for pl in f.paths_mm:
        for (x0, y0), (x1, y1) in zip(pl, pl[1:]):
            L = math.hypot(x1 - x0, y1 - y0)
            sx += L * (x0 + x1) / 2.0
            sy += L * (y0 + y1) / 2.0
            sl += L
    return (sx / sl, sy / sl) if sl > 0 else tuple(map(float, f.xy_mm))


def design_point(fm: Optional[FeatureMap], spec, view: str = "top") -> tuple:
    """A design point from an anchor spec: [x, y] (mm), "ID" (the feature's reference point), "ID:start" /
    "ID:end" (first / last vertex of its first path), "ID:centre", "M:corner", or on a side view "ID:base" →
    (x, 0) (z = 0 at the substrate)."""
    if isinstance(spec, (list, tuple)) and len(spec) == 2 and not isinstance(spec[0], str):
        return (float(spec[0]), float(spec[1]))
    if fm is None:
        raise ValueError(f"anchor {spec!r}: a feature id needs a feature map")
    s = str(spec).strip()
    fid, _, part = s.partition(":")
    f = fm.get(fid)
    part = part.strip().lower()
    if view == "side":
        x = float(f.xy_mm[0])
        if part in ("", "base", "centre", "center"):
            return (x, 0.0)
        raise ValueError(f"anchor {spec!r}: on a side view use 'ID' or 'ID:base' (z = 0)")
    if part in ("", "centre", "center", "mid"):
        return path_centroid(f) if f.group in ("line", "wall", "gap", "mark") else tuple(map(float, f.xy_mm))
    if part in ("start", "end") and f.paths_mm:
        pl = f.paths_mm[0]
        return tuple(map(float, pl[0] if part == "start" else pl[-1]))
    if part == "corner" and f.group == "mark":
        return tuple(map(float, f.xy_mm))
    if part.startswith("path") and f.paths_mm:      # "G75:path1:start" style is not needed; path index only
        i = int(part[4:] or 0)
        return path_centroid(DesignFeature(f.id, "line", 1, f.xy_mm, [f.paths_mm[i]]))
    raise ValueError(f"anchor {spec!r}: unknown point (use ID, ID:start, ID:end, ID:centre, M:corner)")


def _anchors(fm, anchors, view) -> list:
    out = []
    for a in anchors:
        if isinstance(a, Anchor):
            out.append(a)
        elif isinstance(a, dict):
            d = a.get("design")
            out.append(Anchor(tuple(map(float, a["img"])), design_point(fm, d, view), str(a.get("label") or d)))
        else:
            img_xy, d = a
            out.append(Anchor(tuple(map(float, img_xy)), design_point(fm, d, view), str(d)))
    return out


def similarity_fit(design: np.ndarray, image: np.ndarray, flip_y: bool = True) -> tuple:
    """Least-squares similarity (Umeyama, no extra reflection): image ≈ s R F design + t → (s, θ deg, t, rms)."""
    D = np.asarray(design, float).reshape(-1, 2).copy()
    I = np.asarray(image, float).reshape(-1, 2)
    if flip_y:
        D[:, 1] = -D[:, 1]
    md, mi = D.mean(axis=0), I.mean(axis=0)
    Dc, Ic = D - md, I - mi
    var = float((Dc ** 2).sum()) / len(D)
    if var < 1e-18:
        raise ValueError("registration: the anchors' design points coincide")
    C = Ic.T @ Dc / len(D)
    U, S, Vt = np.linalg.svd(C)
    sgn = np.sign(np.linalg.det(U @ Vt)) or 1.0
    E = np.diag([1.0, sgn])
    R = U @ E @ Vt
    s = float(np.trace(np.diag(S) @ E)) / var
    t = mi - s * R @ md
    th = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    pred = (s * (R @ D.T)).T + t
    rms = float(np.sqrt(np.mean(np.sum((pred - I) ** 2, axis=1))))
    return s, th, (float(t[0]), float(t[1])), rms


def register(img: Image, feature_map: FeatureMap, anchors: Sequence, *, view: str = "top", flip_y: bool = True,
             scale: Optional[Scale] = None) -> Registration:
    """Similarity transform from 2–3 (or more) anchors: [(img_xy, design_xy)], [Anchor] or [{"img", "design"}];
    design_xy is (x, y) mm on a top view, (x, z) mm on a side view, or a feature id ("P100") / "id:end" ("L1:start",
    "L1:end") resolved on the feature map.  With ONE anchor and a known `scale`, rotation 0 is assumed [ASSUMED].
    rms_px = the residual with ≥ 3 anchors.  Raises ValueError on degenerate anchors (coincident points)."""
    an = _anchors(feature_map, anchors, view)
    if not an:
        raise ValueError("registration: no anchors")
    if len(an) == 1:
        if scale is None:
            raise ValueError("registration: one anchor needs a known scale (bar / pitch / meta)")
        s = 1000.0 / scale.um_per_px
        d = np.array(an[0].design_xy, float)
        if flip_y:
            d[1] = -d[1]
        t = np.array(an[0].img_xy, float) - s * d
        return Registration(view, s, 0.0, (float(t[0]), float(t[1])), flip_y, an, None, feature_map, scale,
                            "1 anchor + the scale, rotation 0 [ASSUMED]")
    for i in range(len(an)):
        for j in range(i + 1, len(an)):
            if math.dist(an[i].img_xy, an[j].img_xy) < 3.0:
                raise ValueError("registration: two anchors are on the same image point")
    if view == "side":
        return _register_side(an, feature_map, flip_y, scale)
    s, th, t, rms = similarity_fit([a.design_xy for a in an], [a.img_xy for a in an], flip_y)
    reg = Registration(view, s, th, t, flip_y, an, rms if len(an) >= 3 else None, feature_map, None,
                       f"anchors ({len(an)})")
    reg.scale = Scale(reg.um_per_px, "registration", f"{len(an)} anchors, {reg.scale_px_per_mm:.2f} px/mm", None)
    if scale is not None:
        reg.method += f"; the given scale {scale.um_per_px:.4g} µm/px differs by " \
                      f"{100.0 * (reg.um_per_px / scale.um_per_px - 1.0):+.1f} %"
    return reg


def _register_side(an: list, fm, flip_y: bool, scale: Optional[Scale]) -> Registration:
    """Side view: anchors on bases (z = 0) of one row.  image x = s·x + tx; image y = ty + slope·(s·x) − s·z: the
    scale from the anchors' horizontal spacing (the row's yaw is not known: [ASSUMED] 0 — heights then carry the
    viewing-angle caveat), the substrate line's slope from their image y, "up" = image up (camera roll 0 [ASSUMED]).
    Anchors with z ≠ 0 enter the vertical fit (a known height)."""
    D = np.array([a.design_xy for a in an], float)
    I = np.array([a.img_xy for a in an], float)
    if np.ptp(D[:, 0]) < 1e-9:
        raise ValueError("registration (side view): the anchors need different design x (bases of two features)")
    A = np.vstack([D[:, 0], np.ones(len(D))]).T
    (s, tx), *_ = np.linalg.lstsq(A, I[:, 0], rcond=None)
    if s <= 0:
        raise ValueError("registration (side view): design x must increase to the right in the image")
    # y = ty + slope·s·x − s·z
    yz = I[:, 1] + (s if flip_y else -s) * D[:, 1]
    (k, ty), *_ = np.linalg.lstsq(np.vstack([s * D[:, 0], np.ones(len(D))]).T, yz, rcond=None)
    reg = Registration("side", float(s), 0.0, (float(tx), float(ty)), flip_y, an, None, fm, None,
                       f"side view: {len(an)} base anchors (x scale from their spacing; yaw / tilt not known)",
                       base_slope=float(k))
    pred = reg.to_image(D)
    if len(an) >= 3:
        reg.rms_px = float(np.sqrt(np.mean(np.sum((pred - I) ** 2, axis=1))))
    reg.scale = Scale(reg.um_per_px, "registration", f"side view: {len(an)} bases, {s:.2f} px/mm along x", None)
    if scale is not None:
        reg.method += f"; the given scale {scale.um_per_px:.4g} µm/px differs by " \
                      f"{100.0 * (reg.um_per_px / scale.um_per_px - 1.0):+.1f} %"
    return reg


# --------------------------------------------------------------------------- #
# feature footprints and detection
# --------------------------------------------------------------------------- #
_CACHE: dict = {}


def _smoothed(img: Image, sigma: float = 2.5) -> np.ndarray:
    key = (id(img), img.sha256, sigma)
    if key not in _CACHE:
        if len(_CACHE) > 4:
            _CACHE.clear()
        _CACHE[key] = smooth(img.gray(), sigma)
    return _CACHE[key]


def predicted_box_px(reg: Registration, f: DesignFeature, pad_mm: float = 0.0) -> tuple:
    """The feature's predicted bounding box in the image (px), padded."""
    if reg.view == "side":
        x = f.xy_mm[0]
        h = (f.n_layers * (reg.feature_map.layer_height_um or 2.0) / 1000.0 * 2.5) if reg.feature_map else 0.4
        dx = abs(f.lean_dx_mm) * f.n_layers
        pts = reg.to_image(np.array([[x - pad_mm, 0.0], [x + dx + pad_mm, 0.0], [x - pad_mm, h + pad_mm],
                                     [x + dx + pad_mm, h + pad_mm]]))
    else:
        x0, y0, x1, y1 = f.bbox_mm(pad_mm)
        pts = reg.to_image(np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]]))
    return (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max()))


def _footprint_mask(reg: Registration, f: DesignFeature, shape, r0, c0, pad_mm: float) -> np.ndarray:
    """A boolean mask (ROI-sized) of where the feature is predicted (paths buffered / discs)."""
    from skimage.draw import disk, polygon
    m = np.zeros(shape, bool)
    s = reg.scale_px_per_mm
    if f.group in ("pillar", "pad", "pitch", "angle") or not f.paths_mm:
        lo, hi = FOOTPRINT_MM.get(f.group, (0.05, 0.3))
        r = max((f.radius_mm or 0.0) + pad_mm, (lo + hi) / 4.0) * s
        c = reg.to_image(np.array(f.xy_mm, float))
        rr, cc = disk((c[1] - r0, c[0] - c0), r, shape=shape)
        m[rr, cc] = True
        return m
    from shapely.geometry import LineString
    w = WIDTH_MM.get(f.group, 0.08) / 2.0 + pad_mm
    for pl in f.paths_mm:
        if len(pl) < 2:
            continue
        poly = LineString(pl).buffer(w, cap_style="flat" if f.group != "mark" else "square")
        xy = reg.to_image(np.asarray(poly.exterior.coords))
        rr, cc = polygon(xy[:, 1] - r0, xy[:, 0] - c0, shape=shape)
        m[rr, cc] = True
    return m


def _local_norm(sub: np.ndarray) -> np.ndarray:
    """Brightness relative to the local background (a wide Gaussian of the ROI): removes the colour-bar gradient of
    a height-map screenshot (deep blue reads as dark as a deposit in grey) while a deposit stays well below 1."""
    bg = smooth(sub, max(20.0, 0.35 * min(sub.shape)))
    return (sub / np.maximum(bg, 1e-3)).astype(np.float32)


def _locate(img: Image, reg: Registration, f: DesignFeature, search_um: float, dark: bool = True,
            local_norm: bool = False) -> Optional[dict]:
    """The dark component that best matches a predicted feature: {centre, bbox, overlap, offset_px, contrast}.
    local_norm: threshold the brightness relative to the local background (height-map screenshots)."""
    from scipy import ndimage as ndi
    g = _smoothed(img)
    pad_mm = search_um / 1000.0
    bx = predicted_box_px(reg, f, pad_mm + 0.05)
    r0, r1, c0, c1 = roi(g.shape, *bx)
    if r1 - r0 < 4 or c1 - c0 < 4:
        return None
    sub = g[r0:r1, c0:c1]
    if local_norm:
        sub = _local_norm(sub)
    if not dark:
        sub = (sub.max() if local_norm else 1.0) - sub
    th = otsu(sub)
    if not np.isfinite(th):
        return None
    mask = sub < th
    lo_med, hi_med = float(np.median(sub[mask])) if mask.any() else th, float(np.median(sub[~mask])) if (~mask).any() else th
    contrast = (hi_med - lo_med) / max(hi_med, 1e-6)
    mask = ndi.binary_opening(mask, iterations=2)
    lab, n = ndi.label(mask)
    if n == 0:
        return None
    fp = _footprint_mask(reg, f, sub.shape, r0, c0, 0.0)
    best, bscore = None, 0.0
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        comp = lab[sl] == i
        area = int(comp.sum())
        if area < 12:
            continue
        ov = int((comp & fp[sl]).sum())
        if ov == 0:
            continue
        score = ov / float(area + fp.sum() - ov)        # IoU: a speck inside the footprint scores ~0
        if score > bscore:
            best, bscore = (i, sl, comp, area, ov), score
    if best is None:
        return None
    i, sl, comp, area, ov = best
    # a feature merged with a neighbour (comb pairs): keep only the part within the padded footprint
    fpp = _footprint_mask(reg, f, sub.shape, r0, c0, pad_mm)
    full = lab == i
    use = full & fpp
    if use.sum() < 0.5 * full.sum():
        full = use
    ys, xs = np.nonzero(full)
    cy, cx = ys.mean() + r0, xs.mean() + c0
    # a screenshot's black frame is an edge too: does the component touch near-black pixels?
    ring = ndi.binary_dilation(full, iterations=3) & ~full
    frame = img.pixels[r0:r1, c0:c1].max(axis=2) < 18
    touches_frame = bool((ring & frame).sum() > 3)
    pred = np.asarray(reg.to_image(np.array(path_centroid(f) if reg.view == "top" else (f.xy_mm[0], 0.0))))
    iou = ov / float(area + fp.sum() - ov)
    return {"centre": (float(cx), float(cy)), "bbox": (float(xs.min() + c0), float(ys.min() + r0),
                                                       float(xs.max() + c0), float(ys.max() + r0)),
            "overlap": float(bscore), "iou": float(iou), "offset_px": float(math.dist((cx, cy), pred)),
            "contrast": float(contrast), "area_px": int(full.sum()), "touches_edge": bool(
                touches_frame or xs.min() + c0 <= 1 or ys.min() + r0 <= 1 or xs.max() + c0 >= img.width - 2 or
                ys.max() + r0 >= img.height - 2)}


def in_frame(img: Image, reg: Registration, f: DesignFeature, margin_px: float = 0.0) -> bool:
    x0, y0, x1, y1 = predicted_box_px(reg, f)
    return x0 >= -margin_px and y0 >= -margin_px and x1 <= img.width + margin_px and y1 <= img.height + margin_px


_PARTIAL_OK = ("line", "wall", "gap", "joint", "control")


def visible(img: Image, reg: Registration, f: DesignFeature) -> bool:
    """Can this image measure the feature?  Traces and comb pairs: their predicted middle is in the frame (a
    partial view gives widths); discs, pads, columns, the mark: the whole predicted box within the frame + 10 %."""
    if f.group in _PARTIAL_OK and reg.view == "top":
        c = reg.to_image(np.asarray(path_centroid(f), float))
        return 0 <= c[0] < img.width and 0 <= c[1] < img.height
    return in_frame(img, reg, f, margin_px=0.1 * max(img.width, img.height))


_SHAPE = {"line": "trace", "wall": "trace", "gap": "pair", "pillar": "disc", "pad": "disc", "pitch": "disc",
          "angle": "column", "mark": "mark", "joint": "trace", "control": "pair"}


def detect_features(img: Image, reg: Registration, *, search_um: float = 120.0) -> list:
    """Which coupon feature is where: for every feature on the map, its predicted position, whether it is in the
    frame, and the dark blob / trace found there (Detected.confidence: found near the prediction with the expected
    shape).  Features predicted outside the frame come back with in_frame False."""
    out = []
    fm = reg.feature_map
    if fm is None:
        return out
    for f in fm.features:
        box = predicted_box_px(reg, f)
        ok = in_frame(img, reg, f, margin_px=0.25 * max(box[2] - box[0], box[3] - box[1]))
        pc = reg.to_image(np.array(path_centroid(f) if reg.view == "top" else (f.xy_mm[0], 0.0)))
        clip = (max(0.0, box[0]), max(0.0, box[1]), min(img.width - 1.0, box[2]), min(img.height - 1.0, box[3]))
        if not ok:
            out.append(Detected(f.id, f.group, (float(pc[0]), float(pc[1])), clip, 0.0, _SHAPE.get(f.group, ""),
                                None, False, "predicted outside the frame"))
            continue
        if reg.view != "top":
            out.append(Detected(f.id, f.group, (float(pc[0]), float(pc[1])), clip, 0.5, _SHAPE.get(f.group, ""),
                                None, True, f"{reg.view} view: located by the registration (base at z = 0)"))
            continue
        loc = _locate(img, reg, f, search_um)
        if loc is None:
            out.append(Detected(f.id, f.group, (float(pc[0]), float(pc[1])), clip, 0.0, _SHAPE.get(f.group, ""),
                                None, True, "nothing dark found where predicted"))
            continue
        off_um = loc["offset_px"] * reg.um_per_px
        conf = clamp01(0.45 * clamp01(loc["iou"] / 0.5) + 0.35 * clamp01(loc["contrast"] / 0.35)
                       + 0.2 * clamp01(1.0 - off_um / max(search_um, 1.0)))
        note = "touches the image edge (partly out of frame)" if loc["touches_edge"] else ""
        out.append(Detected(f.id, f.group, loc["centre"], loc["bbox"], conf, _SHAPE.get(f.group, ""), off_um, True,
                            note))
    return out


def refine_registration(img: Image, reg: Registration, *, feature_ids: Optional[Sequence[str]] = None,
                        search_um: float = 150.0, min_confidence: float = 0.45, keep_scale: bool = False) -> Registration:
    """Snap the registration to the features: find each predicted feature's dark centroid within `search_um` and
    re-fit the similarity to those correspondences (≥ 2 found).  Returns a new Registration (method notes it).
    Angle columns and features touching the image edge are not used (their centroids move with lean / cropping).
    keep_scale: keep the scale, re-fit rotation + translation only (e.g. a measured pitch scale)."""
    if reg.view != "top" or reg.feature_map is None:
        return reg
    fm = reg.feature_map
    ids = set(feature_ids) if feature_ids else None
    cur = reg
    for _ in range(3):
        D, I, used = [], [], []
        for d in detect_features(img, cur, search_um=search_um):
            if ids is not None and d.feature_id not in ids:
                continue
            if not d.in_frame or d.confidence < min_confidence or d.group in ("angle",) or "edge" in d.note:
                continue
            D.append(path_centroid(fm.get(d.feature_id)))
            I.append(d.centre_px)
            used.append(d.feature_id)
        if len(D) < (1 if keep_scale else 2):
            break
        if keep_scale or len(D) == 1:
            s = cur.scale_px_per_mm
            Dm = np.asarray(D, float).copy()
            if cur.flip_y:
                Dm[:, 1] = -Dm[:, 1]
            if len(D) >= 2:
                _, th, _, _ = similarity_fit(D, I, cur.flip_y)
            else:
                th = cur.rotation_deg
            c, sn = math.cos(math.radians(th)), math.sin(math.radians(th))
            R = np.array([[c, -sn], [sn, c]]) * s
            t = np.mean(np.asarray(I) - (R @ Dm.T).T, axis=0)
            rms = float(np.sqrt(np.mean(np.sum(((R @ Dm.T).T + t - np.asarray(I)) ** 2, axis=1))))
            new = Registration("top", s, th, (float(t[0]), float(t[1])), cur.flip_y, reg.anchors, rms, fm, reg.scale,
                               reg.method + f"; refined on {len(D)} features (scale kept): {', '.join(used)}",
                               reg.tilt_deg)
        else:
            s, th, t, rms = similarity_fit(D, I, cur.flip_y)
            new = Registration("top", s, th, t, cur.flip_y, reg.anchors, rms, fm, None,
                               reg.method + f"; refined on {len(D)} features: {', '.join(used)}", reg.tilt_deg)
            new.scale = Scale(new.um_per_px, "registration", f"refined on {len(D)} feature centroids", None)
        if math.dist(new.translation_px, cur.translation_px) < 0.3 and abs(new.scale_px_per_mm / cur.scale_px_per_mm - 1) < 1e-4:
            cur = new
            break
        cur = new
    return cur


def _blobs(img: Image, step: int = 4) -> list:
    """Dark blobs of a downsampled image: [(cx, cy, major px, minor px, angle deg, area px)] in full-res px."""
    from scipy import ndimage as ndi
    from skimage.measure import regionprops
    g = _smoothed(img)[::step, ::step]
    valid = g > 0.02                                    # a black screenshot frame is not a feature
    if not valid.any():
        return []
    # deposits are near-black on the steel: darker than half the substrate's median brightness (an Otsu split fails
    # when the deposits are a small part of the frame) [ASSUMED]
    med = float(np.median(g[valid]))
    m = valid & (g < 0.5 * med)
    m = ndi.binary_opening(m, iterations=1)
    lab, n = ndi.label(m)
    out = []
    for rp in regionprops(lab):
        if rp.area < 6:
            continue
        cy, cx = rp.centroid
        out.append((cx * step, cy * step, rp.axis_major_length * step, rp.axis_minor_length * step,
                    math.degrees(rp.orientation), rp.area * step * step,
                    bool(rp.bbox[0] == 0 or rp.bbox[1] == 0 or rp.bbox[2] >= g.shape[0] or rp.bbox[3] >= g.shape[1])))
    return out


def _compatible(f: DesignFeature, blob, um_per_px: float) -> bool:
    cx, cy, maj, mnr, ang, area, edge = blob
    maj_mm, mnr_mm = maj * um_per_px / 1000.0, mnr * um_per_px / 1000.0
    if f.group in FOOTPRINT_MM:
        lo, hi = FOOTPRINT_MM[f.group]
        return lo <= mnr_mm and maj_mm <= hi * 1.3 and maj_mm / max(mnr_mm, 1e-6) < 2.2
    if f.group in ("line", "wall"):
        L = math.dist(f.paths_mm[0][0], f.paths_mm[0][-1]) if f.paths_mm else 0.0
        return 0.8 * L <= maj_mm <= 1.45 * L + 0.05 and mnr_mm <= 0.3
    if f.group == "gap":
        L = math.dist(f.paths_mm[0][0], f.paths_mm[0][-1]) if f.paths_mm else 0.0
        return 0.8 * L <= maj_mm <= 1.45 * L + 0.05 and mnr_mm <= 0.45
    if f.group == "mark":
        return 0.4 <= maj_mm <= 1.2
    return False


def auto_register(img: Image, feature_map: FeatureMap, scale: Scale, *, groups: Optional[Sequence[str]] = None,
                  max_rotation_deg: float = 8.0, min_features: int = 3) -> Optional[Registration]:
    """Without anchors, on a TOP view with a known scale: match dark blobs to the design's features (rotation within
    ±max_rotation_deg, y flipped) and keep the transform the most features agree with.  None when fewer than
    `min_features` (3) match, or when another assignment of features matches as many (a periodic row seen in part) —
    then the user places anchors."""
    step = 4 if scale.um_per_px < 2.0 else (2 if scale.um_per_px < 4.0 else 1)   # thin lines survive at low mag
    blobs = [b for b in _blobs(img, step) if not b[6]]
    # a gap-comb pair seen as two separate lines: add the pair as one blob (centroid between them)
    extra = []
    for i in range(len(blobs)):
        for j in range(i + 1, len(blobs)):
            a, b = blobs[i], blobs[j]
            if min(a[2], b[2]) < 3 * max(a[3], b[3]) or abs(a[2] - b[2]) > 0.25 * max(a[2], b[2]):
                continue
            if abs(((a[4] - b[4]) + 90) % 180 - 90) > 8:
                continue
            d_um = math.dist(a[:2], b[:2]) * scale.um_per_px
            if d_um < 250.0:
                extra.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, max(a[2], b[2]), a[3] + b[3] + d_um / scale.um_per_px,
                              a[4], a[5] + b[5], False))
    blobs = blobs + extra
    feats = [f for f in feature_map.features if (groups is None or f.group in groups) and f.group != "angle"]
    if len(blobs) < 2 or not feats:
        return None
    s = 1000.0 / scale.um_per_px
    D = np.array([path_centroid(f) for f in feats], float)
    D[:, 1] = -D[:, 1]
    B = np.array([(b[0], b[1]) for b in blobs], float)
    comp = np.array([[_compatible(f, b, scale.um_per_px) for b in blobs] for f in feats])
    tol = max(40.0 / scale.um_per_px, 12.0)
    best = None
    runner_up = -1.0                                   # the best score of a DIFFERENT feature assignment
    for th in np.arange(-max_rotation_deg, max_rotation_deg + 1e-9, 1.0):
        c, sn = math.cos(math.radians(th)), math.sin(math.radians(th))
        R = np.array([[c, -sn], [sn, c]]) * s
        P = D @ R.T                                     # predicted positions before translation
        for i, j in zip(*np.nonzero(comp)):
            t = B[j] - P[i]
            Q = P + t
            d = np.linalg.norm(Q[:, None, :] - B[None, :, :], axis=2)
            ok = (d < tol + 0.04 * np.linalg.norm(Q - Q[i], axis=1)[:, None]) & comp
            # one blob per feature, one feature per blob
            pairs, usedb = [], set()
            for fi in np.argsort(d.min(axis=1)):
                js = [jj for jj in np.argsort(d[fi]) if ok[fi, jj] and jj not in usedb]
                if js:
                    usedb.add(js[0])
                    pairs.append((fi, js[0]))
            score = len(pairs) - 0.001 * sum(d[a, b] for a, b in pairs)
            if best is None or score > best[0]:
                if best is not None and {feats[a].id for a, _ in best[3]} != {feats[a].id for a, _ in pairs}:
                    runner_up = max(runner_up, best[0])
                best = (score, th, t, pairs)
            elif {feats[a].id for a, _ in best[3]} != {feats[a].id for a, _ in pairs}:
                runner_up = max(runner_up, score)
    # accept only an unambiguous match of ≥ 3 features (a periodic row seen in part matches several ways)
    if best is None or len(best[3]) < min_features or best[0] - runner_up < 0.999:
        return None
    _, th, t, pairs = best
    Dd = np.array([path_centroid(feats[a]) for a, _ in pairs])
    Ii = np.array([B[b] for _, b in pairs])
    s2, th2, t2, rms = similarity_fit(Dd, Ii, True)
    if abs(s2 / s - 1.0) > 0.15:                       # the fit disagrees with the given scale: keep the scale
        s2, th2, t2 = s, th, (float(t[0]), float(t[1]))
    reg = Registration("top", s2, th2, t2, True, [], rms, feature_map, scale,
                       f"auto: blob match ({len(pairs)} features: {', '.join(feats[a].id for a, _ in pairs)})")
    return reg


__all__ = ["auto_register", "design_point", "detect_features", "in_frame", "path_centroid", "predicted_box_px",
           "refine_registration", "register", "similarity_fit", "visible"]
