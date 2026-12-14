"""
ajslice.calib_images.synth — SYNTHETIC test images with known geometry (never data): dark traces / discs / gap pairs
on a textured bright substrate, blurred, with noise and a pink scale bar; a side view of columns with their
reflection; a Keyence-style height-map screenshot (black frame, colour bar, semi-transparent colours over a grey
texture).  `python -m ajslice.calib_images.synth OUT_DIR` writes the committed fixtures (SYNTH_*.png + MANIFEST.json).
"""
from __future__ import annotations

import colorsys
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Optional

import numpy as np

from .types import DesignFeature, FeatureMap

SUB, INK = 0.62, 0.08            # substrate and deposit brightness (0–1) (synthetic)
BAR_RGB = (255, 150, 200)        # the Keyence VHX scale-bar pink


def _texture(shape, rng, amp=0.07, grain=1.2) -> np.ndarray:
    from scipy import ndimage as ndi
    t = ndi.gaussian_filter(rng.standard_normal(shape), grain)
    return (t / (t.std() + 1e-9) * amp).astype(np.float32)


def _supersample_mask(shape, fn, ss: int = 4) -> np.ndarray:
    """Coverage 0–1 of `fn(X, Y) -> bool` (px coordinates, pixel centres at integers), supersampled."""
    H, W = shape
    acc = np.zeros(shape, np.float32)
    for i in range(ss):
        for j in range(ss):
            y = np.arange(H)[:, None] + (i + 0.5) / ss - 0.5
            x = np.arange(W)[None, :] + (j + 0.5) / ss - 0.5
            acc += fn(np.broadcast_to(x, shape), np.broadcast_to(y, shape))
    return acc / (ss * ss)


def _finish(cov: np.ndarray, rng, blur_px: float, noise: float, bar_px: Optional[float], rgb: bool = True):
    from scipy import ndimage as ndi
    img = SUB + _texture(cov.shape, rng)
    img = img * (1 - cov) + INK * cov
    img = ndi.gaussian_filter(img, blur_px) if blur_px > 0 else img
    img = img + rng.standard_normal(img.shape).astype(np.float32) * noise
    img = np.clip(img, 0, 1)
    out = np.repeat((img * 255).astype(np.uint8)[..., None], 3, axis=2)
    if bar_px:
        H, W = cov.shape
        x1 = int(W * 0.95)
        x0 = int(round(x1 - bar_px))
        y = int(H * 0.92)
        out[y - 4:y + 5, x0:x1] = BAR_RGB
        out[y + 14:y + 40, x1 - 70:x1] = 255            # the white label box (its text is not drawn: no OCR anyway)
    return out


def lines_image(*, um_per_px=1.75, widths_um=(54.0, 58.0, 62.0), pitch_um=250.0, length_um=1500.0,
                angle_deg=2.0, size=(1024, 1536), blur_px=1.5, noise=0.02, bar_um=250.0, seed=1):
    """Three parallel horizontal lines (L1 bottom … L3 top, the v0.5.2 numbering) of known widths, rotated by
    angle_deg about the image centre.  Returns (pixels, feature_map, truth)."""
    rng = np.random.default_rng(seed)
    H, W = size
    s = 1000.0 / um_per_px                                  # px per mm
    th = math.radians(angle_deg)
    c, sn = math.cos(th), math.sin(th)
    cx, cy = W / 2.0, H / 2.0
    L = length_um / 1000.0

    def to_img(x, y):                                       # design mm → px (y up), centred on the middle line
        X, Y = (x - L / 2) * s, -(y - pitch_um / 1000.0) * s
        return cx + c * X - sn * Y, cy + sn * X + c * Y

    def inside(X, Y):
        u = (X - cx) * c + (Y - cy) * sn
        v = -(X - cx) * sn + (Y - cy) * c
        m = np.zeros(X.shape, bool)
        for i, w in enumerate(widths_um):
            yc = -(i * pitch_um - pitch_um) / um_per_px
            m |= (np.abs(u) <= L * s / 2) & (np.abs(v - yc) <= w / um_per_px / 2)
        return m
    px = _finish(_supersample_mask((H, W), inside), rng, blur_px, noise, bar_um / um_per_px)
    feats = [DesignFeature(f"L{i + 1}", "line", 1, (L / 2, i * pitch_um / 1000.0),
                           [[(0.0, i * pitch_um / 1000.0), (L, i * pitch_um / 1000.0)]], design="synthetic line")
             for i in range(len(widths_um))]
    fm = FeatureMap("SYNTH_lines", "synthetic", feats, layer_height_um=2.0, line_width_um=55.0)
    truth = {"um_per_px": um_per_px, "widths_um": list(widths_um), "pitch_um": pitch_um, "length_um": length_um,
             "angle_deg": angle_deg, "bar_um": bar_um, "bar_px": round(bar_um / um_per_px), "blur_px": blur_px,
             "noise": noise, "anchors": {f"L{i + 1}:start": list(to_img(0.0, i * pitch_um / 1000.0)) for i in range(3)}}
    truth["anchors"].update({f"L{i + 1}:end": list(to_img(L, i * pitch_um / 1000.0)) for i in range(3)})
    return px, fm, truth


def discs_image(*, um_per_px=1.0, diameters_um=(160.0, 190.0, 220.0), pitch_um=500.0, size=(768, 1536), blur_px=1.5,
                noise=0.02, bar_um=200.0, seed=2):
    """A row of dark discs (pillar footprints P25 / P50 / P100) at a known pitch."""
    rng = np.random.default_rng(seed)
    H, W = size
    cx0 = W / 2.0 - pitch_um / um_per_px
    cy = H / 2.0
    cs = [(cx0 + i * pitch_um / um_per_px, cy) for i in range(len(diameters_um))]

    def inside(X, Y):
        m = np.zeros(X.shape, bool)
        for (x, y), d in zip(cs, diameters_um):
            m |= (X - x) ** 2 + (Y - y) ** 2 <= (d / um_per_px / 2) ** 2
        return m
    px = _finish(_supersample_mask((H, W), inside), rng, blur_px, noise, bar_um / um_per_px)
    ids = ["P25", "P50", "P100"]
    feats = [DesignFeature(ids[i], "pillar", (25, 50, 100)[i], (i * pitch_um / 1000.0, 0.0), [], radius_mm=0.015)
             for i in range(len(diameters_um))]
    fm = FeatureMap("SYNTH_discs", "synthetic", feats, layer_height_um=2.0, line_width_um=55.0)
    truth = {"um_per_px": um_per_px, "diameters_um": list(diameters_um), "pitch_um": pitch_um, "centres_px": cs,
             "bar_um": bar_um, "blur_px": blur_px, "noise": noise}
    return px, fm, truth


def pair_image(*, um_per_px=0.56, line_um=104.0, opening_um=30.0, design_gap_um=90.0, size=(1536, 1536),
               blur_px=2.0, noise=0.02, bar_um=200.0, length_um=1200.0, seed=3, cx_frac=0.5):
    """One gap-comb pair (two vertical lines) with a known printed line width and opening (0 = merged); cx_frac
    places it across the frame (keep it clear of the scale bar in the lower right)."""
    rng = np.random.default_rng(seed)
    H, W = size
    cx, cy = W * cx_frac, H / 2.0
    half_c = (opening_um + line_um) / 2.0 / um_per_px          # centre of each line from the pair middle

    def inside(X, Y):
        a = np.abs(X - (cx - half_c)) <= line_um / um_per_px / 2
        b = np.abs(X - (cx + half_c)) <= line_um / um_per_px / 2
        return (a | b) & (np.abs(Y - cy) <= length_um / um_per_px / 2)
    px = _finish(_supersample_mask((H, W), inside), rng, blur_px, noise, bar_um / um_per_px)
    lw = 55.0
    dx = (design_gap_um + lw) / 1000.0
    gid = f"G{design_gap_um:g}"
    f = DesignFeature(gid, "gap", 10, (dx / 2, 0.4), [[(0.0, 0.0), (0.0, 0.8)], [(dx, 0.0), (dx, 0.8)]],
                      value=design_gap_um)
    fm = FeatureMap("SYNTH_pair", "synthetic", [f], layer_height_um=2.0, line_width_um=lw)
    truth = {"um_per_px": um_per_px, "line_um": line_um, "opening_um": opening_um, "feature": gid,
             "centre_px": [cx, cy], "bar_um": bar_um, "blur_px": blur_px, "noise": noise,
             "total_um": opening_um + 2 * line_um}
    return px, fm, truth


def side_image(*, um_per_px=1.8, heights_um=(100.0, 190.0, 360.0), shaft_um=45.0, pitch_um=500.0,
               base_y=1000, base_slope=-0.06, size=(1536, 2048), blur_px=2.0, noise=0.01, seed=4):
    """A side view of three vertical columns (bright on a darker blurred background) with their reflection below
    the substrate line, the row receding (the bases rise to the right)."""
    from scipy import ndimage as ndi
    rng = np.random.default_rng(seed)
    H, W = size
    x0 = W / 2.0 - pitch_um / um_per_px
    bases = [(x0 + i * pitch_um / um_per_px, base_y + base_slope * i * pitch_um / um_per_px) for i in range(3)]
    bg = 0.42 + 0.05 * np.linspace(-1, 1, H)[:, None] + _texture((H, W), rng, 0.02, 3.0)

    def inside(X, Y):
        m = np.zeros(X.shape, np.float32)
        for (bx, by), h in zip(bases, heights_um):
            hp = h / um_per_px
            col = (np.abs(X - bx) <= shaft_um / um_per_px / 2) & (Y <= by) & (Y >= by - hp)
            ref = (np.abs(X - bx) <= shaft_um / um_per_px / 2) & (Y > by + 3) & (Y <= by + hp)
            m = np.maximum(m, col * 1.0)
            m = np.maximum(m, ref * 0.55)                    # the reflection is dimmer
        return m
    cov = np.zeros((H, W), np.float32)
    for i in range(2):
        for j in range(2):
            y = np.arange(H)[:, None] + (i + 0.5) / 2 - 0.5
            x = np.arange(W)[None, :] + (j + 0.5) / 2 - 0.5
            cov += inside(np.broadcast_to(x, (H, W)), np.broadcast_to(y, (H, W)))
    cov /= 4.0
    img = bg * (1 - cov) + 0.85 * cov
    img = ndi.gaussian_filter(img, blur_px) + rng.standard_normal((H, W)).astype(np.float32) * noise
    px = np.repeat((np.clip(img, 0, 1) * 255).astype(np.uint8)[..., None], 3, axis=2)
    feats = [DesignFeature(n, "pillar", k, (i * pitch_um / 1000.0, 2.0), [], radius_mm=0.015)
             for i, (n, k) in enumerate((("P25", 25), ("P50", 50), ("P100", 100)))]
    fm = FeatureMap("SYNTH_side", "synthetic", feats, layer_height_um=2.0, line_width_um=55.0)
    truth = {"um_per_px": um_per_px, "heights_um": list(heights_um), "shaft_um": shaft_um, "bases_px": bases,
             "pitch_um": pitch_um, "blur_px": blur_px, "noise": noise}
    return px, fm, truth


def bar_colour(t: float) -> tuple:
    """The synthetic colour bar: hue 240° (bottom, t = 0) → 15° (top, t = 1), full saturation."""
    h = (240.0 - 225.0 * float(np.clip(t, 0, 1))) / 360.0
    r, g, b = colorsys.hsv_to_rgb(h, 1.0, 1.0)
    return (int(r * 255), int(g * 255), int(b * 255))


def height_map_image(*, z_top_um=50.0, tilt_um=(0.0, 18.0), pad_um=10.0, pad_r_px=170, wall_um=0.0,
                     size=(1536, 2048), alpha=0.6, seed=5):
    """A Keyence-style screenshot: black frame, the colour bar top-left (0 → z_top), a map area whose substrate is a
    tilted plane (tilt_um = z at the map's bottom and top) with a pad of `pad_um` on it, the colours blended over a
    grey texture with a darker deposit (the optical image)."""
    from scipy import ndimage as ndi
    rng = np.random.default_rng(seed)
    H, W = size
    out = np.zeros((H, W, 3), np.uint8)
    y0b, y1b = 15, 377
    for y in range(y0b, y1b + 1):
        out[y, 15:42] = bar_colour((y1b - y) / float(y1b - y0b))
    mx0, my0, mx1, my1 = 450, 340, 1595, 1195
    h, w = my1 - my0, mx1 - mx0
    yy, xx = np.mgrid[0:h, 0:w]
    z = tilt_um[1] + (tilt_um[0] - tilt_um[1]) * yy / float(h)
    pc = (w * 0.5, h * 0.5)
    rr = np.hypot(xx - pc[0], yy - pc[1])
    pad = rr <= pad_r_px
    z = z + pad * pad_um
    t = np.clip(z / z_top_um, 0, 1)
    hue = (240.0 - 225.0 * t) / 360.0
    rgb = np.stack(np.vectorize(colorsys.hsv_to_rgb)(hue, np.ones_like(hue), np.ones_like(hue)), axis=2)
    opt = SUB + _texture((h, w), rng, 0.04, 3.0)
    opt = np.where(pad, 0.25 + 0.03 * rng.standard_normal((h, w)), opt)
    opt = ndi.gaussian_filter(opt, 1.0)
    # the Keyence overlay keeps the optical shading (dark NMC stays dark, with its hue: brown pads, dark-blue walls):
    # colour × optical brightness, plus a little of the grey optical image [ASSUMED from the 2026-10-28 screenshots]
    shade = np.clip(opt / SUB, 0, 1.3)[..., None]
    blend = alpha * rgb * shade + (1 - alpha) * opt[..., None] * 0.5
    out[my0:my1, mx0:mx1] = (np.clip(blend, 0, 1) * 255).astype(np.uint8)
    f = DesignFeature("D8", "pad", 8, (0.0, 0.0), [], radius_mm=0.2)
    fm = FeatureMap("SYNTH_hm", "synthetic", [f], layer_height_um=2.0, line_width_um=55.0)
    truth = {"z_range_um": [0.0, z_top_um], "pad_um": pad_um, "tilt_um": list(tilt_um), "pad_centre_px":
             [mx0 + pc[0], my0 + pc[1]], "pad_r_px": pad_r_px, "map_box": [mx0, my0, mx1 - 1, my1 - 1],
             "colorbar_box": [15, y0b, 41, y1b], "alpha": alpha}
    return out, fm, truth


# --------------------------------------------------------------------------- #
# v1.2: a WHOLE-coupon Keyence colour-map screenshot
# --------------------------------------------------------------------------- #
#: drawn (truth) printed widths in µm per feature id; groups not listed use the group default
WHOLE_WIDTH_UM = {"L1": 56.0, "L2": 60.0, "L3": 64.0, "W10": 70.0, "W25": 76.0, "W50": 82.0, "W100": 90.0, "M": 80.0}
WHOLE_LINE_UM = 60.0              # each line of a gap-comb pair
WHOLE_DISC_UM = {"pillar": 180.0, "pad": 440.0, "pitch": 440.0, "angle": 190.0}
#: deposited height per layer (µm) by group (synthetic; the mm-scale pads are far thinner than the tall pillars)
WHOLE_PER_LAYER_UM = {"line": 1.8, "wall": 1.8, "pillar": 1.6, "pad": 1.5, "pitch": 1.5, "angle": 1.6, "gap": 1.0,
                      "mark": 1.8}


def _capsule_cov(X, Y, p0, p1, width_px):
    """Antialiased coverage of the capsule of width `width_px` around the segment p0–p1 (image px)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L2 = float(d @ d)
    t = np.zeros_like(X) if L2 < 1e-12 else np.clip(((X - p0[0]) * d[0] + (Y - p0[1]) * d[1]) / L2, 0, 1)
    dist = np.hypot(X - (p0[0] + t * d[0]), Y - (p0[1] + t * d[1]))
    return np.clip(width_px / 2.0 - dist + 0.5, 0.0, 1.0)


def whole_coupon_image(profile=None, *, um_per_px=5.0, rotation_deg=3.0, mirror=False, z_top_um=340.0,
                       blur_px=0.8, noise=0.012, alpha=0.6, tilt_um=(5.0, 17.0), margin_mm=0.9, with_bar=True,
                       seed=7, fm=None, cones=()):
    """A Keyence colour-map screenshot of the WHOLE calibration coupon (SYNTHETIC; docs/CALIBRATION_IMAGES.md §8):
    `calibration.coupon(profile)`'s layout drawn as a height field with KNOWN printed widths and heights, coloured
    with the bar_colour bar over a grey optical layer (dark deposits), a black frame, the colour bar strip, noise,
    blur, a small rotation (CCW, degrees) and an optional left-right mirror of the map content.  `cones`: ids of
    pillars drawn as CONES (the height falls linearly from the axis to the rim; the dark footprint is the same disc);
    every other pillar is a flat-topped disc.

    Returns (pixels, feature_map, truth); truth holds the pixel scale, rotation, mirror, the bar and map boxes, the
    z range, per-feature drawn values (`widths_um`, `openings_um`, `heights_um`, `diameters_um`), and the height
    field `z_um` (µm, map-area shaped, the colours' source — the CSV a Keyence export would hold)."""
    from scipy import ndimage as ndi
    if fm is None:
        from .design import coupon_map
        fm = coupon_map(profile)
    rng = np.random.default_rng(seed)
    s = 1000.0 / um_per_px                                    # px per mm
    allx = [v for f in fm.features for p in f.paths_mm for v in (p[0][0], p[-1][0])]
    ally = [v for f in fm.features for p in f.paths_mm for v in (p[0][1], p[-1][1])]
    x0m, x1m, y0m, y1m = min(allx) - margin_mm, max(allx) + 0.4 + margin_mm, min(ally) - margin_mm, max(ally) + margin_mm
    # the map area: big enough for the rotated layout
    th = math.radians(rotation_deg)
    cw, ch = (x1m - x0m) * s, (y1m - y0m) * s
    w = int(math.ceil(abs(cw * math.cos(th)) + abs(ch * math.sin(th))))
    h = int(math.ceil(abs(cw * math.sin(th)) + abs(ch * math.cos(th))))
    frame_l, frame_t = 130, 40
    H, W = h + 2 * frame_t, w + frame_l + 40
    dc = ((x0m + x1m) / 2.0, (y0m + y1m) / 2.0)               # design centre of the map
    cpx = (w / 2.0, h / 2.0)                                  # map-area px of that centre
    c, sn = math.cos(th), math.sin(th)
    Rm = np.array([[c, -sn], [sn, c]]) * s

    def to_px(xy):                                            # design mm → map-area px (y flipped, rotated, mirrored)
        d = np.array([xy[0] - dc[0], -(xy[1] - dc[1])], float)
        q = Rm @ d + np.array(cpx)
        if mirror:
            q[0] = w - 1 - q[0]
        return q

    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    height = np.zeros((h, w), np.float32)
    cover = np.zeros((h, w), np.float32)
    widths, heights, openings, diameters = {}, {}, {}, {}

    def stamp(cov_fn, win, hz, z_fn=None):
        nonlocal height, cover
        r0, r1, c0, c1 = win
        r0, c0, r1, c1 = max(r0, 0), max(c0, 0), min(r1, h), min(c1, w)
        if r1 <= r0 or c1 <= c0:
            return
        cv = cov_fn(X[r0:r1, c0:c1], Y[r0:r1, c0:c1])
        zz = cv if z_fn is None else z_fn(X[r0:r1, c0:c1], Y[r0:r1, c0:c1])
        height[r0:r1, c0:c1] = np.maximum(height[r0:r1, c0:c1], zz * hz)
        cover[r0:r1, c0:c1] = np.maximum(cover[r0:r1, c0:c1], cv)

    def win_of(pts, r_px):
        pts = np.asarray(pts)
        return (int(pts[:, 1].min() - r_px - 3), int(pts[:, 1].max() + r_px + 4), int(pts[:, 0].min() - r_px - 3),
                int(pts[:, 0].max() + r_px + 4))

    for f in fm.features:
        hz = WHOLE_PER_LAYER_UM.get(f.group, 0.5) * f.n_layers
        if f.group == "angle":                                 # a leaning column is as high as it is steep
            hz *= math.sin(math.radians(f.value or 90.0))
        if f.group in ("pillar", "pad", "pitch"):
            d_um = WHOLE_DISC_UM[f.group] + (10.0 * math.log2(max(f.n_layers, 1)) if f.group == "pad" else 0.0)
            ctr = to_px(f.xy_mm)
            rpx = d_um / um_per_px / 2
            cone = (lambda Xs, Ys, ctr=ctr, rpx=rpx: np.clip(1.0 - np.hypot(Xs - ctr[0], Ys - ctr[1]) / rpx, 0, 1)) \
                if f.id in cones else None
            stamp(lambda Xs, Ys, ctr=ctr, rpx=rpx: np.clip(rpx - np.hypot(Xs - ctr[0], Ys - ctr[1]) + 0.5, 0, 1),
                  win_of([ctr], rpx), hz, cone)
            diameters[f.id] = d_um
            heights[f.id] = hz
        elif f.group == "angle":
            p0, p1 = to_px(f.paths_mm[0][0]), to_px(f.paths_mm[0][-1])
            wpx = WHOLE_DISC_UM["angle"] / um_per_px
            stamp(lambda Xs, Ys, p0=p0, p1=p1, wpx=wpx: _capsule_cov(Xs, Ys, p0, p1, wpx), win_of([p0, p1], wpx / 2), hz)
            heights[f.id] = hz
        elif f.group == "gap":
            wl = WHOLE_LINE_UM
            for pa in f.paths_mm:
                p0, p1 = to_px(pa[0]), to_px(pa[-1])
                stamp(lambda Xs, Ys, p0=p0, p1=p1: _capsule_cov(Xs, Ys, p0, p1, wl / um_per_px),
                      win_of([p0, p1], wl / um_per_px / 2), hz)
            sp = 1000.0 * math.dist(f.paths_mm[0][0], f.paths_mm[1][0])
            widths[f.id] = wl
            openings[f.id] = sp - wl
            heights[f.id] = hz
        else:                                                  # line, wall, mark
            wu = WHOLE_WIDTH_UM.get(f.id, 70.0)
            pts = [to_px(q) for q in f.paths_mm[0]]
            for p0, p1 in zip(pts, pts[1:]):
                stamp(lambda Xs, Ys, p0=p0, p1=p1, wu=wu: _capsule_cov(Xs, Ys, p0, p1, wu / um_per_px),
                      win_of([p0, p1], wu / um_per_px / 2), hz)
            widths[f.id] = wu
            heights[f.id] = hz
    tilt = tilt_um[0] + (tilt_um[1] - tilt_um[0]) * (1.0 - Y / float(h))         # z at the map's bottom → top
    z = ndi.gaussian_filter(height, blur_px * 0.8) + tilt
    z = z + rng.standard_normal(z.shape).astype(np.float32) * 0.0
    opt = SUB + _texture((h, w), rng, 0.04, 3.0)
    cov_b = ndi.gaussian_filter(cover, blur_px)
    opt = opt * (1 - cov_b) + (0.25 + 0.03 * rng.standard_normal((h, w))) * cov_b
    opt = ndi.gaussian_filter(opt, 0.7)
    t = np.clip(z / z_top_um, 0, 1)
    hue = (240.0 - 225.0 * t) / 360.0
    from skimage.color import hsv2rgb
    rgb = hsv2rgb(np.stack([hue, np.ones_like(hue), np.ones_like(hue)], axis=2).astype(np.float32)).astype(np.float32)
    shade = np.clip(opt / SUB, 0, 1.3)[..., None]
    blend = alpha * rgb * shade + (1 - alpha) * opt[..., None] * 0.5
    blend = blend + rng.standard_normal(blend.shape).astype(np.float32) * noise
    out = np.zeros((H, W, 3), np.uint8)
    out[frame_t:frame_t + h, frame_l:frame_l + w] = (np.clip(blend, 0, 1) * 255).astype(np.uint8)
    bar_h = int(min(360, 0.4 * H))
    by0, by1, bx0, bx1 = 15, 15 + bar_h, 20, 46
    if with_bar:
        for y in range(by0, by1 + 1):
            out[y, bx0:bx1] = bar_colour((by1 - y) / float(by1 - by0))
    truth = {"um_per_px": um_per_px, "rotation_deg": rotation_deg, "mirror": bool(mirror), "z_range_um": [0.0, z_top_um],
             "colorbar_box": [bx0, by0, bx1 - 1, by1], "map_box": [frame_l, frame_t, frame_l + w - 1, frame_t + h - 1],
             "widths_um": widths, "openings_um": openings, "heights_um": heights, "diameters_um": diameters,
             "line_um": WHOLE_LINE_UM, "z_um": (z).astype(np.float32), "tilt_um": list(tilt_um), "seed": seed,
             "shape": [H, W], "cones": sorted(cones)}
    return out, fm, truth


def write_height_csv(path, z_um, *, header_lines: int = 0, sep: str = ",", decimals: int = 3) -> None:
    """A Keyence-style height export: a grid of z values (µm), one image row per line (SYNTHETIC use)."""
    with open(path, "w", encoding="utf-8", newline="") as fh:
        for i in range(header_lines):
            fh.write(f"Keyence-like header line {i}{sep}synthetic\n")
        for row in np.asarray(z_um):
            fh.write(sep.join(f"{v:.{decimals}f}" for v in row) + "\n")


#: the committed fixtures (small frames: noise does not compress) — tests render bigger variants on the fly
FIXTURES = {
    "SYNTH_lines_1p75um.png": lambda: lines_image(size=(560, 1100)),
    "SYNTH_discs_1p0um.png": lambda: discs_image(size=(400, 1400), pitch_um=450.0),
    "SYNTH_pair_open30.png": lambda: pair_image(size=(720, 1000), length_um=800.0, cx_frac=0.33),
    "SYNTH_pair_merged.png": lambda: pair_image(size=(720, 1000), length_um=800.0, opening_um=0.0, design_gap_um=30.0,
                                                seed=6, cx_frac=0.33),
    "SYNTH_side_pillars.png": lambda: side_image(size=(1000, 1400), base_y=820),
    "SYNTH_heightmap_pad10.png": lambda: height_map_image(),
}


def write_fixtures(out_dir) -> dict:
    """Render FIXTURES as PNG + MANIFEST.json (is_synthetic, generator, truth, sha256)."""
    from PIL import Image as PILImage
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    man = {"is_synthetic": True, "note": "SYNTHETIC test images for ajslice.calib_images tests — not prints, not "
                                         "measurements, never data", "generator": "ajslice/calib_images/synth.py",
           "files": {}}
    for name, fn in FIXTURES.items():
        px, fm, truth = fn()
        p = out / name
        im = PILImage.fromarray(px)
        if len(np.unique(px.reshape(-1, 3), axis=0)) <= 256:      # grey + the bar's pink: a palette PNG (lossless)
            im = im.quantize(colors=256, method=PILImage.Quantize.MAXCOVERAGE, dither=PILImage.Dither.NONE)
            if not np.array_equal(np.asarray(im.convert("RGB")), px):
                im = PILImage.fromarray(px)
        im.save(p, optimize=True)
        man["files"][name] = {"truth": truth, "features": [f.id for f in fm.features],
                              "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1, default=float), encoding="utf-8")
    return man


if __name__ == "__main__":
    print(json.dumps(list(write_fixtures(sys.argv[1] if len(sys.argv) > 1 else "fixtures/synthetic/images")["files"]),
                     indent=1))
