"""
ajslice.calib_images.scale — reading an image and its µm-per-pixel scale (v1.1 Phase 2, module).

Three sources, in the order the CLI prefers them when asked for `--scale auto`:
  meta   SEM TIFF metadata (TESCAN MIRA3 "PixelSizeX"); optical JPEGs carry none;
  pitch  a known design spacing between features in the image (coupon lines 0.25 mm, walls / pads / gap pairs 1 mm,
         pillars 0.5 mm, angle columns 0.75 mm on the v0.5.2 coupon) — what the manual 2026-10-28 review used;
  bar    the microscope's scale bar: two clicks (or `find_scale_bar`) + the length printed next to it (the user types
         it: no OCR).  The 2026-10-28 review found the bars ~3.5 % short in the low-mag top views (ours).
"""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

from .types import Detected, Image, Scale, as_points

#: image files the package reads
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_rgb_u8(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    if a.dtype != np.uint8:
        a = a.astype(np.float64)
        hi = 1.0 if a.max() <= 1.0 + 1e-9 else (255.0 if a.max() <= 255 else float(a.max()))
        a = np.clip(np.round(a / hi * 255.0), 0, 255).astype(np.uint8)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    elif a.ndim == 3 and a.shape[2] == 4:
        a = a[..., :3]
    elif a.ndim == 3 and a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    return np.ascontiguousarray(a)


def _tescan_pixel_size(text: str) -> Optional[float]:
    """TESCAN's metadata block (TIFF tag 50431, INI style): PixelSizeX=1.2345e-008 (metres)."""
    m = re.search(r"PixelSizeX\s*=\s*([0-9.eE+-]+)", text or "")
    if not m:
        return None
    try:
        v = float(m.group(1))
    except ValueError:
        return None
    return v if 0 < v < 1e-3 else None


def load_image(path: Union[str, Path]) -> Image:
    """Read an image (JPEG / PNG / TIFF / BMP) into memory.  The file is opened read-only and never written; the
    pixels array is read-only.  metadata: format, size, mode, EXIF / TIFF tags as text, and for SEM TIFFs
    "pixel_size_m" (TESCAN PixelSizeX, metres) when present."""
    from PIL import Image as PILImage
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"{p}: no such image")
    meta: dict = {}
    with open(p, "rb") as fh:                         # read-only handle; Pillow never writes through it
        im = PILImage.open(fh)
        im.load()
        meta.update(format=im.format, mode=im.mode, size=list(im.size))
        tags: dict = {}
        try:
            for k, v in (getattr(im, "tag_v2", None) or {}).items():
                tags[str(k)] = v if isinstance(v, (int, float)) else str(v)[:4000]
        except Exception:                             # unreadable tags: keep the pixels
            pass
        try:
            from PIL import ExifTags
            for k, v in im.getexif().items():
                tags.setdefault(f"exif:{ExifTags.TAGS.get(k, k)}", str(v)[:400])
        except Exception:
            pass
        if tags:
            meta["tags"] = tags
        for k in ("dpi", "resolution"):
            if k in im.info:
                meta[k] = [float(x) for x in im.info[k]] if isinstance(im.info[k], tuple) else im.info[k]
        if im.mode in ("I;16", "I;16B", "I", "F"):
            arr = np.asarray(im, dtype=np.float64)
            lo, hi = np.percentile(arr, [0.1, 99.9])
            arr = np.clip((arr - lo) / max(hi - lo, 1e-9), 0, 1)
            pixels = _to_rgb_u8(arr)
        else:
            pixels = _to_rgb_u8(np.asarray(im.convert("RGB")))
    blob = " ".join(str(v) for v in (meta.get("tags") or {}).values())
    ps = _tescan_pixel_size(blob)
    if ps:
        meta["pixel_size_m"] = ps
        meta["pixel_size_source"] = "TESCAN PixelSizeX (TIFF tag 50431)"
    pixels.flags.writeable = False
    return Image(path=p, pixels=pixels, sha256=sha256_file(p), metadata=meta, name=p.name)


def image_from_array(pixels: np.ndarray, name: str = "array", metadata: Optional[dict] = None) -> Image:
    """An in-memory Image (tests, the GUI's crops): uint8 RGB, or grey / float 0–1 converted."""
    a = _to_rgb_u8(pixels).copy()
    a.flags.writeable = False
    h = hashlib.sha256(a.tobytes()).hexdigest()
    return Image(path=None, pixels=a, sha256=h, metadata=dict(metadata or {}), name=name)


def scale_from_metadata(img: Image) -> Optional[Scale]:
    """The pixel size stored in the file (SEM TIFF: TESCAN PixelSizeX; a TIFF XResolution with a metric unit), or
    None — optical / Keyence JPEGs carry none (their JFIF dpi is a print density, not a microscope scale)."""
    md = img.metadata or {}
    if md.get("pixel_size_m"):
        um = float(md["pixel_size_m"]) * 1e6
        return Scale(um, "meta", f"{md.get('pixel_size_source', 'file metadata')}: {um:.5g} µm/px", None)
    tags = md.get("tags") or {}
    # TIFF ResolutionUnit 3 = centimetre; XResolution = pixels per unit (a few microscopes write this)
    unit, xres = tags.get("296"), tags.get("282")
    try:
        if str(unit).strip() == "3" and xres:
            ppcm = float(xres)
            if ppcm > 1e3:                            # ≥ 1000 px/cm (≤ 10 µm/px): a microscope, not a print density
                um = 1e4 / ppcm
                return Scale(um, "meta", f"TIFF XResolution {ppcm:g} px/cm: {um:.5g} µm/px", None)
    except (TypeError, ValueError):
        pass
    return None


def _bar_mask(px: np.ndarray) -> np.ndarray:
    """Pixels that look like a drawn scale bar: saturated, bright annotation colours (pink / red / yellow / green /
    cyan), or pure white / black (checked separately)."""
    a = px.astype(np.int16)
    mx, mn = a.max(axis=2), a.min(axis=2)
    return (mx >= 170) & ((mx - mn) >= 60)


def _thin_bars(mask: np.ndarray, min_len: int = 30, px: Optional[np.ndarray] = None) -> list:
    """Horizontal thin components of mask: [(x0, x1, y0, y1, length)].  The mask is first opened with a 25 px
    horizontal line (the substrate's sparkles are short), and with `px` a component must be one uniform colour."""
    from scipy import ndimage as ndi
    mask = ndi.binary_opening(mask, structure=np.ones((1, 25), bool))
    lab, n = ndi.label(mask)
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if w < min_len or h > 16 or w < 6 * h:
            continue
        sub = lab[sl] == i
        fill = sub.sum() / float(h * w)
        if fill < 0.6:
            continue
        if px is not None and float(np.mean(px[sl][sub].std(axis=0))) > 28.0:
            continue
        cols = sub.sum(axis=0)
        core = np.nonzero(cols >= max(1, 0.5 * np.median(cols[cols > 0])))[0]
        out.append((sl[1].start + core.min(), sl[1].start + core.max(), sl[0].start, sl[0].stop - 1,
                    int(core.max() - core.min() + 1)))
    return out


def find_scale_bar(img: Image) -> Optional[tuple]:
    """Find the microscope's scale bar (a thin, uniform horizontal bar, usually in the lower-right corner):
    ((x0, y), (x1, y)) in px, the bar's outer ends, or None.  The LENGTH label is not read (no OCR) — the user types
    it.  Coloured bars (Keyence: pink) are preferred; a pure white or black bar is the fallback."""
    H, W = img.height, img.width
    y0, x0 = int(H * 0.8), int(W * 0.5)            # the lower-right corner (Keyence VHX: ~(0.8–0.97 W, 0.92 H))
    px = img.pixels[y0:, x0:]
    cands = _thin_bars(_bar_mask(px), min_len=60, px=px)
    if not cands:
        g = px.astype(np.int16)
        for m in ((g.min(axis=2) >= 245), (g.max(axis=2) <= 10)):
            cands = [c for c in _thin_bars(m, min_len=40, px=px) if c[3] - c[2] <= 10]
            if cands:
                break
    if not cands:
        return None
    # the longest bar, ties → the lowest-right one
    xa, xb, ya, yb, _ = max(cands, key=lambda c: (c[4], c[3], c[1]))
    yc = y0 + (ya + yb) / 2.0
    return ((x0 + xa - 0.5, yc), (x0 + xb + 0.5, yc))


def _snap_bar_end(img: Image, p: Sequence[float], other: Sequence[float]) -> tuple:
    """Move a click to the bar's own end when a bar lies under it (within 6 px)."""
    found = find_scale_bar(img)
    if not found:
        return (float(p[0]), float(p[1]))
    for q in found:
        if math.hypot(q[0] - p[0], q[1] - p[1]) <= 6.0:
            return (float(q[0]), float(q[1]))
    return (float(p[0]), float(p[1]))


def scale_from_bar(img: Image, p0: Sequence[float], p1: Sequence[float], length_um: float, *,
                   snap: bool = True) -> Scale:
    """Two clicks on the ends of a scale bar + the length printed beside it.  The bar's end points are refined to
    the bar's own ends when a bright / dark bar lies under the clicks (within 6 px; snap=False keeps the clicks)."""
    if not length_um or float(length_um) <= 0:
        raise ValueError("scale bar: the length (µm) must be positive")
    a = _snap_bar_end(img, p0, p1) if snap else (float(p0[0]), float(p0[1]))
    b = _snap_bar_end(img, p1, p0) if snap else (float(p1[0]), float(p1[1]))
    d = math.hypot(b[0] - a[0], b[1] - a[1])
    if d < 5.0:
        raise ValueError("scale bar: the two points are closer than 5 px")
    um = float(length_um) / d
    # ± 1 px at each end [ASSUMED] → the relative uncertainty
    return Scale(um, "bar", f"scale bar {float(length_um):g} µm = {d:.1f} px ({a[0]:.0f},{a[1]:.0f})–({b[0]:.0f},"
                            f"{b[1]:.0f})", round(100.0 * math.sqrt(2.0) / d, 2))


def scale_from_pitch(img: Image, features: Sequence, pitch_um: float) -> Scale:
    """A known design spacing: `features` are the image positions ((x, y) px or Detected) of features spaced
    `pitch_um` apart in the design, in design order (consecutive; a missing one may be skipped by passing
    (nan, nan)).  The spacing is the least-squares slope of position vs index (≥ 2 features).  uncertainty_pct from
    the fit residual."""
    if not pitch_um or float(pitch_um) <= 0:
        raise ValueError("pitch: the design spacing (µm) must be positive")
    pts = as_points(features)
    idx = np.arange(len(pts), dtype=float)
    ok = np.all(np.isfinite(pts), axis=1)
    pts, idx = pts[ok], idx[ok]
    if len(pts) < 2:
        raise ValueError("pitch: need at least 2 feature positions")
    # positions along the row: project on the principal direction
    c = pts.mean(axis=0)
    u, s, vt = np.linalg.svd(pts - c, full_matrices=False)
    t = (pts - c) @ vt[0]
    if float(np.dot(idx - idx.mean(), t)) < 0:
        t = -t
    A = np.vstack([idx, np.ones_like(idx)]).T
    (slope, icpt), *_ = np.linalg.lstsq(A, t, rcond=None)
    if slope <= 0:
        raise ValueError("pitch: the positions do not advance along the row")
    res = t - (slope * idx + icpt)
    unc = None
    if len(pts) > 2:
        se = math.sqrt(float(np.sum(res ** 2)) / (len(pts) - 2) / float(np.sum((idx - idx.mean()) ** 2)))
        unc = round(100.0 * se / slope, 2)
    else:
        unc = round(100.0 * math.sqrt(2.0) / (slope * (idx[-1] - idx[0])), 2)   # ± 1 px per centre [ASSUMED]
    um = float(pitch_um) / float(slope)
    return Scale(um, "pitch", f"design pitch {float(pitch_um):g} µm = {slope:.2f} px over {len(pts)} features",
                 unc)


__all__ = ["IMAGE_SUFFIXES", "find_scale_bar", "image_from_array", "load_image", "scale_from_bar",
           "scale_from_metadata", "scale_from_pitch", "sha256_file"]
