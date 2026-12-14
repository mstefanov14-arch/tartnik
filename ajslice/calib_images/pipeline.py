"""
ajslice.calib_images.pipeline — one image with its spec → ImageResult; many images → the sheet + overlays +
provenance (the CLI `calibrate-images`).  The spec format is docs/CALIBRATION_IMAGES.md §3.
"""
from __future__ import annotations

import datetime as _dt
import math
import platform
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

from .heightmap import read_height_map
from .measure import kinds_for, measure
from .register import (auto_register, detect_features, in_frame, path_centroid, refine_registration, register)
from .review import render_overlay, review_table, write_outputs
from .scale import (find_scale_bar, load_image, scale_from_bar, scale_from_metadata, scale_from_pitch)
from .types import TIP_UNDER_READ, FeatureMap, Image, ImageResult, Measurement, Overlay, Registration, Scale
from ..calibration import HEIGHT_SOURCE_RANK

SCALE_MODES = ("auto", "bar", "pitch", "meta")
#: the design pitch is the image's scale, in every scale mode, when at least this many features register against the
#: design (the registration's least-squares fit to their design positions); a scale bar, a typed µm/px or a rough
#: scale is then the cross-check.  Fewer: the scale bar (or the mode's own scale) as before.  Metadata (an SEM pixel
#: size) is never replaced
PITCH_SCALE_MIN_FEATURES = 3
#: a scale that differs from the design pitch's (or, on one whole-coupon image, from the layout's fit) by more than
#: this many % gets a warning naming both scales [ASSUMED] (the whole-coupon cross-check's 3 %, now shared)
SCALE_CROSSCHECK_WARN_PCT = 3.0


def design_overlay(reg: Registration, img: Optional[Image] = None) -> Overlay:
    """The feature map drawn through the registration (yellow centre lines / circles, ids)."""
    ov = Overlay()
    if reg is None or reg.feature_map is None:
        return ov
    rows_y = {round(reg.feature_map.get(a.label.split(":")[0]).xy_mm[1], 4) for a in reg.anchors
              if a.label and a.label.split(":")[0] in reg.feature_map.ids()} if reg.view == "side" else set()
    for f in reg.feature_map.features:
        if reg.view == "side":
            if rows_y and round(f.xy_mm[1], 4) not in rows_y:
                continue                               # a side view shows the anchored row only
            b = reg.to_image(np.array([f.xy_mm[0], 0.0]))
            if img is not None and not (0 <= b[0] < img.width and 0 <= b[1] < img.height):
                continue
            ov.points.append(((float(b[0]), float(b[1])), "#FFEB3B", f.id))
            ov.text.append(((float(b[0]) - 20, float(b[1]) + 12), f.id, "#FFEB3B"))
            continue
        if img is not None and not in_frame(img, reg, f, margin_px=0.05 * max(img.width, img.height)):
            continue
        if img is not None:                              # a screenshot's black frame: nothing to show there
            c = reg.to_image(np.asarray(path_centroid(f), float))
            xi, yi = int(np.clip(c[0], 0, img.width - 1)), int(np.clip(c[1], 0, img.height - 1))
            if int(img.pixels[yi, xi].max()) < 18:
                continue
        for pl in f.paths_mm:
            xy = reg.to_image(np.asarray(pl, float))
            ov.polylines.append(([tuple(map(float, p)) for p in xy], "#FFEB3B", ""))
        if f.group in ("pillar", "angle") or (f.group in ("pad", "pitch") and not f.paths_mm):
            c = reg.to_image(np.asarray(f.xy_mm, float))
            ov.circles.append(((float(c[0]), float(c[1])), max(3.0, (f.radius_mm or 0.015) * reg.scale_px_per_mm),
                               "#FFEB3B", ""))
        c = reg.to_image(np.asarray(path_centroid(f), float))
        ov.text.append(((float(c[0]) + 6, float(c[1]) - 34), f.id, "#FFEB3B"))
    return ov


def _auto_point(img: Image) -> tuple:
    """The centroid of the image's dark deposit (single-feature images: one gap pair, one pad)."""
    from scipy import ndimage as ndi
    from ._img import otsu, smooth
    g = smooth(img.gray()[::4, ::4], 1.0)
    valid = g > 0.02
    th = otsu(g[valid])
    m = valid & (g < th)
    m = ndi.binary_opening(m, iterations=2)
    lab, n = ndi.label(m)
    if n == 0:
        raise ValueError("auto anchor: no dark deposit in the image")
    sizes = ndi.sum(m, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.nonzero(sizes >= 0.25 * sizes.max())[0])
    ys, xs = np.nonzero(keep)
    return (float(xs.mean() * 4 + 1.5), float(ys.mean() * 4 + 1.5))


def _scale_from_spec(img: Image, spec: dict, mode: str, notes: list) -> Optional[Scale]:
    sc = spec.get("scale") or {}
    if "um_per_px" in sc and mode in ("auto",):
        return Scale(float(sc["um_per_px"]), "given", "µm/px given in the spec", None)
    if mode in ("auto", "meta"):
        s = scale_from_metadata(img)
        if s is not None:
            return s
        if mode == "meta":
            notes.append("--scale meta: the file has no pixel size — falling back to the spec's bar / pitch")
    if "bar" in sc and mode in ("auto", "bar", "meta", "pitch"):
        b = sc["bar"]
        p0, p1 = b.get("p0"), b.get("p1")
        if p0 is None or p1 is None:
            found = find_scale_bar(img)
            if found is None:
                notes.append("scale bar not found — give its two end points")
                return None
            p0, p1 = found
        s = scale_from_bar(img, p0, p1, float(b["length_um"]))
        if b.get("correction"):                          # e.g. the review's +3.5 % on low-mag top views [VERIFY]
            s = Scale(s.um_per_px * float(b["correction"]), "bar", s.detail + f" × {float(b['correction']):g} "
                                                                     "(correction given in the spec)", s.uncertainty_pct)
        return s
    if "um_per_px" in sc:
        return Scale(float(sc["um_per_px"]), "given", "µm/px given in the spec", None)
    return None


#: expected printed footprint size (µm) per group for a ROUGH scale on a screenshot with one anchor and no scale
#: (2026-10-28 NMC review: pads Ø ~510, pillar footprints ~190, wall widths ~150) [ASSUMED]
_EXPECTED_SIZE_UM = {"pad": 510.0, "pitch": 510.0, "pillar": 190.0, "angle": 190.0, "wall": 150.0, "line": 56.0}


def _feature_size_scale(img: Image, fm: FeatureMap, anchor) -> Optional[Scale]:
    """A rough µm/px from the dark blob under the anchor and the feature group's expected printed size [ASSUMED]."""
    from scipy import ndimage as ndi
    from ._img import otsu, smooth
    try:
        fid = str(anchor.get("design")).split(":")[0]
        f = fm.get(fid)
    except (KeyError, AttributeError):
        return None
    size = _EXPECTED_SIZE_UM.get(f.group)
    if not size:
        return None
    x, y = map(float, anchor["img"])
    from .register import _local_norm
    g = smooth(img.gray(), 3.0)
    r = 400
    r0, c0 = int(max(0, y - r)), int(max(0, x - r))
    raw = g[r0:int(y + r), c0:int(x + r)]
    sub = _local_norm(raw)
    m = (sub < otsu(sub[raw > 0.02])) & (raw > 0.02)
    lab, n = ndi.label(m)
    k = lab[int(y) - r0, int(x) - c0]
    if k == 0:
        return None
    comp = lab == k
    if f.group in ("wall", "line"):
        ys, xs = np.nonzero(comp)
        px = float(np.percentile(ys, 95) - np.percentile(ys, 5))      # across a horizontal wall
    else:
        px = 2.0 * math.sqrt(comp.sum() / math.pi)
    if px < 5:
        return None
    return Scale(size / px, "feature size", f"rough: {fid}'s dark footprint {px:.0f} px = its expected ~{size:g} µm "
                                             "[ASSUMED]", 20.0)


def _resolve_anchors(img: Image, anchors: list) -> list:
    out = []
    for a in anchors or []:
        if isinstance(a, dict) and str(a.get("img")).lower() == "auto":
            a = dict(a, img=list(_auto_point(img)), label=a.get("label") or f"{a.get('design')} (auto: dark centroid)")
        out.append(a)
    return out


def analyze_image(img: Image, feature_map: FeatureMap, spec: dict, *, scale_mode: str = "auto") -> ImageResult:
    """One image with its spec (one entry of the --anchors JSON, docs/CALIBRATION_IMAGES.md §3):

        {"view": "top" | "side" | "height_map",
         "scale": {"bar": {"p0": [x, y], "p1": [x, y], "length_um": 250}} | {"pitch": {"features": [ids],
                   "pitch_um": 250}} | {"meta": true} | {"um_per_px": 1.23},
         "anchors": [{"img": [x, y] | "auto", "design": "L1:start" | [x_mm, y_mm]}, …],   # optional on a top view
         "features": [ids], "measures": [kinds],                                        # optional: restrict
         "height_map": {"colorbar_box": [x0, y0, x1, y1] | null, "z_range_um": [lo, hi]},
         "tilt_deg": 0}                                                                 # side views [VERIFY]

    A tilt view ("view": "tilt": seen from above at a tilt, the tilt solved from the design's grid) goes to
    `tilt.analyze_tilt` (its keys: "picks", "anchors", "detect", "grid", …).

    → scale, registration, detected features, measurements (each with confidence / overlay / method)."""
    notes: list = []
    spec = dict(spec or {})
    view = spec.get("view")
    if view == "tilt":
        from .tilt import analyze_tilt
        return analyze_tilt(img, feature_map, spec)
    if not view:
        from .classify import classify_image
        view = classify_image(img, feature_map).view
        notes.append(f"view {view!r} from classify_image (no view in the spec)")
    if view in ("overview", "angle_array", "unknown"):
        notes.append(f"{view}: no automatic measures on this kind of image")
        return ImageResult(img, view, None, None, [], [], None, notes)
    scale = _scale_from_spec(img, spec, scale_mode, notes)
    hm = None
    mview = view
    if view == "height_map":
        h = spec.get("height_map") or {}
        if not h.get("z_range_um"):
            notes.append("height map: the colour bar's range (z_range_um) is needed (typed: no OCR)")
            return ImageResult(img, view, scale, None, [], [], None, notes)
        hm = read_height_map(img, h.get("colorbar_box"), h["z_range_um"], map_box=h.get("map_box"))
        mview = "top"                                    # registration of the screenshot's optical layer
    anchors = _resolve_anchors(img, spec.get("anchors") or [])
    reg = None
    if anchors and len(anchors) == 1 and scale is None and view == "height_map":
        scale = _feature_size_scale(img, feature_map, anchors[0])
        if scale is not None:
            notes.append(f"no scale: {scale.detail} — scale-dependent measures (fwhm) are not reported")
    if anchors:
        reg = register(img, feature_map, anchors, view="side" if view == "side" else "top", scale=scale)
    elif mview == "top" and scale is not None:
        reg = auto_register(img, feature_map, scale, groups=spec.get("groups"))
        if reg is None:
            notes.append("auto registration found < 2 features — place 2–3 anchors")
    if reg is None:
        notes.append("not registered: no measures")
        return ImageResult(img, view, scale, None, [], [], hm, notes)
    if spec.get("tilt_deg") is not None:
        reg.tilt_deg = float(spec["tilt_deg"])
    # refine on the dark features (top views and height-map screenshots); keep a bar / meta scale when asked
    scale_check = None
    if mview == "top":
        sc = spec.get("scale") or {}
        keep = scale is not None and (scale_mode in ("bar", "meta") or (scale_mode == "auto" and "pitch" not in sc
                                                                        and len(anchors) <= 1))
        free = None
        if keep and scale.source != "meta":
            # the coupon's own spacing is the scale in every mode when ≥ PITCH_SCALE_MIN_FEATURES features register
            # (the registration's fit to their design positions); the bar is then the cross-check.  Fewer: the bar
            free = refine_registration(img, reg, keep_scale=False)
            if _n_refined(free) >= PITCH_SCALE_MIN_FEATURES:
                keep = False
            else:
                free = None
        # (with the pitch: the same free refinement as `free`, deterministic — computed once)
        reg = free if free is not None else refine_registration(img, reg, keep_scale=keep)
        if keep and scale is not None:
            reg.scale = scale
        elif reg.scale is not None and reg.scale.source == "registration":
            reg.scale = Scale(reg.scale.um_per_px, "pitch", "the registration's least-squares fit to the design "
                              "positions of the features it found " + reg.method.split(";")[-1].strip(), None)
        if "pitch" in sc and scale_mode in ("auto", "pitch"):
            p = sc["pitch"]
            det = {d.feature_id: d for d in detect_features(img, reg)}
            pts = [det[i].centre_px if i in det and det[i].confidence >= 0.4 else (float("nan"),) * 2
                   for i in p["features"]]
            try:
                ps = scale_from_pitch(img, pts, float(p["pitch_um"]))
                ps.detail += f" ({', '.join(p['features'])})"
                ratio = ps.um_per_px / reg.um_per_px
                reg = Registration(reg.view, reg.scale_px_per_mm / ratio, reg.rotation_deg, reg.translation_px,
                                   reg.flip_y, reg.anchors, reg.rms_px, reg.feature_map, ps,
                                   reg.method + f"; scale from the pitch of {', '.join(p['features'])}", reg.tilt_deg)
                reg = refine_registration(img, reg, keep_scale=True)
                reg.scale = ps
            except ValueError as e:
                notes.append(f"pitch scale: {e}")
        elif scale_mode == "pitch" and "pitch" not in sc:
            if reg.scale is not None and reg.scale.source == "registration" and len(reg.method.split("refined on")) > 1:
                notes.append("--scale pitch: the scale is the registration's least-squares fit to the design positions "
                             "of the features it found (a pitch scale over all of them)")
            else:
                notes.append("--scale pitch: no pitch features in the spec and too few features for a pitch fit")
        scale_check = _pitch_cross_check(reg, scale, notes)
    elif reg.scale is None and scale is not None:
        reg.scale = scale
    detected = detect_features(img, reg)
    want = spec.get("features")
    kinds_req = spec.get("measures")
    ms = []
    feats = []
    for f in feature_map.features:
        if want is not None and f.id not in want:
            continue
        d = next((x for x in detected if x.feature_id == f.id), None)
        if want is None:
            # traces and comb pairs can be measured across a partial view; discs, pads and columns must be whole
            cut = "edge" in d.note if d is not None else False
            if d is None or not d.in_frame or (mview == "top" and d.confidence < 0.3) or \
                    (cut and f.group not in ("line", "wall", "gap", "joint", "control")):
                continue
        feats.append(f)
    meas_view = "height_map" if hm is not None else reg.view
    ref_h = None
    if meas_view == "side":                              # the angle sweep's vertical reference (the steepest column)
        cols = [f for f in feats if f.group == "angle"]
        if cols:
            ref = max(cols, key=lambda f: f.value or 0)
            m = measure(img, reg, ref, "height")
            ref_h = m.alternates.get("strand_height_um") if m.value is not None else None
    for f in feats:
        for k in kinds_for(f, meas_view):
            if kinds_req is not None and k not in kinds_req:
                continue
            opts = {"reference_height_um": ref_h} if k == "stands" else {}
            ms.append(measure(img, reg, f, k, height_map=hm, **opts))
    return ImageResult(img, view, reg.scale or scale, reg, detected, ms, hm, notes, scale_check=scale_check)


def _n_refined(reg: Registration) -> int:
    """How many features `refine_registration` fitted the registration to (0 when it did not refine)."""
    if "refined on" not in reg.method:
        return 0
    return len(reg.method.split("refined on")[-1].split(":")[-1].split(","))


def _pitch_cross_check(reg: Registration, given: Optional[Scale], notes: list) -> Optional[dict]:
    """When the scale in use is the design pitch over ≥ PITCH_SCALE_MIN_FEATURES registered features and the image
    also had another scale (a scale bar, a typed µm/px, a rough one; never metadata): both scales and their
    difference, as a note (a warning beyond SCALE_CROSSCHECK_WARN_PCT) and as a record → the dict for
    `ImageResult.scale_check`, else None."""
    used = reg.scale
    if given is None or used is None or given.source == "meta" or used.source != "pitch":
        return None
    n = _n_refined(reg)
    if n < PITCH_SCALE_MIN_FEATURES:
        return None
    diff = 100.0 * (given.um_per_px / used.um_per_px - 1.0)
    warn = abs(diff) > SCALE_CROSSCHECK_WARN_PCT
    what = {"bar": "the scale bar", "given": "the µm/px given", "feature size": "the rough scale from a feature's "
            "expected size"}.get(given.source, f"the {given.source} scale")
    notes.append(f"scale: the design pitch over {n} registered features, {used.um_per_px:.4g} µm/px; {what} "
                 f"({given.um_per_px:.4g} µm/px) is the cross-check: {diff:+.1f} %"
                 + (f" — more than {SCALE_CROSSCHECK_WARN_PCT:g} % apart: check the bar's length and its two ends"
                    if warn and given.source == "bar" else
                    (f" — more than {SCALE_CROSSCHECK_WARN_PCT:g} % apart: check {what}" if warn else "")))
    return {"used": used.source, "used_um_per_px": float(used.um_per_px), "check": given.source,
            "check_um_per_px": float(given.um_per_px), "diff_pct": round(diff, 2), "n_features": int(n),
            "warn": bool(warn)}


def _versions() -> dict:
    import numpy, scipy, skimage, PIL
    from .. import __version__
    from . import API_VERSION
    return {"ajslice": __version__, "calib_images_api": API_VERSION, "python": platform.python_version(),
            "numpy": numpy.__version__, "scipy": scipy.__version__, "scikit-image": skimage.__version__,
            "pillow": PIL.__version__}


def calibrate_images(paths: Sequence[Union[str, Path]], feature_map: FeatureMap, specs: dict,
                     out_dir: Union[str, Path], *, scale_mode: str = "auto", overwrite: bool = False,
                     sheet: str = "coupon", overlay_px: int = 1600) -> dict:
    """The CLI's pipeline: every image → analyze_image (spec = specs[file name] or specs[stem] or specs["*"] or {})
    → review_table → write_outputs (measurements.csv, overlays/*.png, provenance.json).  scale_mode "bar" | "pitch"
    | "meta" | "auto" picks the spec's scale entry of that kind.  Returns {"csv", "overlays", "provenance",
    "results", "rows"}.  Images are loaded one at a time and released after their overlay is drawn."""
    if scale_mode not in SCALE_MODES:
        raise ValueError(f"scale mode {scale_mode!r}: one of {', '.join(SCALE_MODES)}")
    out = Path(out_dir)
    if (out / "measurements.csv").exists() and not overwrite:
        raise FileExistsError(f"{out / 'measurements.csv'} exists (overwrite to replace it)")
    all_ms, overlays, prov_imgs, results = [], {}, [], []
    for p in paths:
        p = Path(p)
        spec = specs.get(p.name) or specs.get(p.stem) or specs.get("*") or {}
        img = load_image(p)
        try:
            res = analyze_image(img, feature_map, spec, scale_mode=scale_mode)
        except (ValueError, KeyError) as e:
            res = ImageResult(img, spec.get("view", "unknown"), None, None, [], [], None, [f"failed: {e}"])
        ovs = [design_overlay(res.registration, img)] + [m.overlay for m in res.measurements]
        if res.tilt is not None:
            from .tilt import tilt_overlay
            ovs.insert(1, tilt_overlay(res.tilt, feature_map, img))
        title = (f"{p.name} — {res.view}; {len(res.measurements)} measures; "
                 + (f"{res.scale.um_per_px:.3f} µm/px ({res.scale.source})" if res.scale else "no scale") + " (ours)")
        overlays[p.stem + "_overlay"] = render_overlay(img, ovs, max_px=overlay_px, title=title)
        all_ms.extend(res.measurements)
        prov_imgs.append({"file": p.name, "path": str(p.resolve()), "sha256": img.sha256, "view": res.view,
                          "scale": res.scale.as_dict() if res.scale else None,
                          "registration": res.registration.as_dict() if res.registration else None,
                          "height_map_notes": res.height_map.notes if res.height_map else None,
                          "spec": spec, "notes": res.notes, "scale_check": res.scale_check,
                          "measurements": [{"feature_id": m.feature_id, "measure": m.measure, "value": m.value,
                                            "unit": m.unit, "confidence": m.confidence, "accepted": m.is_accepted,
                                            "method": m.method, "alternates": m.alternates, "notes": m.notes,
                                            "source": m.source, "flags": m.flags}
                                           for m in res.measurements]})
        if res.tilt is not None:
            prov_imgs[-1]["tilt"] = res.tilt.as_dict()
        res.image = Image(img.path, np.zeros((1, 1, 3), np.uint8), img.sha256, img.metadata, img.name)  # release
        res.height_map = None
        results.append(res)
        del img
    rows = review_table(all_ms, feature_map=feature_map, sheet=sheet)
    prov = {"what": "ajslice calibrate-images: automatic measurements from images (ours) — review before fitting",
            "created": _dt.datetime.now().isoformat(timespec="seconds"), "feature_map": feature_map.source,
            "feature_map_notes": feature_map.notes, "scale_mode": scale_mode, "accept_confidence": 0.5,
            "images": prov_imgs, "versions": _versions(),
            "raw_data": "images were read in place and never modified (sha256 of the files as stored)"}
    paths_out = write_outputs(rows, overlays, out, provenance=prov, sheet=sheet, overwrite=overwrite)
    if any(r.tilt is not None for r in results):        # tilt views: the projection and the per-feature table
        from .tilt import write_tilt_tables
        t = write_tilt_tables(results, out)
        paths_out.update(tilt_projection=t["projection"], tilt_features=t["features"])
    paths_out.update(results=results, rows=rows)
    return paths_out


# --------------------------------------------------------------------------- #
# v1.2: calibration from ONE whole-coupon Keyence colour-map image
# --------------------------------------------------------------------------- #
#: a screenshot's overlay is semi-transparent over the optical image, so the HUE carries the height and the HSV value
#: (max of R, G, B) carries the optical darkness whatever the hue: the luminance of a blue overlay is low everywhere
#: and hides the dark deposits, so registration and the optical measures work on V [ASSUMED from the synthetic
#: renderer and the 2026-10-28 screenshots].
def _optical_view(img: Image, *, flip: bool = False) -> Image:
    v = img.pixels.max(axis=2)
    if flip:
        v = v[:, ::-1]
    px = np.ascontiguousarray(np.repeat(v[..., None], 3, axis=2))
    px.flags.writeable = False
    out = Image(img.path, px, img.sha256, img.metadata, img.name)
    g = np.ascontiguousarray(v, dtype=np.float32) / 255.0          # the grey layer, computed once (read-only)
    g.flags.writeable = False
    out.gray = lambda: g                                           # type: ignore[method-assign]
    return out


def _flipped(img: Image) -> Image:
    px = np.ascontiguousarray(img.pixels[:, ::-1])
    px.flags.writeable = False
    return Image(img.path, px, img.sha256, img.metadata, img.name)


def _layout_scale_report(reg: Registration, given: Optional[Scale]) -> list:
    notes = []
    if given is not None and reg.scale is not None:
        diff = 100.0 * (given.um_per_px / reg.um_per_px - 1.0)
        notes.append(f"scale cross-check: {given.source} {given.um_per_px:.4g} µm/px vs the layout's fit "
                     f"{reg.um_per_px:.4g} µm/px ({diff:+.1f} %)"
                     + (f" — more than {SCALE_CROSSCHECK_WARN_PCT:g} % apart: check the scale you gave"
                        if abs(diff) > SCALE_CROSSCHECK_WARN_PCT else ""))
    return notes


def _derive_stands(ms: list, fm: FeatureMap, img: Image) -> list:
    """`stands` for the angle columns on ONE top-down height map: a column stands when its tip reaches ≥ 75 % of the
    pillar with the same layer count (the vertical reference) [ASSUMED]; both heights must be accepted, else the
    row is not given.  A leaning column's tip is lower than the vertical pillar's by sin(angle), so a column that
    stands is as tall as the pillar; one that has fallen over is far lower."""
    out = []
    heights = {m.feature_id: m for m in ms if m.measure == "height" and m.value is not None}
    for f in fm.features:
        if f.group != "angle":
            continue
        m = heights.get(f.id)
        ref = next((heights[g.id] for g in fm.features if g.group == "pillar" and g.n_layers == f.n_layers
                    and g.id in heights), None)
        if m is None or ref is None:
            continue
        conf = round(0.8 * min(m.confidence, ref.confidence), 2)
        # the vertical reference reaches ref; a standing lean reaches ref × sin(angle) at least [ASSUMED]
        need = 0.75 * float(ref.value) * math.sin(math.radians(f.value or 90.0))
        stands = bool(float(m.value) >= need)
        dnotes = ["derived from heights, not seen from the side [VERIFY with a side view]"]
        # a height flagged as under-read at a pointed tip does not decide a stands either (it would feed the fit)
        under = [x.feature_id for x in (m, ref) if TIP_UNDER_READ in x.flags]
        if under:
            dnotes.append(f"{TIP_UNDER_READ}: derived from {' and '.join(under)}'s height, read low at a pointed tip "
                          "on a screenshot — left out of the fit")
        src = max((x.source for x in (m, ref) if x.source), key=lambda v: HEIGHT_SOURCE_RANK.get(v, -1), default="")
        out.append(Measurement(f.id, "stands", stands, "yes/no", conf,
                               f"top-down height map: the tip {m.value:g} µm vs {need:.0f} µm = 75 % of the "
                               f"vertical reference {ref.feature_id} ({ref.value:g} µm) × sin {f.value:g}° "
                               "[ASSUMED]", img.name, img.sha256, "height_map", Overlay(),
                               {"tip_um": m.value, "reference_um": ref.value, "needed_um": round(need, 1)},
                               dnotes, source=src, flags=[TIP_UNDER_READ] if under else []))
    return out


def calibrate_one_image(path, profile=None, *, z_range_um=None, colorbar_box=None, height_data=None,
                        um_per_px: Optional[float] = None, out_dir=None, overwrite: bool = False,
                        feature_map: Optional[FeatureMap] = None, max_rotation_deg: float = 8.0,
                        overlay_px: int = 1800) -> dict:
    """Calibration from ONE whole-coupon Keyence colour-map image (docs/CALIBRATION_IMAGES.md §8).

    path           the screenshot (read, never modified).
    profile        a ProcessProfile (→ `coupon_map(profile)`: today's layout), or None for the defaults.  Give
                   `feature_map` instead for a printed coupon's own .lsp.
    z_range_um     (bottom, top) of the colour bar's labels, typed (no OCR).  Without it, and without height_data,
                   heights are "needs the colour bar's range" — never a number.
    colorbar_box   the bar's box (x0, y0, x1, y1) px; None: found automatically.
    height_data    a Keyence height export (.csv / .tsv / .xlsx: a grid of z in µm); replaces the colour reading.
    um_per_px      the scale if known; else the image's metadata; else the coupon's own layout (registration fitted to
                   the design positions of every feature found).  The result says which.
    out_dir        measurements.csv (what `calibrate-fit` reads) + overlays + provenance.json are written there.

    Returns {"measurements", "rows", "table", "scale", "scale_source", "registration", "mirrored", "rotation_deg",
    "layout", "heights_from", "low_confidence", "notes", "csv", "overlays", "provenance", "overlay_png", "image"}.
    `table` is the GUI's list of dicts (feature_id, measure, value, unit, confidence, accepted, note, tag)."""
    from .heightdata import height_map_from_grid, read_height_grid
    from .heightmap import find_colorbar, find_map_area
    from .layout import register_layout
    notes: list = []
    p = Path(path)
    if out_dir is not None:
        o = Path(out_dir).resolve()
        if o == p.resolve().parent or p.resolve().parent in o.parents:
            raise ValueError(f"out_dir {o} is inside the image's folder {p.parent} — raw images stay untouched; "
                             "choose a processed folder beside it")
    img = load_image(p)
    fm = feature_map
    if fm is None:
        from .design import coupon_map
        fm = coupon_map(profile)
    cbox = tuple(colorbar_box) if colorbar_box is not None else find_colorbar(img)
    if cbox is None and z_range_um is not None and height_data is None:
        raise ValueError("no colour bar found in the image — give its box (colorbar_box = x0, y0, x1, y1)")
    given = None
    if um_per_px is not None:
        given = Scale(float(um_per_px), "given", f"{float(um_per_px):.4g} µm/px given", None)
    else:
        given = scale_from_metadata(img)
    # --- registration of the whole coupon from its own layout (the image, and its left-right mirror) ---
    opt = _optical_view(img)
    fit = register_layout(opt, fm, um_per_px=given.um_per_px if given else None, max_rotation_deg=max_rotation_deg)
    notes.extend(fit.notes)
    if fit.registration is None:
        res = {"measurements": [], "rows": [], "table": [], "scale": given, "scale_source": given.source if given else None,
               "registration": None, "mirrored": False, "rotation_deg": None, "layout": fit, "heights_from": None,
               "low_confidence": [], "notes": notes + ["the coupon was not found in the image: place anchors "
                                                      "(Advanced) or check that the whole coupon is in view"],
               "csv": None, "overlays": [], "provenance": None, "overlay_png": None, "image": img}
        return res
    mirrored = fit.mirrored
    work = _flipped(img) if mirrored else img
    optw = _optical_view(img, flip=mirrored)
    if mirrored:
        notes.append("the image is a LEFT-RIGHT MIRROR of the coupon's layout: measured on the mirrored copy "
                     "(the overlay is drawn on it too)")
        if cbox is not None:
            W = img.width
            cbox = (W - 1 - cbox[2], cbox[1], W - 1 - cbox[0], cbox[3])
    reg = fit.registration
    if fit.ambiguous:
        notes.append(f"the layout fit is not decisive ({fit.n_matched} features vs {fit.runner_up} for the "
                     "alternative): check the overlay, or place anchors (Advanced)")
    # refine on the actual dark centroids (free scale unless a scale was given)
    keep = given is not None
    reg2 = refine_registration(optw, reg, keep_scale=keep, search_um=120.0)
    if keep:
        notes.extend(_layout_scale_report(reg, given))
        reg2 = Registration(reg2.view, 1000.0 / given.um_per_px, reg2.rotation_deg, reg2.translation_px, reg2.flip_y,
                            reg2.anchors, reg2.rms_px, reg2.feature_map, given, reg2.method + f"; scale {given.source}",
                            reg2.tilt_deg)
        reg2 = refine_registration(optw, reg2, keep_scale=True, search_um=120.0)
        reg2.scale = given
        scale = given
    else:
        n_used = len(reg2.method.split("refined on")[-1].split(":")[-1].split(",")) if "refined on" in reg2.method else fit.n_matched
        scale = Scale(reg2.um_per_px, "layout", f"the registration's least-squares fit to the design positions of "
                                                f"{n_used} features ({reg2.um_per_px:.4g} µm/px; no scale bar or "
                                                "metadata was used)", None)
        reg2.scale = scale
    reg = reg2
    if abs(reg.rotation_deg) > max_rotation_deg + 1.0:
        notes.append(f"rotation {reg.rotation_deg:.1f}° is outside ±{max_rotation_deg:g}°: check the overlay")
    # --- heights: the export when there is one, else the colours through the bar ---
    hm = None
    heights_from = None
    mb = find_map_area(work)
    if height_data is not None:
        grid, info = read_height_grid(height_data)
        if mb is None:
            raise ValueError("no map area found in the image to lay the height data on")
        mb = (max(0.0, mb[0] - 3), max(0.0, mb[1] - 3), min(work.width - 1.0, mb[2] + 3), min(work.height - 1.0, mb[3] + 3))   # find_map_area trims 3 px
        hm = height_map_from_grid(grid, info, mb, scale.um_per_px, flip_x=mirrored, colorbar_box=cbox)
        heights_from = f"height data {Path(height_data).name}"
        notes.extend(hm.notes)
    elif z_range_um is not None:
        try:
            hm = read_height_map(work, cbox, z_range_um, map_box=mb)
        except ValueError as e:
            notes.append(f"colour reading failed: {e}")
        else:
            heights_from = f"colour bar {float(z_range_um[0]):g}–{float(z_range_um[1]):g} µm (typed)"
            notes.extend(hm.notes)
    else:
        notes.append("heights: needs the colour bar's range (type its bottom and top labels) or a height export")
    # --- measure every feature in view ---
    detected = detect_features(optw, reg)
    det = {d.feature_id: d for d in detected}
    ms: list = []
    need_range = "needs the colour bar's range (or a height export)"
    for f in fm.features:
        d = det.get(f.id)
        if d is None or not d.in_frame or d.confidence < 0.3:
            continue
        for k in kinds_for(f, "top"):
            ms.append(measure(optw, reg, f, k))
        for k in kinds_for(f, "height_map"):
            if k == "fwhm":
                continue                                  # a width: the optical layer gives it (width / edge_width)
            if hm is None:
                ms.append(Measurement(f.id, k, None, "µm", 0.0, need_range, img.name, img.sha256, "height_map",
                                      notes=[need_range]))
            else:
                ms.append(measure(optw, reg, f, k, height_map=hm))
    _adjust_for_one_image(ms, hm, scale.um_per_px)
    ms.extend(_derive_stands(ms, fm, img))
    for m in ms:
        m.image = img.name
    low = [{"feature_id": m.feature_id, "measure": m.measure, "confidence": m.confidence,
            "value": m.value, "why": "; ".join(m.notes) or m.method, "zoom": _zoom_hint(m)}
           for m in ms if (m.value is not None and not m.is_accepted)
           or (m.value is None and m.notes and need_range not in m.notes)]
    rows = review_table(ms, feature_map=fm, sheet="coupon")
    ovs = [design_overlay(reg, optw), _feature_boxes(detected, ms)]
    title = (f"{p.name}: whole coupon, {len(ms)} measures; {scale.um_per_px:.3f} µm/px ({scale.source}); "
             f"rotation {reg.rotation_deg:+.2f}°" + ("; mirrored" if mirrored else "") + " (ours)")
    png = render_overlay(work, ovs, max_px=overlay_px, title=title)
    table = _table(ms, det)
    out = {"measurements": ms, "rows": rows, "table": table, "scale": scale, "scale_source": scale.source,
           "registration": reg, "mirrored": mirrored, "rotation_deg": reg.rotation_deg, "layout": fit,
           "heights_from": heights_from, "low_confidence": low, "notes": notes, "csv": None, "overlays": [],
           "provenance": None, "overlay_png": png, "overlay_k": min(1.0, float(overlay_px) / max(work.width, work.height)),
           "image": img}
    out["_prov"] = {"what": "ajslice calibrate-images --one: automatic measurements from ONE whole-coupon "
                            "colour-map image (ours) — review before fitting",
                    "created": _dt.datetime.now().isoformat(timespec="seconds"), "feature_map": fm.source,
                    "image": {"file": p.name, "path": str(p.resolve()), "sha256": img.sha256},
                    "scale": scale.as_dict(), "registration": reg.as_dict(), "mirrored": mirrored,
                    "layout_fit": {"matched": fit.n_matched, "of": fit.n_features, "runner_up": fit.runner_up,
                                   "rms_um": fit.rms_um, "ambiguous": fit.ambiguous},
                    "heights_from": heights_from, "z_range_um": list(z_range_um) if z_range_um else None,
                    "height_data": str(height_data) if height_data else None, "notes": notes,
                    "low_confidence": low, "versions": _versions(), "accept_confidence": 0.5,
                    "raw_data": "the image was read in place and never modified (sha256 of the file as stored)"}
    out["feature_map"] = fm
    out["_overlay_name"] = p.stem + "_overlay"
    out["_image_dir"] = str(p.resolve().parent)
    if out_dir is not None:
        write_one_image(out, out_dir, overwrite=overwrite)
    out["image"] = Image(img.path, np.zeros((1, 1, 3), np.uint8), img.sha256, img.metadata, img.name)   # release
    return out


def _adjust_for_one_image(ms: list, hm, um_per_px: float) -> None:
    """Two confidence rules specific to ONE whole-coupon image at ≤ ~8 µm/px [ASSUMED] (ours):
    - a gap pair's `open` (yes/no) takes the confidence of its `opening` reading: the stock `open` penalty assumes
      ≥ 6 px per 10 µm (≤ 1.7 µm/px), which a whole-coupon image never reaches, but an opening measured at 5 or more
      pixels is plainly open;
    - a colour-read height within 1 % of the bar's span cannot be told from the substrate (one hue step): shown, never
      auto-accepted.  A height export has no such limit."""
    by = {(m.feature_id, m.measure): m for m in ms}
    for m in ms:
        if m.measure == "open" and m.value is True:
            o = by.get((m.feature_id, "opening"))
            if o is not None and o.value is not None:
                m.confidence = round(max(m.confidence, 0.9 * o.confidence), 2)
                m.notes.append(f"confidence follows the opening's ({o.confidence:.2f}): a whole-coupon image "
                               "cannot show a 10 µm gap, but this one was measured")
        if m.view == "height_map" and m.value is not None and hm is not None and not isinstance(m.value, bool) \
                and m.measure in ("height", "thickness") and hm.colorbar_box_px != (0.0, 0.0, 0.0, 0.0):
            span = float(hm.z_range_um[1] - hm.z_range_um[0])
            if abs(float(m.value)) < 0.01 * span:
                m.confidence = min(m.confidence, 0.4)
                m.notes.append(f"{m.value:g} µm is within 1 % of the colour bar's {span:g} µm span: one hue step, "
                               "not told from the substrate — use a height export or a zoomed map")


def _feature_boxes(detected: list, ms: list) -> Overlay:
    """Clean overlay for a whole-coupon image: a box per measured feature, cyan when every value was accepted,
    orange when some value is low-confidence or missing (the values themselves are in the table)."""
    ov = Overlay()
    bad = {m.feature_id for m in ms if not m.is_accepted and not (m.value is None and "colour bar" in " ".join(m.notes))}
    have = {m.feature_id for m in ms}
    for d in detected:
        if d.feature_id in have and d.in_frame:
            ov.boxes.append((tuple(d.bbox_px), "#FF8F00" if d.feature_id in bad else "#00B8D4", ""))
    return ov


def write_one_image(res: dict, out_dir, *, overwrite: bool = False) -> dict:
    """Write a `calibrate_one_image` result: measurements.csv (rebuilt from the CURRENT measurements, so a value
    unticked or typed in the review is honoured), the overlay PNG and provenance.json.  Refuses an out_dir that is
    the image's folder or inside it.  Updates and returns `res` (csv / overlays / provenance / rows)."""
    out = Path(out_dir).resolve()
    imgdir = Path(res["_image_dir"]).resolve()
    if out == imgdir or imgdir in out.parents:
        raise ValueError(f"out_dir {out} is inside the image's folder {imgdir} — raw images stay untouched; "
                         "choose a processed folder beside it")
    ms = res["measurements"]
    rows = review_table(ms, feature_map=res["feature_map"], sheet="coupon")
    prov = dict(res["_prov"])
    prov["measurements"] = [{"feature_id": m.feature_id, "measure": m.measure, "value": m.value, "unit": m.unit,
                             "confidence": m.confidence, "accepted": m.is_accepted, "method": m.method,
                             "alternates": m.alternates, "notes": m.notes, "source": m.source, "flags": m.flags}
                            for m in ms]
    w = write_outputs(rows, {res["_overlay_name"]: res["overlay_png"]}, out, provenance=prov, sheet="coupon",
                      overwrite=overwrite)
    res.update(rows=rows, csv=w["csv"], overlays=w["overlays"], provenance=w["provenance"])
    return res


def _zoom_hint(m) -> str:
    if TIP_UNDER_READ in m.flags:
        return "a tilt view or exported height data of this feature (its pointed tip reads low on a screenshot)"
    g = {"width": "a zoomed top view of this line", "opening": "a zoomed top view of this gap pair",
         "open": "a zoomed top view of this gap pair", "turn_gap": "a zoomed top view of this pad",
         "height": "a zoomed height map of this feature", "thickness": "a zoomed height map of this pad"}
    return g.get(m.measure, "a zoomed image of this feature")


def _table(ms: list, det: Optional[dict] = None) -> list:
    """The GUI's rows: one per measurement (value, confidence, the feature's box in the overlay image, a note)."""
    t = []
    for m in ms:
        d = (det or {}).get(m.feature_id)
        box = tuple(d.bbox_px) if d is not None else None
        tag = ("accepted" if m.is_accepted else ("needs the colour bar's range" if m.value is None and
                                                 "colour bar" in " ".join(m.notes) else
                                                 ("low confidence" if m.value is not None else "not measured")))
        t.append({"feature_id": m.feature_id, "measure": m.measure, "value": m.value, "unit": m.unit,
                  "confidence": m.confidence, "accepted": m.is_accepted, "tag": tag, "box": box,
                  "note": (m.notes[0] if m.notes else m.method)})
    return t


__all__ = ["SCALE_MODES", "analyze_image", "calibrate_images", "calibrate_one_image", "design_overlay", "write_one_image"]
