"""
ajslice.gui.calib_extra — what the calibration page shows for two more inputs, without Qt (the work itself is done by
`ajslice.calib_images.tilt` and `ajslice.calib_images.heightdata`; docs/CALIBRATION_IMAGES.md §9):

* a TILT VIEW: an image taken from above at a tilt, solved from the design's own grid of bases.  Its points come from a
  picks file (one row per column: feature id, base x y, tip x y in pixels) or from three base anchors placed on the
  image (the bases and tips are then found on the image, shown for review and left unticked).  Here: what a picks
  file holds in one line, the rows that belong to one image, the spec the image route reads, the tilt table's rows;
* a HEIGHT EXPORT read on its own (no screenshot): its own sample pitch from the file's header, or the pitch typed when
  the file has none (a scale is never guessed); a preview drawn from the grid; the result shaped for the page's simple
  flow (the sheet written with `write_one_image`) and for its several-images flow (an `ImageResult`).

Every value is the program's own estimate; the files are read in place and never changed.
"""
from __future__ import annotations

import datetime as _dt
import math
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

#: the label every height read from a height export carries (the screenshot's is calib_page.HEIGHT_BASIS)
HEIGHT_BASIS_NATIVE = "from the local substrate (height data)"
#: the line the page shows beside a height export: the instrument's own file format is not read yet
INSTRUMENT_NOTE = "The height instrument's own export format is not supported yet: use its CSV or Excel grid."
#: the overlay picture's long side for a height export on its own (as the one-image flow's)
EXPORT_OVERLAY_PX = 1800
#: the view an entry of the several-images flow has when it is a height export, not an image
EXPORT_VIEW = "height_data"


# --------------------------------------------------------------------------- #
# tilt views
# --------------------------------------------------------------------------- #
def read_picks_file(path) -> list:
    """The picked points of a picks file (`calib_images.tilt.read_picks`); ValueError names what is missing."""
    from ..calib_images.tilt import read_picks
    return read_picks(path)


def picks_images(picks: Sequence) -> list:
    """The image names a picks file's rows give (in first-seen order); rows naming no image are left out."""
    out: list = []
    for p in picks:
        if p.image and p.image not in out:
            out.append(p.image)
    return out


def picks_for(picks: Sequence, image_name: str, rows_for: Optional[str] = None) -> list:
    """The rows of one image: those naming `rows_for` when the user chose whose rows to use (a file written for the same
    image under another name), else those naming this image (file name or stem) and the rows that name no image."""
    from ..calib_images.tilt import picks_for_image
    if rows_for:
        stem = Path(rows_for).stem
        return [p for p in picks if p.image == rows_for or (p.image and Path(p.image).stem == stem)]
    return picks_for_image(picks, image_name)


def picks_note(picks: Sequence, image_name: str, rows_for: Optional[str] = None, file_name: str = "") -> tuple:
    """(one line, the whole story) of what a picks file holds for this image."""
    mine = picks_for(picks, image_name, rows_for)
    tips = sum(1 for p in mine if p.tip_px is not None)
    names = picks_images(picks)
    head = f"{file_name}: " if file_name else ""
    if mine:
        line = f"{head}{len(mine)} bases for this image, {tips} with a tip"
    elif names:
        line = f"{head}no rows name this image: choose whose rows to use"
    else:
        line = f"{head}no rows"
    full = (f"{len(picks)} rows in the file" + (f", for {len(names)} image(s): {', '.join(names)}" if names else
                                                 ", naming no image (every row applies to every image)")
            + f". For this image: {len(mine)} bases, {tips} with a tip"
            + (f" (the rows of {rows_for})" if rows_for else "")
            + ". Pixels: x right, y down, from the top-left corner.")
    return line, full


def tilt_spec(entry_tilt: dict, image_name: str, anchors: Sequence = ()) -> dict:
    """The image route's spec for a tilt view ("view": "tilt"): the picks of this image (read from the file now), the
    base anchors placed on the image, and whether to find points on the image too."""
    spec: dict = {"view": "tilt"}
    path = (entry_tilt or {}).get("picks")
    if path:
        rows = picks_for(read_picks_file(path), image_name, entry_tilt.get("rows_for"))
        spec["picks"] = [{"id": p.feature_id, "base": list(p.base_px),
                          "tip": list(p.tip_px) if p.tip_px is not None else None} for p in rows]
    if anchors:
        spec["anchors"] = [{"img": [float(v) for v in a["img"]], "design": a["design"]} for a in anchors
                           if a.get("img") != "auto"]
    if (entry_tilt or {}).get("detect"):
        spec["detect"] = True
    return spec


def tilt_summary(res) -> str:
    """One line: the tilt with its random spread, the scale, the grid's rms and how many bases set it."""
    pr = res.projection
    return (f"Tilt {pr.beta_deg:.1f}° ± {res.beta_sd_deg:.1f}° from the normal · {pr.um_per_px:.3g} µm/px · grid rms "
            f"{pr.rms_px:.1f} px over {pr.n_points} bases (est.)")


def tilt_details(res) -> str:
    """The whole story behind the summary (its tooltip)."""
    pr = res.projection
    s = res.settings
    return (f"Solved from {pr.n_points} bases of the design's grid: tilt {pr.beta_deg:.2f}° from the substrate normal "
            f"(random spread ± {res.beta_sd_deg:.2f}°), azimuth {pr.azimuth_deg:.1f}°, {pr.scale_px_per_um:.4f} px "
            f"per µm across the tilt axis, grid rms {pr.rms_px:.2f} px; the vertical from {pr.vertical_from}. Spread "
            f"of each value: the grid resampled, the tilt ± {s.get('beta_band_deg', 0):g}°, the pixel aspect ± "
            f"{s.get('aspect_pct', 0):g} %. Orthographic view, square pixels, flat substrate [ASSUMED]."
            + ("".join(f" {n}." for n in pr.notes)))


def _num(v, nd=0) -> str:
    return "—" if v is None or not math.isfinite(float(v)) else f"{float(v):.{nd}f}"


def tilt_rows(res) -> list:
    """One row per column measured on the view: its rise and lean with their spreads, how its points were found and
    its confidence (the tilt table)."""
    out = []
    for f in res.features:
        out.append({"feature_id": f.feature_id, "column": f.column,
                    "rise": f"{_num(f.rise_um.value)} µm", "lean": f"{_num(f.lean_deg.value, 1)}°",
                    "spread": (f"−{_num(f.rise_um.lo)} / +{_num(f.rise_um.hi)} µm · "
                               f"−{_num(f.lean_deg.lo, 1)} / +{_num(f.lean_deg.hi, 1)}°"),
                    "points": f.points, "confidence": float(f.confidence), "notes": list(f.notes)})
    return out


# --------------------------------------------------------------------------- #
# a height export on its own
# --------------------------------------------------------------------------- #
def probe_height_export(path) -> dict:
    """What a height export holds, read once: {"file", "samples" (columns, rows), "pitch_um" (x, y) or None,
    "pitch_note", "unit_note", "instrument" (the instrument's own format was recognised), "grid"}.  The pitch comes from
    the instrument's format or the file's header — never guessed.  Raises ValueError for a file that holds no grid."""
    from ..calib_images import heightdata as HD
    p = Path(path)
    got = HD.read_instrument_export(p)
    if got is not None:
        grid, info = got
        pitch = tuple(float(v) for v in info["pitch_um"])
        pnote = str(info.get("pitch_note", "from the instrument's format"))
        znote = str(info.get("unit_note", "µm"))
    else:
        grid, info = HD.read_height_grid(p)
        hdr = list(info.get("header_all") or info.get("header") or [])
        pitch, pnote, plines = HD.pitch_from_header(hdr)
        znote = HD.z_unit_from_header(hdr, skip=plines)[1]
    grid = np.asarray(grid, float)
    return {"file": p.name, "samples": (int(grid.shape[1]), int(grid.shape[0])),
            "pitch_um": tuple(pitch) if pitch is not None else None, "pitch_note": pnote, "unit_note": znote,
            "instrument": got is not None, "grid": grid}


def scale_text(probe: dict, typed_um: Optional[float] = None) -> str:
    """The export's scale in words: its own pitch, or the pitch typed, or that one is needed."""
    w, h = probe["samples"]
    if probe.get("pitch_um") is not None:
        px, py = probe["pitch_um"]
        pitch = f"{px:.4g} µm" if abs(px - py) < 1e-9 else f"{px:.4g} × {py:.4g} µm"
        return f"{w} × {h} samples, {pitch} per sample (the file's own)"
    if typed_um:
        return f"{w} × {h} samples, {typed_um:.4g} µm per sample (typed)"
    return f"{w} × {h} samples: the file gives no pitch — type it"


def needs_pitch(probe: Optional[dict], typed_um: Optional[float]) -> bool:
    """True while the export has no pitch of its own and none is typed (nothing is measured then)."""
    return probe is not None and probe.get("pitch_um") is None and not (typed_um and typed_um > 0)


def preview_image(path, probe: dict):
    """The export drawn as an image (levelled, high = dark, as `heightdata.height_image` draws it) for the canvas,
    before it is measured: no pitch is needed to draw it."""
    from ..calib_images.heightdata import height_image
    from ..calib_images.scale import sha256_file
    from ..calib_images.types import HeightMap
    z = np.asarray(probe["grid"], np.float32)
    valid = np.isfinite(z)
    fin = z[valid]
    zr = (float(fin.min()), float(fin.max())) if fin.size else (0.0, 1.0)
    H, W = z.shape
    hm = HeightMap(z, valid, (0.0, 0.0, float(W - 1), float(H - 1)), (0.0, 0.0, 0.0, 0.0), zr, np.zeros((2, 3)),
                   np.array(zr, float), np.zeros_like(z), [], source="native", pitch_um=probe.get("pitch_um"))
    p = Path(path)
    return height_image(hm, name=p.name, sha256=sha256_file(p))


def _own_pitch(probe: Optional[dict], typed_um: Optional[float]) -> Optional[float]:
    """The pitch to pass: None when the file has its own (it is used), else the one typed."""
    if probe is not None and probe.get("pitch_um") is not None:
        return None
    return float(typed_um) if typed_um else None


def measure_export(path, feature_map, *, probe: Optional[dict] = None, typed_um: Optional[float] = None):
    """A height export on its own as the several-images flow's `ImageResult`: the export drawn as an image (its mirror
    copy when the design was found mirrored), the registration at the export's pitch, every feature's height from the
    file (`source` "native")."""
    from ..calib_images import heightdata as HD
    from ..calib_images.scale import sha256_file
    from ..calib_images.types import ImageResult
    p = Path(path)
    res = HD.calibrate_height_export(p, feature_map, None, pitch_um=_own_pitch(probe, typed_um))
    img = HD.height_image(res["height_map"], name=p.name, sha256=sha256_file(p))
    ir = ImageResult(img, EXPORT_VIEW, res["scale"], res["registration"], [], list(res["measurements"]),
                     res["height_map"], list(res["notes"]))
    return ir


def one_export_result(path, feature_map, *, probe: Optional[dict] = None, typed_um: Optional[float] = None) -> dict:
    """A height export on its own for the simple flow: the same keys as `calibrate_one_image` gives (the table, the
    overlay picture and its thumbnails, the low-confidence list), so the page shows it the same way and
    `write_one_image` writes its sheet, overlay and provenance (never into the export's folder)."""
    from ..calib_images import heightdata as HD
    from ..calib_images.pipeline import _feature_boxes, _table, _versions, _zoom_hint, design_overlay
    from ..calib_images.register import detect_features
    from ..calib_images.review import render_overlay, review_table
    from ..calib_images.scale import sha256_file
    p = Path(path)
    own = _own_pitch(probe, typed_um)
    res = HD.calibrate_height_export(p, feature_map, None, pitch_um=own)
    notes = list(res["notes"])
    sha = sha256_file(p)
    img = HD.height_image(res["height_map"], name=p.name, sha256=sha)
    reg = res["registration"]
    sc = res["scale"]
    how = "typed" if own else "the file's own"
    out = {"kind": "height_export", "measurements": list(res["measurements"]), "rows": [], "table": [],
           "scale": sc, "scale_source": f"{how} pitch", "registration": reg, "mirrored": bool(res["mirrored"]),
           "rotation_deg": reg.rotation_deg if reg is not None else None,
           "heights_from": f"height data {p.name} on its own", "low_confidence": [], "notes": notes, "csv": None,
           "overlays": [], "provenance": None, "overlay_png": None, "overlay_k": 1.0, "image": img,
           "feature_map": feature_map, "_overlay_name": p.stem + "_overlay", "_image_dir": str(p.resolve().parent),
           "height_map": res["height_map"]}
    if reg is None:
        return out
    ms = out["measurements"]
    det = {d.feature_id: d for d in detect_features(img, reg)}
    title = (f"{p.name}: height data read on its own, {len(ms)} measures; {sc.um_per_px:.4g} µm per sample ({how}); "
             f"rotation {reg.rotation_deg:+.2f}°" + ("; mirrored" if res["mirrored"] else "") + " (est.)")
    out["overlay_png"] = render_overlay(img, [design_overlay(reg, img), _feature_boxes(list(det.values()), ms)],
                                        max_px=EXPORT_OVERLAY_PX, title=title)
    out["overlay_k"] = min(1.0, float(EXPORT_OVERLAY_PX) / max(img.width, img.height))
    out["table"] = _table(ms, det)
    out["rows"] = review_table(ms, feature_map=feature_map, sheet="coupon")
    out["low_confidence"] = [{"feature_id": m.feature_id, "measure": m.measure, "confidence": m.confidence,
                              "value": m.value, "why": "; ".join(m.notes) or m.method, "zoom": _zoom_hint(m)}
                             for m in ms if m.value is not None and not m.is_accepted]
    hm = res["height_map"]
    out["_prov"] = {"what": "Tartnik desktop app — heights from a height export read on its own, with its own scale: "
                            "automatic measurements by the program, reviewed in the app",
                    "created": _dt.datetime.now().isoformat(timespec="seconds"), "feature_map": feature_map.source,
                    "height_data": {"file": p.name, "path": str(p.resolve()), "sha256": sha,
                                    "samples": [int(hm.z_um.shape[1]), int(hm.z_um.shape[0])],
                                    "pitch_um": list(hm.pitch_um), "pitch": how},
                    "scale": sc.as_dict(), "registration": reg.as_dict(), "mirrored": bool(res["mirrored"]),
                    "heights_from": out["heights_from"], "notes": notes, "low_confidence": out["low_confidence"],
                    "versions": _versions(), "accept_confidence": 0.5,
                    "raw_data": "the export was read in place and never modified (sha256 of the file as stored)"}
    return out


__all__ = ["EXPORT_VIEW", "HEIGHT_BASIS_NATIVE", "INSTRUMENT_NOTE", "measure_export", "needs_pitch",
           "one_export_result", "picks_for", "picks_images", "picks_note", "preview_image", "probe_height_export",
           "read_picks_file", "scale_text", "tilt_details", "tilt_rows", "tilt_spec", "tilt_summary"]
