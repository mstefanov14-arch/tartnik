"""
ajslice.calib_images.review — the review table and the outputs.

`review_table` turns measurements into rows of the coupon's measurement sheet (`calibration.SHEET_COLUMNS`, or the
joint coupon's `joint_coupon.SHEET_COLUMNS`) with `notes` = "from <file> (<method>, confidence <c>)" and `source` =
what the value was read from.  Only ACCEPTED measurements fill `measured` (auto: confidence ≥ 0.5 and no
"tip under-read" flag; the review can accept / edit / reject each); a measurement below 0.5, or a flagged one, is
shown in the notes ("not accepted …", "left out of the fit …") with `measured` left blank, so `calibrate-fit` never
uses it silently.
`write_outputs` writes measurements.csv (`calibrate-fit DIR/measurements.csv` works unchanged), overlays/*.png and
provenance.json (image SHA-256, scale source, anchors, versions) into the output folder — never next to raw images
unless the user chose that folder.
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

from .types import ACCEPT_CONFIDENCE, SHEET_MEASURE, TIP_UNDER_READ, FeatureMap, Image, Measurement, Overlay
from ..calibration import HEIGHT_SOURCE_RANK, SOURCE_RANKED_MEASURES

#: extra columns after the sheet's own (calibrate-fit ignores them)
EXTRA_COLUMNS = ["confidence", "accepted", "auto_value", "source_image"]
#: measures with no row in the sheet → extra rows (calibrate-fit reads only its own group / measure pairs)
_GROUP_OF = {}


def _sheet_columns(sheet: str) -> list:
    if sheet == "joint":
        from ..joint_coupon import SHEET_COLUMNS
    else:
        from ..calibration import SHEET_COLUMNS
    return list(SHEET_COLUMNS)


def _fmt(v, unit: str) -> str:
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{x:.1f}" if unit == "°" else (f"{x:.2f}" if abs(x) < 20 else f"{x:.1f}")


def _note(m: Measurement, accepted: bool) -> str:
    tag = "" if accepted else (f"LEFT OUT OF THE FIT ({TIP_UNDER_READ}) — " if m.accepted is None and TIP_UNDER_READ
                               in m.flags else
                               "NOT ACCEPTED (confidence below 0.5) — " if m.confidence < ACCEPT_CONFIDENCE
                               else "REJECTED in review — ")
    val = _fmt(m.value, m.unit)
    extra = f"; {'; '.join(m.notes)}" if m.notes else ""
    return (f"{tag}from {m.image or 'image'} ({m.method}, confidence {m.confidence:.2f})"
            + ("" if accepted else f": auto value {val} {m.unit}") + extra + " (ours)")


def sheet_measure_for(group: str, kind: str) -> Optional[str]:
    """The sheet's measure name a measure kind fills for a group (None: an extra row)."""
    return SHEET_MEASURE.get((group, kind))


def review_table(measurements: Sequence[Measurement], *, feature_map: Optional[FeatureMap] = None,
                 sheet: str = "coupon", include_blank: bool = True) -> list:
    """Rows for the measurement sheet: one per sheet row of the feature map (blank where nothing was measured, if
    include_blank), filled from the best accepted measurement of that (feature, measure) — several images of one
    feature: the highest confidence wins, the others are listed in the notes — plus EXTRA rows for measures the sheet
    has no row for (edge_width, length, pad_diameter, turn_gap, opening).  Keys: the sheet's columns + EXTRA_COLUMNS."""
    cols = _sheet_columns(sheet)
    groups = {f.id: f.group for f in (feature_map.features if feature_map else [])}
    base_rows = [dict(r) for r in (feature_map.sheet_rows if feature_map else [])]
    by_key: dict = {}
    extras: dict = {}
    for m in measurements:
        if m.value is None and m.edited_value is None:
            g = groups.get(m.feature_id, "")
            sm = sheet_measure_for(g, m.measure)
            key = (m.feature_id, sm or m.measure)
            (by_key if sm else extras).setdefault(key, []).append(m)
            continue
        g = groups.get(m.feature_id) or m.alternates.get("group", "")
        sm = sheet_measure_for(g, m.measure)
        if m.measure == "diameter" and g == "pillar" and m.view == "top":
            sm = None                                   # a top view sees the footprint, not the shaft
        key = (m.feature_id, sm if sm else m.measure)
        (by_key if sm else extras).setdefault(key, []).append(m)
    out = []
    seen = set()
    for r in base_rows:
        key = (r["feature_id"], r["measure"])
        ms = by_key.get(key, [])
        seen.add(key)
        row = {c: r.get(c, "") for c in cols}
        row.update({c: "" for c in EXTRA_COLUMNS})
        if ms:
            _fill(row, ms, r.get("notes", ""))
        elif not include_blank:
            continue
        out.append(row)
    # measurements for sheet rows the map does not list (e.g. no feature map given)
    for key, ms in list(by_key.items()):
        if key in seen:
            continue
        m = ms[0]
        row = {c: "" for c in cols + EXTRA_COLUMNS}
        row.update(feature_id=m.feature_id, group=groups.get(m.feature_id, ""), measure=key[1], unit=m.unit)
        _fill(row, ms, "")
        out.append(row)
    for (fid, kind), ms in extras.items():
        m = ms[0]
        row = {c: "" for c in cols + EXTRA_COLUMNS}
        f = feature_map.get(fid) if feature_map and fid in groups else None
        row.update(feature_id=fid, group=groups.get(fid, ""), measure=kind, unit=m.unit,
                   n_layers=str(f.n_layers) if f else "", design=f.design if f else "")
        _fill(row, ms, "extra row (not in the sheet; calibrate-fit ignores it)")
        out.append(row)
    return out


def _rank(m: Measurement) -> tuple:
    """The order in which readings of one sheet row win: a height or a lean from a better-ranked source first
    (exported height data, then a tilt view, a side view, a screenshot: `calibration.HEIGHT_SOURCE_RANK`), then the
    higher confidence.  Other measures: the confidence alone, as before."""
    if m.measure in SOURCE_RANKED_MEASURES:
        return (HEIGHT_SOURCE_RANK.get(m.source, len(HEIGHT_SOURCE_RANK)), -m.confidence)
    return (0, -m.confidence)


def _fill(row: dict, ms: list, base_note: str) -> None:
    acc = [m for m in ms if m.is_accepted and m.final_value is not None]
    pool = sorted(acc or ms, key=_rank)
    best = pool[0]
    accepted = bool(acc)
    row["measured"] = _fmt(best.final_value, best.unit) if accepted else ""
    row["source"] = best.source
    parts = [_note(best, accepted)]
    for m in sorted(ms, key=_rank):
        if m is best:
            continue
        tip = f", {TIP_UNDER_READ}" if TIP_UNDER_READ in m.flags else ""
        parts.append(f"also {m.image}{f' ({m.source}{tip})' if m.source else ''}: {_fmt(m.final_value, m.unit)} "
                     f"{m.unit} (confidence {m.confidence:.2f}{'' if m.is_accepted else ', not accepted'})")
    if best.edited_value is not None:
        parts.insert(0, f"edited in review (auto {_fmt(best.value, best.unit)})")
    if base_note:
        parts.append(f"sheet: {base_note}")
    row["notes"] = " | ".join(parts)
    row["confidence"] = f"{best.confidence:.2f}"
    row["accepted"] = "yes" if accepted else "no"
    row["auto_value"] = _fmt(best.value, best.unit)
    row["source_image"] = best.image
    if not row.get("unit"):
        row["unit"] = best.unit


def _font(size: int):
    """DejaVu Sans (shipped with matplotlib: has µ, Ø, °), else Pillow's default."""
    from PIL import ImageFont
    try:
        from matplotlib import font_manager
        return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    except Exception:
        pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                                   # Pillow < 10.1
        return ImageFont.load_default()


def render_overlay(img: Image, overlays: Union[Overlay, Sequence[Overlay]], *, max_px: int = 1600,
                   title: str = "") -> bytes:
    """PNG bytes of the image with the overlay geometry drawn on it (downsampled to max_px on the long side)."""
    from PIL import Image as PILImage, ImageDraw
    ovs = [overlays] if isinstance(overlays, Overlay) else list(overlays)
    k = min(1.0, float(max_px) / max(img.width, img.height))
    pil = PILImage.fromarray(np.asarray(img.pixels)).convert("RGB")
    if k < 1.0:
        pil = pil.resize((int(round(img.width * k)), int(round(img.height * k))), PILImage.LANCZOS)
    d = ImageDraw.Draw(pil)
    lw = max(1, int(round(2 * max(k, 0.5))))
    f_small, f_big = _font(max(11, int(18 * k + 4))), _font(max(13, int(24 * k + 6)))
    P = lambda p: (float(p[0]) * k, float(p[1]) * k)
    placed: list = []
    for ov in ovs:
        for (x0, y0, x1, y1), col, lab in ov.boxes:
            d.rectangle([P((x0, y0)), P((x1, y1))], outline=col, width=lw)
            if lab:
                d.text(P((x0, y0 - 22 / max(k, 0.3))), lab, fill=col, font=f_small)
        for pts, col, lab in ov.polylines:
            if len(pts) >= 2:
                d.line([P(p) for p in pts], fill=col, width=lw)
        for p0, p1, col, lab in ov.lines:
            d.line([P(p0), P(p1)], fill=col, width=lw)
        for c, r, col, lab in ov.circles:
            cx, cy = P(c)
            rr = float(r) * k
            d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=col, width=lw)
            if lab:
                d.text((cx + rr * 0.72, cy - rr * 0.72 - 14), lab, fill=col, font=f_small)
        for p, col, lab in ov.points:
            x, y = P(p)
            d.ellipse([x - 2.5, y - 2.5, x + 2.5, y + 2.5], fill=col)
        for p, txt, col in ov.text:
            x, y = P(p)
            x = min(max(4.0, x), pil.width - 8.0 * len(txt) - 4)
            y = min(max(4.0, y), pil.height - 24.0)
            tw, th = 7.5 * len(txt), 18.0
            for _ in range(8):                           # move down until clear of the labels already drawn
                if not any(x < bx + bw and bx < x + tw and y < by + bh and by < y + th for bx, by, bw, bh in placed):
                    break
                y += th
            placed.append((x, y, tw, th))
            d.text((x + 1, y + 1), txt, fill="#000000", font=f_small)
            d.text((x, y), txt, fill=col, font=f_small)
    if title:
        d.rectangle([0, 0, pil.width, 30], fill="#101418")
        d.text((8, 5), title, fill="#FFFFFF", font=f_big)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue()


def rows_csv(rows: Sequence[dict], sheet: str = "coupon") -> str:
    cols = _sheet_columns(sheet) + EXTRA_COLUMNS
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c, "") for c in cols})
    return buf.getvalue()


def write_outputs(rows: Sequence[dict], overlays: dict, out_dir: Union[str, Path], *,
                  provenance: Optional[dict] = None, sheet: str = "coupon", overwrite: bool = False) -> dict:
    """Write measurements.csv (+ the sheet's columns order), overlays/<name>.png ({name: PNG bytes}) and
    provenance.json into out_dir → {"csv": path, "overlays": [paths], "provenance": path}.  Refuses to write into a
    folder that already holds a measurements.csv unless overwrite."""
    out = Path(out_dir)
    csv_p = out / "measurements.csv"
    if csv_p.exists() and not overwrite:
        raise FileExistsError(f"{csv_p} exists (overwrite to replace it)")
    out.mkdir(parents=True, exist_ok=True)
    csv_p.write_text(rows_csv(rows, sheet), encoding="utf-8")
    ov_dir = out / "overlays"
    paths = []
    if overlays:
        ov_dir.mkdir(exist_ok=True)
        for name, png in overlays.items():
            p = ov_dir / (Path(str(name)).stem + ".png")
            p.write_bytes(png)
            paths.append(str(p))
    prov_p = out / "provenance.json"
    prov = dict(provenance or {})
    prov.setdefault("outputs", {"csv": csv_p.name, "overlays": [Path(p).name for p in paths]})
    prov_p.write_text(json.dumps(prov, indent=1, ensure_ascii=False, default=_json_default), encoding="utf-8")
    return {"csv": str(csv_p), "overlays": paths, "provenance": str(prov_p)}


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


__all__ = ["EXTRA_COLUMNS", "render_overlay", "review_table", "rows_csv", "sheet_measure_for", "write_outputs"]
