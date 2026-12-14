"""
ajslice.calib_images.heightdata — a Keyence height EXPORT (CSV / TSV / Excel: a grid of z values) read back as a
HeightMap, replacing the colour reading when it exists (v1.2: the Excel export, when one can be made).

The grid's size is read from the file; its pixel pitch follows from the image: the grid covers the screenshot's map
area, so pitch = (map width in px × µm per px) / (grid columns).  Equal size → one sample per pixel; a different size
with the SAME aspect → resampled onto the map pixels (bilinear); a different aspect → refused (it is not this map).
Units: µm `[ASSUMED]` unless a header line names mm or nm.  Empty cells, "-" and "nan" are invalid (NaN), never 0.
The levelling against the local substrate ring still happens in the measure step (the spacer is
not flat), so an export's absolute z and tilt do not matter.

A STANDALONE export (no screenshot): `read_height_export` reads the grid with its OWN scale — the sample pitch (x, y)
and the z unit from the file's header (`PITCH_KEYS`, `Z_UNIT_KEYS`), or the pitch given by the caller — into a
`HeightMap` whose pixels are its samples; no colour is read.  A pitch is never guessed: a file whose header names
none needs the pitch given.  `calibrate_height_export` then draws the map as an image (high = dark, like a deposit on
an optical view), registers the design on it from the layout (the features are the high points) and measures every
feature's height.  The instrument's own export format plugs in at `read_instrument_export`.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

from .types import HeightMap

_BLANK = ("", "-", "--", "---", "nan", "n/a", "na", "null", "*")
_NUM = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")


def _to_float(tok: str, decimal_comma: bool) -> float:
    t = tok.strip().strip('"')
    if decimal_comma:
        t = t.replace(",", ".")
    if _NUM.match(t):
        return float(t)
    return float("nan")


def read_height_grid(path: Union[str, Path]) -> tuple:
    """(grid H × W float64 in the file's units, info dict).  CSV / TSV / semicolon / .txt, or .xlsx / .xlsm.  The
    grid is the largest block of consecutive rows of the same length that hold numbers (header lines are skipped);
    info: {"file", "rows", "cols", "unit_scale_to_um", "unit_note", "header": [...], "n_invalid"}."""
    p = Path(path)
    suf = p.suffix.lower()
    header: list = []
    rows: list = []
    if suf in (".xlsx", ".xlsm"):
        import openpyxl
        wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
        best = None
        for ws in wb.worksheets:
            raw = [list(r) for r in ws.iter_rows(values_only=True)]
            n_num = sum(1 for r in raw for v in r if isinstance(v, (int, float)))
            if best is None or n_num > best[0]:
                best = (n_num, raw, ws.title)
        wb.close()
        if best is None or best[0] == 0:
            raise ValueError(f"{p.name}: no numbers found in any sheet")
        for r in best[1]:
            cells = list(r)
            while cells and cells[-1] is None:
                cells.pop()
            nums = [float(v) if isinstance(v, (int, float)) else float("nan") for v in cells]
            if cells and sum(1 for v in cells if isinstance(v, (int, float))) >= max(2, 0.5 * len(cells)):
                rows.append(nums)
            elif cells:
                header.append(" ".join(str(v) for v in cells if v is not None))
            else:
                rows.append([])
    elif suf in (".csv", ".tsv", ".txt", ".dat", ""):
        text = p.read_text(encoding="utf-8-sig", errors="replace")
        lines = [ln for ln in text.splitlines()]
        probe = [ln for ln in lines[:200] if ln.strip()]
        tail = probe[-20:]
        # a semicolon or tab is unambiguous (a decimal comma shares the comma); else comma, else blanks
        sep = next((c for c in (";", "\t") if sum(1 for ln in tail if c in ln) >= max(1, len(tail) // 2)), None)
        if sep is None:
            sep = "," if sum(ln.count(",") for ln in tail) >= len(tail) else " "
        dcomma = sep == ";" and any(re.search(r"\d,\d", ln) for ln in probe[-20:])
        for ln in lines:
            toks = ln.split(sep) if sep != " " else ln.split()
            while toks and toks[-1].strip() == "" and len(toks) > 1:
                toks.pop()
            vals = [_to_float(t, dcomma) for t in toks]
            n_ok = sum(1 for t, v in zip(toks, vals) if np.isfinite(v) or t.strip().strip('"').lower() in _BLANK)
            if toks and n_ok >= max(2, 0.5 * len(toks)):
                rows.append(vals)
            elif ln.strip():
                header.append(ln.strip())
            else:
                rows.append([])
    else:
        raise ValueError(f"{p.name}: height data is a .csv, .tsv, .txt or .xlsx file")
    # the grid: the longest run of consecutive non-empty rows with the same number of cells (±0)
    best, cur = [], []
    for r in rows + [[]]:
        if r and (not cur or len(r) == len(cur[0])):
            cur.append(r)
        else:
            if len(cur) > len(best):
                best = cur
            cur = [r] if r else []
    if len(best) < 8 or len(best[0]) < 8:
        raise ValueError(f"{p.name}: no grid of numbers found (need ≥ 8 rows × 8 columns of z values)")
    grid = np.array(best, float)
    htxt = " ".join(header).lower()
    scale, unit_note = 1.0, "z values taken as µm [ASSUMED: no unit in the file]"
    if re.search(r"(unit|\[|\()\s*nm\b|\bnm\b", htxt):
        scale, unit_note = 1e-3, "header says nm → ÷ 1000"
    elif re.search(r"(unit|\[|\()\s*mm\b|\bin mm\b", htxt):
        scale, unit_note = 1e3, "header says mm → × 1000"
    elif re.search(r"µm|um\b|micron", htxt):
        unit_note = "header says µm"
    info = {"file": p.name, "rows": int(grid.shape[0]), "cols": int(grid.shape[1]), "unit_scale_to_um": scale,
            "unit_note": unit_note, "header": header[:6], "n_invalid": int((~np.isfinite(grid)).sum()),
            "header_all": header}
    return grid, info


def height_map_from_grid(grid: np.ndarray, info: dict, map_box: Sequence[float], um_per_px: Optional[float], *,
                         flip_x: bool = False, colorbar_box: Optional[Sequence[float]] = None,
                         aspect_tol: float = 0.03) -> HeightMap:
    """The export as a HeightMap over the screenshot's map area `map_box` (x0, y0, x1, y1 px, inclusive).  flip_x:
    the image was mirrored for registration, so the grid is mirrored too.  Raises ValueError when the grid's aspect
    ratio is not the map's."""
    from scipy import ndimage as ndi
    x0, y0, x1, y1 = [int(round(v)) for v in map_box]
    mw, mh = x1 - x0 + 1, y1 - y0 + 1
    gh, gw = grid.shape
    if abs((gw / gh) / (mw / mh) - 1.0) > aspect_tol:
        raise ValueError(f"the height data is {gw} × {gh} samples (aspect {gw / gh:.3f}) but the map area in the "
                         f"image is {mw} × {mh} px (aspect {mw / mh:.3f}) — it is not the same field of view")
    z = grid * float(info.get("unit_scale_to_um", 1.0))
    fin = np.isfinite(z)
    if (gh, gw) == (mh, mw):
        how = f"{gw} × {gh} samples = the map's {mw} × {mh} px: one sample per pixel"
        zz, vv = z.astype(np.float32), fin
    else:
        zf = np.where(fin, z, 0.0)
        w = ndi.zoom(fin.astype(np.float32), (mh / gh, mw / gw), order=1)
        zz = ndi.zoom(zf, (mh / gh, mw / gw), order=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            zz = np.where(w > 0.5, zz / np.maximum(w, 1e-6), np.nan).astype(np.float32)
        vv = np.isfinite(zz)
        how = (f"{gw} × {gh} samples resampled (bilinear) onto the map's {mw} × {mh} px — same aspect "
               f"({gw / gh:.3f})")
    zz = zz[:mh, :mw]
    vv = vv[:mh, :mw]
    if zz.shape != (mh, mw):                                  # a rounding row / column
        pad = ((0, mh - zz.shape[0]), (0, mw - zz.shape[1]))
        zz = np.pad(zz, pad, constant_values=np.nan)
        vv = np.pad(vv, pad, constant_values=False)
    if flip_x:
        zz, vv = zz[:, ::-1].copy(), vv[:, ::-1].copy()
    zz = np.where(vv, zz, np.nan).astype(np.float32)
    pitch = (mw * um_per_px / gw) if um_per_px else None
    notes = [f"height data {info.get('file', '')}: {how}"
             + (f"; sample pitch {pitch:.3g} µm (map width {mw} px × {um_per_px:.4g} µm/px ÷ {gw})" if pitch else "")
             + f"; {info.get('unit_note', '')}; {100 * vv.mean():.0f} % of the samples valid "
               "(read from the file, not from the colours)"]
    finite = zz[np.isfinite(zz)]
    zr = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
    cb = tuple(colorbar_box) if colorbar_box is not None else (0.0, 0.0, 0.0, 0.0)
    return HeightMap(zz, vv, (float(x0), float(y0), float(x1), float(y1)), cb, zr, np.zeros((2, 3)),
                     np.array(zr, float), np.zeros_like(zz), notes, source="native")


# --------------------------------------------------------------------------- #
# a standalone export, read with its own scale
# --------------------------------------------------------------------------- #
#: header keys read as the export's sample pitch, lower case, matched at the start of a header line (a unit in
#: brackets after the key is allowed): `PITCH_KEYS` give both axes; `PITCH_AXIS_WORDS` with an axis marker x, y or xy
#: before or after them ("x pitch", "pitch y", "xy calibration") give that axis; "dx" / "dy" likewise.  The number after
#: the key is the pitch, in the unit named in the line or the key (nm, µm, mm; µm when none is named, as for z)
#: [ASSUMED: until a sample export of the instrument arrives — its own key names replace these]
PITCH_KEYS = ("pixel size", "pixel pitch", "pixel spacing", "sample pitch", "sample spacing", "lateral resolution",
              "pitch", "spacing")
PITCH_AXIS_WORDS = ("calibration", "pitch", "spacing", "interval", "resolution", "step", "pixel size")
#: header keys read as the unit of the z values [ASSUMED: as PITCH_KEYS]
Z_UNIT_KEYS = ("z unit", "height unit", "z calibration unit", "unit of height", "unit")
_UNIT = re.compile(r"(?<![a-z])(nm|µm|μm|um|micron|microns|micrometer|micrometre|mm)(?![a-z])", re.I)
_TO_UM = {"nm": 1e-3, "mm": 1e3}


def _unit_scale(tok: str) -> Optional[float]:
    m = _UNIT.search(tok or "")
    if not m:
        return None
    u = m.group(1).lower()
    return _TO_UM.get(u, 1.0)


def _split_header(line: str) -> tuple:
    """(key lower case, rest) of a header line: the key is the text before the first number or separator."""
    t = line.strip().strip('"')
    m = re.match(r'^\s*"?([A-Za-z][A-Za-z _/.\-()\[\]µμ]*?)"?\s*[:=,;\t]\s*(.*)$', t)
    if m:
        return m.group(1).strip().lower(), m.group(2)
    return t.lower(), ""


def _first_number(text: str) -> Optional[float]:
    """The first number in a header line's rest (a decimal comma is read when the line is split by ; or tabs)."""
    seps = r'[;\t"\s]+' if (";" in text or "\t" in text) else r'[,"\s]+'
    for tok in re.split(seps, text):
        t = tok.strip().replace(",", ".")
        if _NUM.match(t):
            v = float(t)
            if math.isfinite(v):
                return v
    return None


def _key_match(key: str, keys: Sequence[str]) -> bool:
    k = re.sub(r"[\[\(].*$", "", key).strip()
    return any(k == c or k.startswith(c + " ") for c in keys)


def _pitch_axis(key: str) -> Optional[str]:
    """"x", "y", "xy" (both) or None: which pitch a header key names (`PITCH_KEYS`, `PITCH_AXIS_WORDS`)."""
    k = re.sub(r"[\[\(].*$", "", key).strip()
    k = re.sub(r"\s+", " ", k.replace("-", " ").replace("_", " "))
    if k in ("dx", "dy"):
        return k[1]
    for w in PITCH_AXIS_WORDS:
        for ax in ("xy", "x", "y"):
            if k in (f"{ax} {w}", f"{w} {ax}", f"{ax}{w}"):
                return ax
    if k in PITCH_KEYS:
        return "xy"
    return None


def pitch_from_header(header: Sequence[str]) -> tuple:
    """((pitch x µm, pitch y µm) or None, note, [pitch lines]) from an export's header lines (`PITCH_KEYS`,
    `PITCH_AXIS_WORDS`): the first line naming each axis wins; y = x unless a line names y on its own."""
    px = py = None
    used, how = [], []
    for line in header:
        key, rest = _split_header(str(line))
        ax = _pitch_axis(key)
        if ax is None:
            continue
        v = _first_number(rest)
        if v is None or v <= 0:
            continue
        sc = _unit_scale(rest) or _unit_scale(key)
        val = v * (sc if sc is not None else 1.0)
        took = []
        if "x" in ax and px is None:
            px = val
            took.append("x")
        if "y" in ax and py is None:
            py = val
            took.append("y")
        if took:
            used.append(line)
            how.append(f"{'/'.join(took)} pitch {val:.6g} µm from “{str(line).strip()[:60]}”"
                       + ("" if sc is not None else " (no unit named: µm [ASSUMED])"))
    if px is None and py is None:
        return None, "no sample pitch in the header", []
    if px is None:
        px = py
    if py is None:
        py = px
    return (float(px), float(py)), "; ".join(how), used


def z_unit_from_header(header: Sequence[str], skip: Sequence[str] = ()) -> tuple:
    """(z scale to µm, note): a z-unit key (`Z_UNIT_KEYS`) first; else a unit named anywhere in the header except the
    pitch lines (`skip`); else µm [ASSUMED], as the screenshot route reads it."""
    for line in header:
        if line in skip:
            continue
        key, rest = _split_header(str(line))
        if _key_match(key, Z_UNIT_KEYS):
            sc = _unit_scale(rest) or _unit_scale(key)
            if sc is not None:
                return sc, f"z unit from “{str(line).strip()[:60]}”" + (f" → × {sc:g}" if sc != 1.0 else " (µm)")
    rest_txt = " ".join(str(l) for l in header if l not in skip).lower()
    if re.search(r"(unit|\[|\()\s*nm\b|\bnm\b", rest_txt):
        return 1e-3, "header says nm → ÷ 1000"
    if re.search(r"(unit|\[|\()\s*mm\b|\bin mm\b", rest_txt):
        return 1e3, "header says mm → × 1000"
    if re.search(r"µm|um\b|micron", rest_txt):
        return 1.0, "header says µm"
    return 1.0, "z values taken as µm [ASSUMED: no unit in the file]"


def read_instrument_export(path: Union[str, Path]) -> Optional[tuple]:
    """THE PLACE where the height instrument's own export format plugs in.

    Return (grid H × W float in µm, info) for a file in that format — info with at least "file", "pitch_um" (x, y µm
    per sample), "unit_note", "pitch_note" and "header" read from the file's own structure — or None for any other
    file (then the generic grid reader runs).  The format is `[MISSING: a sample export of the instrument]`: until one
    arrives this recognises no file and returns None; the test waiting for it is
    `test_v19_native_heights.py::test_the_instrument_export_loads_with_its_own_scale` (skipped until then)."""
    return None


def read_height_export(path: Union[str, Path], *, pitch_um: Optional[float] = None,
                       pitch_y_um: Optional[float] = None, z_unit: Optional[str] = None) -> HeightMap:
    """A height export read on its own, with its own scale: a `HeightMap` whose pixels are the export's samples
    (map box = the whole grid), `pitch_um` = (x, y) µm per sample, `source` "native"; no colour is read.

    The pitch: `read_instrument_export`, else the header (`pitch_from_header`), else `pitch_um` (and `pitch_y_um`)
    given here — a given pitch wins over the header's, and the note names both.  None of them: ValueError (a scale is
    never guessed).  The z unit: `z_unit` ("nm", "µm", "mm") if given, else the header (`z_unit_from_header`).  A
    pitch that differs in x and y is resampled to square samples at the x pitch (bilinear)."""
    from scipy import ndimage as ndi
    p = Path(path)
    got = read_instrument_export(p)
    notes = []
    if got is not None:
        grid, info = got
        hp, pnote = tuple(info["pitch_um"]), str(info.get("pitch_note", "pitch from the instrument's format"))
        zs, znote = 1.0, str(info.get("unit_note", "µm (the instrument's format)"))
    else:
        grid, info = read_height_grid(p)
        hdr = list(info.get("header_all") or info.get("header") or [])
        hp, pnote, plines = pitch_from_header(hdr)
        zs, znote = z_unit_from_header(hdr, skip=plines)
    if pitch_um is not None:
        if not (float(pitch_um) > 0):
            raise ValueError(f"the pitch must be a positive number of µm per sample (got {pitch_um})")
        given = (float(pitch_um), float(pitch_y_um) if pitch_y_um else float(pitch_um))
        if hp is not None and max(abs(given[0] / hp[0] - 1), abs(given[1] / hp[1] - 1)) > 1e-6:
            notes.append(f"pitch {given[0]:.6g} × {given[1]:.6g} µm given; the file's header says "
                         f"{hp[0]:.6g} × {hp[1]:.6g} µm ({pnote}) — the given pitch is used")
        pnote = f"pitch {given[0]:.6g} × {given[1]:.6g} µm per sample (given)"
        hp = given
    if hp is None:
        raise ValueError(f"{p.name}: the file's header gives no sample pitch (looked for: "
                         f"{', '.join(PITCH_KEYS)}, or x / y with {', '.join(PITCH_AXIS_WORDS)}) — give the pitch in "
                         "µm per sample; a scale is never guessed")
    if z_unit is not None:
        zs = _unit_scale(str(z_unit))
        if zs is None:
            raise ValueError(f"z unit {z_unit!r}: one of nm, µm, mm")
        znote = f"z unit {z_unit} (given)"
    z = np.asarray(grid, float) * zs
    gh, gw = z.shape
    px, py = hp
    if abs(py / px - 1.0) > 1e-6:                            # square samples at the x pitch
        fin = np.isfinite(z)
        zf = np.where(fin, z, 0.0)
        w = ndi.zoom(fin.astype(np.float32), (py / px, 1.0), order=1)
        zz = ndi.zoom(zf, (py / px, 1.0), order=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.where(w > 0.5, zz / np.maximum(w, 1e-6), np.nan)
        notes.append(f"y pitch {py:.6g} µm ≠ x pitch {px:.6g} µm: resampled to square samples of {px:.6g} µm")
        py = px
    z = z.astype(np.float32)
    valid = np.isfinite(z)
    H, W = z.shape
    fin = z[valid]
    zr = (float(fin.min()), float(fin.max())) if fin.size else (0.0, 1.0)
    notes.insert(0, f"height data {p.name} read on its own: {gw} × {gh} samples, {pnote}; {znote}; "
                    f"{100 * valid.mean():.0f} % of the samples valid (read from the file, not from colours)")
    return HeightMap(z, valid, (0.0, 0.0, float(W - 1), float(H - 1)), (0.0, 0.0, 0.0, 0.0), zr, np.zeros((2, 3)),
                     np.array(zr, float), np.zeros_like(z), notes, source="native", pitch_um=(float(px), float(py)))


#: the height map drawn as an image for registration: levelled by a plane, its brightness falls with (height above
#: the substrate's median / the 99.5th percentile) to this power, so features a tenth as tall as the tallest still
#: show as dark deposits [ASSUMED] (ours)
HEIGHT_IMAGE_GAMMA = 0.25


def height_image(hm: HeightMap, *, name: str = "", sha256: str = ""):
    """The height map drawn as an image for registration and the overlay: levelled by a plane (`heightmap.level`),
    high = dark (as a deposit on an optical view), (height / its 99.5th percentile) ** HEIGHT_IMAGE_GAMMA; invalid
    samples are drawn as the substrate."""
    from .heightmap import level
    from .types import Image
    try:
        z = level(hm).z_um
    except ValueError:
        z = hm.z_um
    fin = z[hm.valid]
    base = float(np.median(fin)) if fin.size else 0.0
    hi = float(np.percentile(fin - base, 99.5)) if fin.size else 1.0
    t = np.clip((np.where(hm.valid, z, base) - base) / max(hi, 1e-9), 0.0, 1.0) ** HEIGHT_IMAGE_GAMMA
    g = (255.0 * (1.0 - 0.9 * t)).astype(np.uint8)
    px = np.ascontiguousarray(np.repeat(g[..., None], 3, axis=2))
    px.flags.writeable = False
    return Image(None, px, sha256, {"height_export": True, "pitch_um": hm.pitch_um}, name)


def calibrate_height_export(path: Union[str, Path], feature_map, out_dir=None, *, pitch_um: Optional[float] = None,
                            pitch_y_um: Optional[float] = None, z_unit: Optional[str] = None,
                            overwrite: bool = False, max_rotation_deg: float = 8.0, overlay_px: int = 1600) -> dict:
    """A standalone height export → the coupon's measurement sheet: read with its own scale (`read_height_export`),
    drawn as an image, the design registered on it from the layout (the features are the high points; scale = the
    pitch, searched within ±6 %; the export or its left-right mirror), every feature in view measured from the
    heights (`source` "native").  `out_dir`: measurements.csv + the overlay + provenance.json (never the export's own
    folder).  Returns {"height_map", "registration", "mirrored", "measurements", "rows", "notes", "csv", …}."""
    import datetime as _dt
    from .layout import register_layout
    from .measure import kinds_for, measure
    from .register import detect_features, refine_registration
    from .review import render_overlay, review_table, write_outputs
    from .scale import sha256_file
    from .types import Registration, Scale
    p = Path(path)
    if out_dir is not None:
        o = Path(out_dir).resolve()
        if o == p.resolve().parent or p.resolve().parent in o.parents:
            raise ValueError(f"out_dir {o} is inside the export's folder {p.parent} — raw data stay untouched; "
                             "choose a processed folder beside it")
    hm = read_height_export(p, pitch_um=pitch_um, pitch_y_um=pitch_y_um, z_unit=z_unit)
    notes = list(hm.notes)
    sha = sha256_file(p)
    img = height_image(hm, name=p.name, sha256=sha)
    um = hm.pitch_um[0]
    fit = register_layout(img, feature_map, um_per_px=um, max_rotation_deg=max_rotation_deg)
    notes.extend(fit.notes)
    out = {"height_map": hm, "registration": None, "mirrored": False, "measurements": [], "rows": [],
           "notes": notes, "csv": None, "overlays": [], "provenance": None, "scale": Scale(um, "native", "", None)}
    if fit.registration is None:
        notes.append("the design was not found on the height map: check that the export shows the printed features")
        return out
    mirrored = fit.mirrored
    if mirrored:
        z = hm.z_um[:, ::-1].copy()
        v = hm.valid[:, ::-1].copy()
        hm = HeightMap(z, v, hm.map_box_px, hm.colorbar_box_px, hm.z_range_um, hm.lut_rgb, hm.lut_z_um,
                       hm.residual[:, ::-1].copy(), list(hm.notes) + ["mirrored left-right to match the design"],
                       source=hm.source, pitch_um=hm.pitch_um)
        img = height_image(hm, name=p.name, sha256=sha)
        notes.append("the export is a LEFT-RIGHT MIRROR of the design's layout: measured on the mirrored copy")
    scale = Scale(um, "native", f"the export's own sample pitch, {um:.6g} µm per sample", None)
    reg = fit.registration
    reg = Registration(reg.view, 1000.0 / um, reg.rotation_deg, reg.translation_px, reg.flip_y, reg.anchors,
                       reg.rms_px, feature_map, scale, reg.method + "; scale = the export's pitch", reg.tilt_deg)
    reg = refine_registration(img, reg, keep_scale=True, search_um=120.0)
    reg.scale = scale
    if fit.ambiguous:
        notes.append(f"the layout fit is not decisive ({fit.n_matched} features vs {fit.runner_up}): check the overlay")
    det = {d.feature_id: d for d in detect_features(img, reg)}
    ms = []
    for f in feature_map.features:
        d = det.get(f.id)
        if d is None or not d.in_frame or d.confidence < 0.3:
            continue
        for k in kinds_for(f, "height_map"):
            m = measure(img, reg, f, k, height_map=hm)
            m.image = p.name
            ms.append(m)
    rows = review_table(ms, feature_map=feature_map, sheet="coupon")
    out.update(height_map=hm, registration=reg, mirrored=mirrored, measurements=ms, rows=rows, scale=scale)
    if out_dir is not None:
        from .pipeline import _versions, design_overlay
        title = (f"{p.name}: height data read on its own, {len(ms)} measures; {um:.4g} µm per sample (the file's own); "
                 f"rotation {reg.rotation_deg:+.2f}°" + ("; mirrored" if mirrored else "") + " (ours)")
        png = render_overlay(img, [design_overlay(reg, img)] + [m.overlay for m in ms], max_px=overlay_px, title=title)
        prov = {"what": "ajslice calibrate-images --height-data: heights from a height export read on its own (ours) "
                        "— review before fitting",
                "created": _dt.datetime.now().isoformat(timespec="seconds"), "feature_map": feature_map.source,
                "height_data": {"file": p.name, "path": str(p.resolve()), "sha256": sha,
                                "samples": [int(hm.z_um.shape[1]), int(hm.z_um.shape[0])],
                                "pitch_um": list(hm.pitch_um)},
                "scale": scale.as_dict(), "registration": reg.as_dict(), "mirrored": mirrored, "notes": notes,
                "measurements": [{"feature_id": m.feature_id, "measure": m.measure, "value": m.value, "unit": m.unit,
                                  "confidence": m.confidence, "accepted": m.is_accepted, "method": m.method,
                                  "notes": m.notes, "source": m.source} for m in ms],
                "versions": _versions(), "accept_confidence": 0.5,
                "raw_data": "the export was read in place and never modified (sha256 of the file as stored)"}
        w = write_outputs(rows, {p.stem + "_overlay": png}, out_dir, provenance=prov, sheet="coupon",
                          overwrite=overwrite)
        out.update(csv=w["csv"], overlays=w["overlays"], provenance=w["provenance"])
    return out


__all__ = ["HEIGHT_IMAGE_GAMMA", "PITCH_AXIS_WORDS", "PITCH_KEYS", "Z_UNIT_KEYS", "calibrate_height_export", "height_image",
           "height_map_from_grid", "pitch_from_header", "read_height_export", "read_height_grid",
           "read_instrument_export", "z_unit_from_header"]
