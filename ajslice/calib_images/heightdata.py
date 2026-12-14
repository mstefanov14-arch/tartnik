"""
ajslice.calib_images.heightdata — a Keyence height EXPORT (CSV / TSV / Excel: a grid of z values) read back as a
HeightMap, replacing the colour reading when it exists (v1.2 item 7; process rule: "if possible I'll try to
export the excel data").

The grid's size is read from the file; its pixel pitch follows from the image: the grid covers the screenshot's map
area, so pitch = (map width in px × µm per px) / (grid columns).  Equal size → one sample per pixel; a different size
with the SAME aspect → resampled onto the map pixels (bilinear); a different aspect → refused (it is not this map).
Units: µm `[ASSUMED]` unless a header line names mm or nm.  Empty cells, "-" and "nan" are invalid (NaN), never 0.
The levelling against the local substrate ring still happens in the measure step (process rule: the spacer is
not flat), so an export's absolute z and tilt do not matter.
"""
from __future__ import annotations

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
            "unit_note": unit_note, "header": header[:6], "n_invalid": int((~np.isfinite(grid)).sum())}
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
                     np.array(zr, float), np.zeros_like(zz), notes)


__all__ = ["height_map_from_grid", "read_height_grid"]
