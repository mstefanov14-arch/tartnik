"""
ajslice.gui.lattice_builder — the Lattice page's simple builder (1.4): a lattice made from its unit cell, the critical
angle, the pillar diameter, the height and the footprint. Sliders move the pitch, the height and the cells with a live
side / top preview; a value the generator would refuse snaps to the nearest buildable one and ONE line says what
changed and why. *Generate* always builds what is shown (the full parameter card, under *Advanced*, gets the values).

Qt-free part:
* `Design` — what the user set (cell, grid, angle asked, pillar diameter in drops, pitch, height, footprint);
* `numbers(d, prof)` — what follows from it with the generator's own rules (`lattice.strut_angle`,
  `lattice.cell_span`): one strut level takes m = ceil(span / step) layers, step = dz / tan θ, so the cell height is
  h = levels · m · dz (node, square grid: h ≥ √2 · tan θc · a); the height holds the most whole tiers that fit, the
  tiers share it and the struts steepen to fill it (never below the angle asked);
* `solve(d, prof, touched)` — the snaps (the control the user moved snaps to the nearest buildable value);
* `to_values` / `from_values` — the full card's values ↔ the design;
* `preview(d, prof)` — the segments the preview draws, from the cell geometry (no slice, no drop columns).

Nothing here changes what `lattice()` builds: the builder only chooses its parameters.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from typing import Any, Optional

from .. import lattice as L

log = logging.getLogger("ajslice.gui")

STRUT_KINDS = ("pillar_strut", "truss")
#: the steepest strut angle the builder offers: a 90° strut cannot span (the generator refuses it); the field's top is
#: the largest whole degree below it
ANGLE_MAX_DEG = 89.0
#: plain names of the cells the builder offers (the card's choices)
CELL_NAMES = {"node": "Node", "x": "X", "pyramid": "Pyramid", "diamond": "Diamond", "octet": "Octet", "hex": "Honeycomb",
              "square": "Square", "triangle": "Triangle"}
#: the preview draws at most this many cells across and tiers up (the numbers are always the whole lattice's)
PREVIEW_CELLS = 4
PREVIEW_TIERS = 6


def _param(kind: str, name: str) -> dict:
    return next(p for p in L.lattice_params(kind) if p["name"] == name)


def pitch_max_um(kind: str) -> float:
    return float(_param(kind, "cell_um")["max"])


def height_max_um(kind: str) -> float:
    return float(_param(kind, "height_um")["max"])


def cells_max(kind: str) -> int:
    return int(_param(kind, "nx")["max"])


def pitch_card_min_um(kind: str) -> float:
    return float(_param(kind, "cell_um")["min"])


def tiers_max(kind: str) -> int:
    """The most tiers the card takes (strut families): a height that holds more holds this many, the struts steeper."""
    return int(_param(kind, "nz")["max"])


def pad_layers_max(kind: str) -> int:
    return int(_param(kind, "pad_layers")["max"])


def top_height_um(kind: str, prof: Any) -> float:
    """1.9: the tallest lattice body the card takes, in whole layers: its height's top, and for walls also its layer
    count's top (walls are written as layers)."""
    dz = _dz(prof)
    h = math.floor(height_max_um(kind) / dz + 1e-9) * dz
    if kind not in STRUT_KINDS:
        h = min(h, int(_param(kind, "layers")["max"]) * dz)
    return h


def cell_choices(kind: str) -> list[tuple[str, str]]:
    """(key, plain name) of the unit cells of a family: the strut cells, or the wall shapes of the cellular family."""
    keys = L.CELL_TYPES[kind] if kind in STRUT_KINDS else L.CELL_SHAPES[kind]
    return [(k, CELL_NAMES.get(k, k.capitalize())) for k in keys]


def shape_choices(kind: str, cell: str) -> list[str]:
    """The grids a strut cell can stand on (diamond: square only); none for walls (the cell is the shape)."""
    if kind not in STRUT_KINDS:
        return []
    return ["square"] if cell in L.SQUARE_ONLY_CELLS else list(L.CELL_SHAPES[kind])


# --------------------------------------------------------------------------- #
# the design
# --------------------------------------------------------------------------- #
@dataclass
class Design:
    """What the user set. Strut families: `cell` (node / x / pyramid / diamond / octet), `shape` (hex / square grid),
    `angle` (the smallest strut angle asked, °; None = the preset's), `drops` (pillar diameter in drops; struts follow
    it), `strut_drops` (kept from the card when the pillar diameter is not touched), `pillar_same` (the card's pillar
    thickness is "= strut"). Cellular: `cell` = `shape` (hex / square / triangle), `wall_um` (None = one line). Both:
    `pitch_um`, `height_um` (the lattice body; None = auto: `nz` tiers at their own height, which follows the cell —
    it is fixed once the user sets it), `nz` (tiers; with a fixed height None = as many as fit), `size`,
    `nx`, `ny`, `width_um` (the footprint's width in "width" mode; the depth is the same). 1.9: `base_pad` (a pad
    under the lattice, off until chosen) and `pad_layers` (its layers; the lattice starts on top of them)."""
    kind: str = "pillar_strut"
    cell: str = "node"
    shape: str = "hex"
    angle: Optional[float] = None
    drops: int = 1
    strut_drops: int = 1
    pillar_same: bool = True
    wall_um: Optional[float] = None
    pitch_um: float = 400.0
    height_um: Optional[float] = None
    nz: Optional[int] = None
    size: str = "cells"
    nx: int = 10
    ny: int = 10
    width_um: Optional[float] = None
    base_pad: bool = False
    pad_layers: int = 4


def _dz(prof: Any) -> float:
    return float(prof.layer_height_um)


def angle_min_deg(prof: Any) -> float:
    """The smallest strut angle the preset allows: its critical angle, or the measured lean step's angle when that is
    steeper (`lattice.lattice_limits`' strut_angle_min_deg)."""
    crit = float(prof.critical_angle_deg)
    if getattr(prof, "max_lean_step_um", None):
        crit = max(crit, math.degrees(math.atan2(_dz(prof), float(prof.max_lean_step_um))))
    return crit


def tier(kind: str, cell: str, shape: str, pitch_um: float, prof: Any, angle: Optional[float]) -> dict:
    """One tier (cell) of a strut family as the generator builds it: {"layers", "levels", "span_um", "m1" (layers per
    strut level), "angle_deg" (asked or the preset's), "step_um"}."""
    ang, step_mm, _src = L.strut_angle(prof, angle)
    span_mm, levels = L.cell_span(kind, L.canonical_cell(kind, cell), shape, float(pitch_um) / 1000.0)
    m1 = max(1, int(math.ceil(span_mm / step_mm - 1e-9)))
    return {"layers": int(levels) * m1, "levels": int(levels), "span_um": span_mm * 1000.0, "m1": m1,
            "angle_deg": float(ang), "step_um": step_mm * 1000.0}


def footprint_um(kind: str, shape: str, pitch_um: float, nx: int, ny: int) -> tuple[float, float]:
    """The lattice's nominal footprint (µm), as the generator measures it (`lattice._nominal_footprint`)."""
    a = float(pitch_um) / 1000.0
    try:
        return tuple(float(v) for v in L._nominal_footprint(kind, shape, a, int(nx), int(ny), None))
    except (AttributeError, TypeError):
        s3 = math.sqrt(3.0)
        if kind == "cellular" and shape == "hex":
            return ((nx + 0.5) * a * 1000.0, ((ny - 1) * a * s3 / 2.0 + 2.0 * a / s3) * 1000.0)
        if shape == "hex" or (kind == "cellular" and shape == "triangle"):
            return ((nx + 0.5) * a * 1000.0, ny * a * s3 / 2.0 * 1000.0)
        return (nx * a * 1000.0, ny * a * 1000.0)


def cells_in(kind: str, shape: str, pitch_um: float, width_um: float, cap: int) -> tuple[int, int]:
    """The most cells (x, y) whose footprint fits in a width × width square (at least one each)."""
    def most(axis: int) -> int:
        lo, hi = 1, max(1, int(cap))
        if footprint_um(kind, shape, pitch_um, *((lo, 1) if axis == 0 else (1, lo)))[axis] > width_um:
            return 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            n = (mid, 1) if axis == 0 else (1, mid)
            if footprint_um(kind, shape, pitch_um, *n)[axis] <= width_um + 1e-6:
                lo = mid
            else:
                hi = mid - 1
        return lo
    return most(0), most(1)


def _wall_print(prof: Any, wall_um: Optional[float]) -> float:
    lw = float(prof.line_width_um)
    w = float(wall_um) if wall_um else lw
    return lw if w <= L.ONE_TRACE_MAX_LINES * lw + 1e-9 else w


def _open_factor(shape: str) -> float:
    return 1.0 / math.sqrt(3.0) if shape == "triangle" else 1.0


def pitch_min_um(d: Design, prof: Any) -> float:
    """The smallest pitch the builder offers: strut families — the pillars' (or nodes') edges stay the preset's
    clearance apart (pitch ≥ diameter + clearance, the CLEARANCE rule's gap); walls — each opening stays the clearance
    across at the wall's height (the generator's own opening test)."""
    if d.kind in STRUT_KINDS:
        return float(d.drops) * float(prof.arc_diameter_um) + float(prof.clearance_um)
    layers = max(1, int(round(float(d.height_um or 0.0) / _dz(prof))))
    return (_wall_print(prof, d.wall_um) + float(prof.clearance_at_um(layers))) / _open_factor(d.cell)


def _split_min(T: int, parts: int) -> int:
    return int(T) // int(parts)


def _fit_tiers(kind: str, hl: int, need: int) -> int:
    """The tiers a height of `hl` + 1 layers holds at `need` layers each — never more than the card's tiers (1.9: a
    taller height then holds that many, its struts steeper; the card would refuse more)."""
    return min(int(hl) // int(need), tiers_max(kind)) if need else 0


def numbers(d: Design, prof: Any) -> dict:
    """What follows from the design (the readout): strut families {"angle_min_deg", "angle_deg" (asked), "built_deg"
    (the shallowest strut as built), "tier_layers", "tier_um" (one cell at the asked angle), "height_min_um", "nz",
    "layers", "height_um", "cell_height_um", "span_um", "levels"}; walls {"layers", "height_um", "opening_um",
    "wall_print_um"}; both {"pitch_min_um", "footprint_um", "nx", "ny", "pad_layers" (0 = no base pad), "pad_um"}."""
    dz = _dz(prof)
    pad = int(d.pad_layers) if d.base_pad else 0
    out: dict = {"kind": d.kind, "pitch_min_um": pitch_min_um(d, prof), "nx": int(d.nx), "ny": int(d.ny),
                 "footprint_um": footprint_um(d.kind, d.shape if d.kind in STRUT_KINDS else d.cell, d.pitch_um, d.nx,
                                              d.ny), "pad_layers": pad, "pad_um": pad * dz}
    if d.kind in STRUT_KINDS:
        t = tier(d.kind, d.cell, d.shape, d.pitch_um, prof, d.angle)
        need = t["layers"]
        H = float(d.height_um) if d.height_um else (int(d.nz or 1) * need + 1) * dz
        hl = int(round(H / dz)) - 1
        fit = _fit_tiers(d.kind, hl, need)
        nz = min(int(d.nz), fit) if d.nz else fit
        nz = max(nz, 0)
        if nz:
            base = hl // nz
            built = math.degrees(math.atan2(_split_min(base, t["levels"]) * dz, t["span_um"]))
        else:
            built = None
        out.update(angle_min_deg=angle_min_deg(prof), angle_deg=t["angle_deg"], built_deg=built, tier_layers=need,
                   tier_um=need * dz, height_min_um=(need + 1) * dz, nz=nz, layers=hl + 1, height_um=(hl + 1) * dz,
                   cell_height_um=(hl / nz * dz) if nz else None, span_um=t["span_um"], levels=t["levels"],
                   m1=t["m1"])
    else:
        layers = max(1, int(round(float(d.height_um or dz * 20) / dz)))
        wp = _wall_print(prof, d.wall_um)
        out.update(layers=layers, height_um=layers * dz, wall_print_um=wp,
                   opening_um=float(d.pitch_um) * _open_factor(d.cell) - wp)
    return out


# --------------------------------------------------------------------------- #
# the snaps
# --------------------------------------------------------------------------- #
def drops_for(diameter_um: Optional[float], prof: Any) -> tuple[int, Optional[str]]:
    """A typed pillar diameter as whole drops (1 … `lattice.STRUT_DROPS_MAX`), and the line when it was moved."""
    dd = float(prof.arc_diameter_um)
    top = int(L.STRUT_DROPS_MAX)
    if diameter_um is None:
        return 1, None
    n = int(round(float(diameter_um) / dd))
    if n < 1:
        return 1, f"Diameter raised to {dd:g} µm: one drop."
    if n > top:
        return top, f"Diameter lowered to {top * dd:g} µm: {top} drops at most."
    if abs(n * dd - float(diameter_um)) > 0.5:
        return n, f"Diameter set to {n * dd:g} µm: whole drops of {dd:g} µm."
    return n, None


def _fits(d: Design, prof: Any) -> bool:
    try:
        t = tier(d.kind, d.cell, d.shape, d.pitch_um, prof, d.angle)
    except ValueError:
        return False
    return float(d.height_um) >= (t["layers"] + 1) * _dz(prof) - 1e-6


def pitch_lo_um(d: Design, prof: Any) -> int:
    """1.9: the smallest whole-µm pitch the builder offers: the clearance limit (`pitch_min_um`) and the card's
    smallest cell, whichever is larger."""
    return int(max(math.ceil(pitch_card_min_um(d.kind) - 1e-9), math.ceil(pitch_min_um(d, prof) - 1e-9)))


def _widest_pitch(d: Design, prof: Any, lo: int, hi: int, height_um: float) -> Optional[int]:
    """The widest whole-µm pitch in [lo, hi] whose one cell fits in `height_um` (None: not even `lo`). Bisection: the
    cell height never falls as the pitch grows (the span grows with the pitch, the layers per level with the span)."""
    best = None
    probe = replace(d, height_um=float(height_um))
    while lo <= hi:
        mid = (lo + hi) // 2
        if _fits(replace(probe, pitch_um=float(mid)), prof):
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    return best


#: the angle slider's step (°): its positions are tenths of a degree; the lowest is the preset's own angle
ANGLE_STEP_DEG = 0.1


def angle_max_deg(d: Design, prof: Any) -> float:
    """1.9: the steepest strut angle the builder can build with this design's height (a fixed height, else the
    tallest lattice) — the angle slider's top. A steeper angle needs a taller cell; the angle slider lowers the pitch
    to make room (`solve(…, "angle_slide")`), down to the smallest pitch, so the top is the steepest angle at which
    one cell at the smallest pitch fits (bisection: the cell height never falls as the angle steepens), in whole
    tenths, never above ANGLE_MAX_DEG."""
    th_min = angle_min_deg(prof)
    H = float(d.height_um) if d.height_um is not None else top_height_um(d.kind, prof)
    probe = replace(d, pitch_um=float(pitch_lo_um(d, prof)), height_um=H)

    def fits(th: float) -> bool:
        return _fits(replace(probe, angle=th), prof)
    if fits(ANGLE_MAX_DEG):
        return ANGLE_MAX_DEG
    lo, hi = th_min, ANGLE_MAX_DEG
    if not fits(lo):
        return th_min
    for _ in range(40):
        mid = (lo + hi) / 2.0
        if fits(mid):
            lo = mid
        else:
            hi = mid
    return max(th_min, math.floor(lo / ANGLE_STEP_DEG + 1e-9) * ANGLE_STEP_DEG)


def _walls_top_um(d: Design, prof: Any) -> float:
    """Walls: the tallest height at which the pitch can still open its cells (the opening's clearance grows with the
    layers; the pitch is raised to keep it, up to the card's largest cell) — bisection over whole layers."""
    dz = _dz(prof)
    top = int(round(top_height_um(d.kind, prof) / dz))
    pmax = pitch_max_um(d.kind)
    if pitch_min_um(replace(d, height_um=top * dz), prof) <= pmax + 1e-9:
        return top * dz
    lo, hi = 1, top
    while lo < hi:                                       # the clearance never falls as the layers grow
        mid = (lo + hi + 1) // 2
        if pitch_min_um(replace(d, height_um=mid * dz), prof) <= pmax + 1e-9:
            lo = mid
        else:
            hi = mid - 1
    return lo * dz


def _trim_cells(d: Design, prof: Any, trim_um: Optional[float]) -> int:
    """Walls in a trim circle: the cells the grid needs to cover it (`lattice.lattice_limits`), else 1."""
    if d.kind in STRUT_KINDS or not trim_um:
        return 1
    try:
        need = L.lattice_limits("cellular", prof, cell_um=d.pitch_um, cell_shape=d.cell, nx=d.nx, ny=d.ny,
                                trim_dia_um=float(trim_um)).get("trim_min_cells")
    except ValueError:
        need = None
    return max(1, int(need or 1))


def slider_ranges(d: Design, prof: Any, *, trim_um: Optional[float] = None) -> dict:
    """1.9 (row B8): each slider's range for a solved design — from the smallest to the largest value the lattice can
    build with the other controls held, so that no slider position is snapped back. {"pitch", "height", "cells",
    "width": (lo, hi); strut families also "angle": (lo, hi)}. How each end is solved:

    * pitch: from the clearance limit / the card's smallest cell (`pitch_lo_um`) to the widest pitch whose one cell
      fits in the fixed height, or in the tallest lattice when the height follows the tiers (`_widest_pitch`);
      walls: up to the card's largest cell;
    * height: struts — from one cell at this pitch and angle (tier layers + 1) to the tallest lattice (a taller
      height holds more tiers, never more than the card's, `_fit_tiers`); walls — from one layer to the tallest the
      card and the opening's clearance allow (`_walls_top_um`);
    * angle: from the preset's critical angle to `angle_max_deg`;
    * cells: from one (walls in a trim circle: the cells that cover it) to the card's most cells;
    * width: from one cell's width to the footprint of the most cells, in whole 10 µm."""
    dz = _dz(prof)
    strut = d.kind in STRUT_KINDS
    shape = d.shape if strut else d.cell
    plo = pitch_lo_um(d, prof)
    pmax = int(math.floor(pitch_max_um(d.kind) + 1e-9))
    out: dict = {}
    if strut:
        H = float(d.height_um) if d.height_um is not None else top_height_um(d.kind, prof)
        phi = _widest_pitch(d, prof, plo, pmax, H)
        out["pitch"] = (float(plo), float(max(phi or plo, min(pmax, int(round(d.pitch_um))))))
        t = tier(d.kind, d.cell, d.shape, d.pitch_um, prof, d.angle)
        out["height"] = ((t["layers"] + 1) * dz, top_height_um(d.kind, prof))
        out["angle"] = (angle_min_deg(prof), angle_max_deg(d, prof))
    else:
        out["pitch"] = (float(plo), float(pmax))
        out["height"] = (dz, _walls_top_um(d, prof))
    nmax = cells_max(d.kind)
    n_lo = min(nmax, _trim_cells(d, prof, trim_um))
    out["cells"] = (float(n_lo), float(nmax))
    one = max(footprint_um(d.kind, shape, d.pitch_um, n_lo, n_lo))
    most = max(footprint_um(d.kind, shape, d.pitch_um, nmax, nmax))
    lo_w = math.ceil(one / 10.0 - 1e-9) * 10.0
    out["width"] = (lo_w, max(lo_w, math.floor(most / 10.0 + 1e-9) * 10.0))
    return out


def _cell_word(d: Design) -> str:
    return CELL_NAMES.get(L.canonical_cell(d.kind, d.cell) if d.kind in STRUT_KINDS else d.cell, d.cell).lower()


def solve(d: Design, prof: Any, touched: str = "", *, trim_um: Optional[float] = None) -> tuple[Design, list[str]]:
    """The design snapped to the nearest buildable one, and the lines that say what changed (the first is shown).
    `touched`: the control the user moved — "cell", "grid", "angle", "drops", "wall", "pitch", "height", "cells",
    "width", "size", "profile" or "" — it is the one that snaps when two limits meet (a pitch too wide for the height
    is held; a height too low is raised). `trim_um`: the card's trim circle (walls: the grid must cover it)."""
    d = replace(d)
    notes: list[str] = []
    dz = _dz(prof)
    strut = d.kind in STRUT_KINDS
    if strut:
        cells = L.CELL_TYPES[d.kind]
        if L.canonical_cell(d.kind, d.cell) not in cells:
            d.cell = cells[0]
        d.cell = L.canonical_cell(d.kind, d.cell)
        shapes = shape_choices(d.kind, d.cell)
        if d.shape not in shapes:
            d.shape = shapes[0]
            notes.append(f"Grid set to {d.shape}: {_cell_word(d)} cells need it.")
        th_min = angle_min_deg(prof)
        if d.angle is not None:
            if d.angle < th_min - 1e-9:
                d.angle = None
                notes.append(f"Angle raised to {th_min:g}°: struts lean at the critical angle or more.")
            elif d.angle > ANGLE_MAX_DEG + 1e-9:
                d.angle = ANGLE_MAX_DEG
                notes.append(f"Angle lowered to {ANGLE_MAX_DEG:g}°: a vertical strut is a pillar.")
            if d.angle is not None and abs(d.angle - th_min) < 1e-9:
                d.angle = None
        top = int(L.STRUT_DROPS_MAX)
        d.drops = min(top, max(1, int(d.drops)))
        d.strut_drops = min(top, max(1, int(d.strut_drops)))
    else:
        if d.cell not in L.CELL_SHAPES["cellular"]:
            d.cell = L.CELL_SHAPES["cellular"][0]
        d.shape = d.cell
        lw = float(prof.line_width_um)
        if d.wall_um is not None and d.wall_um < lw - 1e-9:
            d.wall_um = None
            notes.append(f"Wall raised to {lw:g} µm: one printed line.")
        elif d.wall_um is not None and abs(d.wall_um - lw) < 1e-9:
            d.wall_um = None
    # 1.9: the base pad's layers within the card's range
    d.pad_layers = min(pad_layers_max(d.kind), max(1, int(d.pad_layers or 4)))
    # the height in whole layers, within the card's range (1.9: walls also within the card's layer count)
    hmax = top_height_um(d.kind, prof)
    if d.height_um is not None:
        H = round(float(d.height_um) / dz) * dz
        if H < dz:
            H = dz
        if H > hmax + 1e-9:
            H = hmax
            notes.append(f"Height lowered to {H:,.0f} µm, the tallest lattice.")
        elif abs(H - float(d.height_um)) > 1e-6 and touched == "height":
            notes.append(f"Height rounded to {H:,.0f} µm: whole {dz:g} µm layers.")
        d.height_um = H
    # the pitch: never below the clearance limit (1.9: nor the card's smallest cell), never above its largest cell
    pmax = pitch_max_um(d.kind)
    a_min = pitch_lo_um(d, prof)
    if d.pitch_um < a_min - 1e-9 and a_min > math.ceil(pitch_min_um(d, prof) - 1e-9):
        d.pitch_um = float(a_min)
        notes.append(f"Pitch raised to {a_min:,.0f} µm, the smallest cell.")
    elif d.pitch_um < a_min - 1e-9:
        d.pitch_um = float(a_min)
        if strut:
            what = "pillars" if d.kind == "pillar_strut" else "nodes"
            notes.append(f"Pitch raised to {a_min:,.0f} µm so the {what} stand {float(prof.clearance_um):g} µm apart.")
        else:
            layers = max(1, int(round(float(d.height_um or dz * 20) / dz)))
            notes.append(f"Pitch raised to {a_min:,.0f} µm so each opening is "
                         f"{float(prof.clearance_at_um(layers)):g} µm across.")
    elif d.pitch_um > pmax + 1e-9:
        d.pitch_um = pmax
        notes.append(f"Pitch lowered to {pmax:,.0f} µm, the largest cell.")
    if strut:
        if d.height_um is None:                          # auto: the tiers' own height, it follows the cell
            t = tier(d.kind, d.cell, d.shape, d.pitch_um, prof, d.angle)
            if (int(d.nz or 1) * t["layers"] + 1) * dz > hmax + 1e-9:
                d.height_um, d.nz = hmax, None
                notes.append(f"Height held at {d.height_um:,.0f} µm, the tallest lattice.")
        if d.height_um is not None and not _fits(d, prof):
            t = tier(d.kind, d.cell, d.shape, d.pitch_um, prof, d.angle)
            H = float(d.height_um)
            if touched in ("pitch", "angle_slide"):
                best = _widest_pitch(d, prof, int(a_min), int(math.floor(d.pitch_um)), H)
                if best is not None and touched == "pitch":
                    d.pitch_um = float(best)
                    notes.append(f"Pitch held at {best:,.0f} µm: a wider cell needs more than {H:,.0f} µm height.")
                elif best is not None:                   # 1.9: the angle slider moved: the pitch makes room
                    d.pitch_um = float(best)
                    shown = float(d.angle) if d.angle is not None else angle_min_deg(prof)
                    notes.append(f"Pitch lowered to {best:,.0f} µm so a cell fits in {H:,.0f} µm at {shown:g}°.")
            elif touched == "angle" and d.angle is not None:
                lo, hi = angle_min_deg(prof), float(d.angle)
                if _fits(replace(d, angle=None), prof):
                    for _ in range(40):                  # the cell height never falls as the angle steepens
                        mid = (lo + hi) / 2.0
                        if _fits(replace(d, angle=mid), prof):
                            lo = mid
                        else:
                            hi = mid
                    ang = math.floor(lo * 10.0) / 10.0
                    d.angle = ang if ang > angle_min_deg(prof) + 1e-9 else None
                    shown = ang if d.angle is not None else angle_min_deg(prof)
                    notes.append(f"Angle held at {shown:g}°: steeper struts need more than {H:,.0f} µm height.")
            if not _fits(d, prof):                       # the height is raised to one cell
                t = tier(d.kind, d.cell, d.shape, d.pitch_um, prof, d.angle)
                hmin = (t["layers"] + 1) * dz
                d.height_um = hmin
                notes.append(f"Height raised to {hmin:,.0f} µm: one {_cell_word(d)} cell needs it at "
                             f"{t['angle_deg']:.4g}°.")
        if d.nz is not None and d.height_um is not None:
            t = tier(d.kind, d.cell, d.shape, d.pitch_um, prof, d.angle)
            fit = _fit_tiers(d.kind, int(round(d.height_um / dz)) - 1, t["layers"])
            if d.nz > fit or d.nz < 1:
                d.nz = None
        elif d.nz is not None and d.nz < 1:
            d.nz = 1
    else:
        if d.height_um is None:
            d.height_um = 20 * dz
    # the footprint
    nmax = cells_max(d.kind)
    shape = d.shape if strut else d.cell
    if d.size == "width":
        one = footprint_um(d.kind, shape, d.pitch_um, 1, 1)
        w_one = max(one)
        if d.width_um is None:
            d.width_um = max(footprint_um(d.kind, shape, d.pitch_um, d.nx, d.ny))
        if d.width_um < w_one - 1e-6:
            d.width_um = float(math.ceil(w_one))
            notes.append(f"Width raised to {d.width_um:,.0f} µm: one cell is that wide.")
        d.nx, d.ny = cells_in(d.kind, shape, d.pitch_um, d.width_um, nmax)
    else:
        nx, ny = min(nmax, max(1, int(d.nx))), min(nmax, max(1, int(d.ny)))
        if (nx, ny) != (int(d.nx), int(d.ny)):
            notes.append(f"Cells kept within 1 to {nmax}.")
        d.nx, d.ny = nx, ny
    if not strut and trim_um:
        try:
            need = L.lattice_limits("cellular", prof, cell_um=d.pitch_um, cell_shape=d.cell, nx=d.nx, ny=d.ny,
                                    trim_dia_um=float(trim_um)).get("trim_min_cells")
        except ValueError:
            need = None
        if need and (d.nx < need or d.ny < need):
            d.nx, d.ny = max(d.nx, int(need)), max(d.ny, int(need))
            d.size = "cells"
            notes.append(f"Cells raised to {int(need)} so the grid covers the trim circle.")
    return d, notes


# --------------------------------------------------------------------------- #
# the full card's values ↔ the design
# --------------------------------------------------------------------------- #
def from_values(kind: str, values: dict, prof: Any, size: str = "cells", width_um: Optional[float] = None) -> Design:
    """The design the card's values describe (no snap: the card shows its own limits)."""
    v = {p["name"]: p["default"] for p in L.lattice_params(kind) if p["name"] != "name"}
    v.update(dict(values or {}))
    d = Design(kind=kind, pitch_um=float(v.get("cell_um") or 400.0), nx=int(v.get("nx") or 1), ny=int(v.get("ny") or 1),
               size=size, width_um=width_um)
    dz = _dz(prof) if prof is not None else 2.0
    if kind in STRUT_KINDS:
        try:
            d.cell = L.canonical_cell(kind, v.get("cell"))
        except ValueError:
            d.cell = L.CELL_TYPES[kind][0]
        d.shape = v.get("cell_shape") or L.CELL_SHAPES[kind][0]
        d.angle = float(v["strut_angle_deg"]) if v.get("strut_angle_deg") is not None else None
        d.strut_drops = int(v.get("strut_drops") or 1)
        pd = v.get("pillar_drops") if kind == "pillar_strut" else None
        d.pillar_same = pd is None
        d.drops = int(pd) if pd is not None else d.strut_drops
        nz = int(v.get("nz") or 1)
        if v.get("height_um"):
            d.height_um = float(v["height_um"])
            if prof is not None:
                try:
                    t = tier(kind, d.cell, d.shape, d.pitch_um, prof, d.angle)
                    fit = _fit_tiers(kind, int(round(d.height_um / dz)) - 1, t["layers"])
                    d.nz = None if nz == fit else nz
                except ValueError:
                    d.nz = nz
        else:
            d.height_um, d.nz = None, nz                  # auto: the tiers' own height (it follows the cell)
    else:
        d.cell = d.shape = v.get("cell_shape") or "hex"
        d.wall_um = float(v["wall_um"]) if v.get("wall_um") else None
        d.height_um = int(v.get("layers") or 20) * dz
    d.base_pad = bool(v.get("base_pad"))                 # 1.9: the base pad (the card's switch and layers)
    d.pad_layers = int(v.get("pad_layers") or 4)
    return d


def to_values(d: Design, prof: Any) -> dict:
    """The card's values for the design: the keys the builder owns (cell, grid, pitch, cells, tiers, height, angle,
    thickness / wall, layers; 1.9: the base pad and its layers). The height goes as None when it is the tiers' own (the
    card then says "from tiers")."""
    dz = _dz(prof)
    out: dict = {"cell_um": float(d.pitch_um), "nx": int(d.nx), "ny": int(d.ny), "base_pad": bool(d.base_pad),
                 "pad_layers": int(d.pad_layers)}
    if d.kind in STRUT_KINDS:
        n = numbers(d, prof)
        nz = max(1, int(n["nz"]))
        exact = d.height_um is None or abs(float(d.height_um) - (nz * n["tier_layers"] + 1) * dz) < 1e-6
        out.update(cell=d.cell, cell_shape=d.shape, nz=nz, height_um=None if exact else float(d.height_um),
                   strut_angle_deg=None if d.angle is None else float(d.angle))
        if d.kind == "pillar_strut":
            if d.pillar_same:
                out.update(strut_drops=int(d.drops), pillar_drops=None)
            else:
                out.update(strut_drops=int(d.strut_drops), pillar_drops=int(d.drops))
        else:
            out.update(strut_drops=int(d.drops))
    else:
        out.update(cell_shape=d.cell, wall_um=None if d.wall_um is None else float(d.wall_um),
                   layers=max(1, int(round(float(d.height_um or 20 * dz) / dz))))
    return out


def set_drops(d: Design, n: int) -> Design:
    """The pillar diameter set: pillars and struts take it (the card's pillar thickness goes back to "= strut")."""
    return replace(d, drops=int(n), strut_drops=int(n), pillar_same=True)


# --------------------------------------------------------------------------- #
# the preview's geometry (from the cell, not from a slice)
# --------------------------------------------------------------------------- #
def _tier_bounds(n: dict, dz: float, shown: int) -> list[tuple[float, float, int]]:
    """(z0 µm, z1 µm, layers) of the first `shown` tiers, split as the generator splits the height."""
    hl, nz = int(n["layers"]) - 1, max(1, int(n["nz"] or 1))
    base, extra = divmod(hl, nz)
    out, z = [], 0.0
    for t in range(min(nz, shown)):
        m = base + (1 if t < extra else 0)
        out.append((z, z + m * dz, m))
        z += m * dz
    return out


def preview(d: Design, prof: Any, *, max_cells: int = PREVIEW_CELLS, max_tiers: int = PREVIEW_TIERS) -> dict:
    """The segments of the first `max_cells` × `max_cells` cells and `max_tiers` tiers, in µm: {"struts": [(x0, y0, z0,
    x1, y1, z1)], "pillars": [...], "nodes": [(x, y, z)], "walls": [(x0, y0, x1, y1)], "height_um" (shown), "shown":
    (nx, ny, nz), "total": (nx, ny, nz), "strut_um", "pillar_um", "wall_um", "pitch_um", "built_deg",
    "cell_height_um"}. The geometry is the generator's (its grid, the cell's corners and nodes, the tiers as it
    splits the height); the drops themselves are not computed."""
    n = numbers(d, prof)
    dz = _dz(prof)
    px, py = max(1, min(int(d.nx), max_cells)), max(1, min(int(d.ny), max_cells))
    a = float(d.pitch_um)
    out: dict = {"kind": d.kind, "struts": [], "pillars": [], "nodes": [], "walls": [], "pitch_um": a,
                 "total": (int(d.nx), int(d.ny), int(n.get("nz") or 1)), "built_deg": n.get("built_deg"),
                 "cell_height_um": n.get("cell_height_um"), "drop_um": float(prof.arc_diameter_um)}
    if d.kind not in STRUT_KINDS:
        segs, _f = L._wall_segments(d.cell, a / 1000.0, px, py)
        out["walls"] = [(x0 * 1000.0, y0 * 1000.0, x1 * 1000.0, y1 * 1000.0) for (x0, y0), (x1, y1) in segs]
        out.update(height_um=n["height_um"], shown=(px, py, 1), wall_um=n["wall_print_um"],
                   total=(int(d.nx), int(d.ny), 1))
        _lift(out, float(n.get("pad_um") or 0.0))
        out["side"] = side_slab(out, d.cell)
        return out
    if not n.get("nz"):
        out.update(height_um=0.0, shown=(px, py, 0), strut_um=d.strut_drops * prof.arc_diameter_um,
                   pillar_um=d.drops * prof.arc_diameter_um)
        return out
    g = L._Grid(d.shape, a / 1000.0, px, py)
    P = [(float(x) * 1000.0, float(y) * 1000.0) for x, y in g.pts]
    cells = [(ids, (float(c[0]) * 1000.0, float(c[1]) * 1000.0)) for ids, c in g.cells]
    bounds = _tier_bounds(n, dz, max_tiers)
    top = bounds[-1][1]
    S, N = out["struts"], out["nodes"]

    def strut(p, z0, q, z1):
        S.append((p[0], p[1], z0, q[0], q[1], z1))
    cell = L.canonical_cell(d.kind, d.cell)
    if d.kind == "pillar_strut":
        out["pillars"] = [(x, y, 0.0, x, y, top) for x, y in P]
        for t, (z0, z1, m) in enumerate(bounds):
            zm = z0 + (m // 2) * dz
            if cell == "x":
                for i, j in g.edges:
                    strut(P[i], z0, P[j], z1)
                    strut(P[j], z0, P[i], z1)
            elif cell == "node":
                for ids, c in cells:
                    N.append((c[0], c[1], zm))
                    for i in ids:
                        strut(P[i], z0, c, zm)
                        strut(c, zm, P[i], z1)
            else:                                        # pyramid: up to an apex, the next tier inverted
                for ids, c in cells:
                    for i in ids:
                        if t % 2 == 0:
                            strut(P[i], z0, c, z1)
                        else:
                            strut(c, z0, P[i], z1)
                    if t % 2 == 0:
                        N.append((c[0], c[1], z1))
    elif cell == "diamond":
        atoms, bonds = L.diamond_sites(px, py, len(bounds))
        X0, Y0 = -px * a / 2.0, -py * a / 2.0
        level_z = []
        for z0, _z1, m in bounds:
            base, extra = divmod(m, 4)
            k, zs = 0, [0]
            for q in range(4):
                k += base + (1 if q >= 4 - extra else 0)
                zs.append(k)
            level_z += [z0 + zs[q] * dz for q in range(4)]
        level_z.append(bounds[-1][1])

        def xy(qx, qy):
            return (X0 + qx * a / 4.0, Y0 + qy * a / 4.0)
        for (j, qx, qy) in atoms:
            x, y = xy(qx, qy)
            N.append((x, y, level_z[j]))
        for (j, qx, qy), (j1, rx, ry) in bonds:
            strut(xy(qx, qy), level_z[j], xy(rx, ry), level_z[j1])
    else:                                                # truss node / octet: corner nodes at every tier boundary
        zs = [bounds[0][0]] + [b[1] for b in bounds]
        for z in zs:
            for x, y in P:
                N.append((x, y, z))
        for (z0, z1, m) in bounds:
            zm = z0 + (m // 2) * dz
            if cell == "node":
                for ids, c in cells:
                    N.append((c[0], c[1], zm))
                    for i in ids:
                        strut(P[i], z0, c, zm)
                        strut(c, zm, P[i], z1)
            else:
                edge_cells: dict = {}
                for ids, c in cells:
                    for k_ in range(len(ids)):
                        e = (min(ids[k_], ids[(k_ + 1) % len(ids)]), max(ids[k_], ids[(k_ + 1) % len(ids)]))
                        edge_cells.setdefault(e, []).append(c)
                if d.shape == "square":
                    for _ids, c in cells:
                        N.append((c[0], c[1], z0))
                        N.append((c[0], c[1], z1))
                for i, j in g.edges:
                    mid = ((P[i][0] + P[j][0]) / 2.0, (P[i][1] + P[j][1]) / 2.0)
                    N.append((mid[0], mid[1], zm))
                    for p in (P[i], P[j]):
                        strut(p, z0, mid, zm)
                        strut(mid, zm, p, z1)
                    if d.shape == "square":
                        for c in edge_cells.get((i, j), []):
                            strut(c, z0, mid, zm)
                            strut(mid, zm, c, z1)
    out.update(height_um=top, shown=(px, py, len(bounds)), strut_um=d.strut_drops * float(prof.arc_diameter_um),
               pillar_um=d.drops * float(prof.arc_diameter_um))
    _lift(out, float(n.get("pad_um") or 0.0))
    out["side"] = side_slab(out, d.shape)
    return out


def _lift(geo: dict, pad_um: float) -> None:
    """1.9: the base pad under the preview: every strut, pillar and node lifted by the pad's height, the pad's top
    (`pad_um`) recorded for the painter, the shown height the pad's plus the lattice's (walls stand on the pad)."""
    geo["pad_um"] = float(pad_um)
    if pad_um <= 0:
        return
    geo["struts"] = [(a, b, c + pad_um, e, f, g + pad_um) for a, b, c, e, f, g in geo.get("struts", [])]
    geo["pillars"] = [(a, b, c + pad_um, e, f, g + pad_um) for a, b, c, e, f, g in geo.get("pillars", [])]
    geo["nodes"] = [(x, y, z + pad_um) for x, y, z in geo.get("nodes", [])]
    geo["height_um"] = float(geo.get("height_um") or 0.0) + pad_um


#: the side view draws the front row of cells, at most this many cells across (the whole projection is a thicket)
SIDE_CELLS = 3


def side_slab(geo: dict, shape: str) -> dict:
    """The front row of the preview's cells (y within one row of the front, x within `SIDE_CELLS` pitches): what the
    side view draws, so a cell's struts read at a useful size."""
    a = float(geo.get("pitch_um") or 0.0)
    pts = [(s[0], s[1]) for s in geo.get("pillars", []) + geo.get("struts", [])] + \
          [(s[3], s[4]) for s in geo.get("struts", [])] + [(n[0], n[1]) for n in geo.get("nodes", [])] + \
          [(w[0], w[1]) for w in geo.get("walls", [])] + [(w[2], w[3]) for w in geo.get("walls", [])]
    if not pts or a <= 0:
        return {"struts": [], "pillars": [], "nodes": [], "walls": []}
    y_lo = min(q[1] for q in pts)
    x_lo = min(q[0] for q in pts)
    depth = a * math.sqrt(3.0) / 2.0 if shape in ("hex", "triangle") else a
    y_hi = y_lo + depth + 1e-6
    x_hi = x_lo + SIDE_CELLS * a + (a / 2.0 if shape in ("hex", "triangle") else 0.0) + 1e-6

    def inside(*xy):
        return all(y <= y_hi and x <= x_hi for x, y in xy)
    return {"struts": [s for s in geo.get("struts", []) if inside((s[0], s[1]), (s[3], s[4]))],
            "pillars": [s for s in geo.get("pillars", []) if inside((s[0], s[1]))],
            "nodes": [n for n in geo.get("nodes", []) if inside((n[0], n[1]))],
            "walls": [w for w in geo.get("walls", []) if inside((w[0], w[1]), (w[2], w[3]))]}


def angle_step(d: Design, prof: Any, angle: Optional[float], trim_um: Optional[float] = None, *,
               cancel_token: Any = None) -> dict:
    """1.9 (row B8): one position of the angle slider, worked out off the GUI thread: the design `d` (as it was when
    the drag began) at the strut angle `angle` (None = the preset's), re-solved — the height follows when it is the
    tiers' own; a fixed height keeps its tiers that fit and the pitch makes room when one cell no longer fits
    (`solve(…, "angle_slide")`) — with its numbers, its preview and the sliders' new ranges. `cancel_token` is
    checked between the steps (a newer position cancels this one)."""
    def chk() -> None:
        if cancel_token is not None:
            cancel_token.check()
    d = replace(d, angle=None if angle is None else float(angle))
    if d.height_um is not None:
        d.nz = None
    chk()
    d2, notes = solve(d, prof, "angle_slide", trim_um=trim_um)
    chk()
    n = numbers(d2, prof)
    chk()
    geo = preview(d2, prof)
    chk()
    rng = slider_ranges(d2, prof, trim_um=trim_um)
    return {"design": d2, "notes": notes, "numbers": n, "preview": geo, "ranges": rng, "angle": angle}


__all__ = ["Design", "numbers", "solve", "from_values", "to_values", "preview", "drops_for", "set_drops", "tier",
           "angle_min_deg", "pitch_min_um", "footprint_um", "cells_in", "cell_choices", "shape_choices",
           "STRUT_KINDS", "ANGLE_MAX_DEG", "CELL_NAMES", "slider_ranges", "angle_max_deg", "angle_step",
           "pitch_lo_um", "top_height_um", "ANGLE_STEP_DEG"]


# =========================================================================== #
# the widgets
# =========================================================================== #
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal  # noqa: E402
from PySide6.QtGui import QColor, QFont, QPainter, QPen  # noqa: E402
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QSlider, QVBoxLayout, QWidget  # noqa: E402

from . import style as S  # noqa: E402
from .widgets import ElideLabel, KeyValueList, NumberField, ParamRow, SegmentedControl, StatusLine  # noqa: E402

#: a typed value is applied this long after the last key press when it needs no snap (a snap waits for Enter / Tab)
TYPE_MS = 450
#: 1.9 (row B8): the angle slider is worked out at most this often while it moves, and its worker polled this often
#: (display pacing only: no result depends on them)
ANGLE_DEBOUNCE_MS = 40
ANGLE_POLL_MS = 20
#: the angle row's help, and the base pad's (1.9)
ANGLE_HELP = ("Struts lean at this angle from the plate or steeper. It starts at the active preset's critical angle. "
              "Moving it redraws the lattice: the height follows, or a fixed height makes room with a smaller pitch.")
PAD_HELP = ("A dense spiral pad printed under the lattice (the current-collector contact), each layer turned; the "
            "lattice starts on top of it. Its size follows the lattice (or the trim circle).")
#: the full card holds a value the generator refuses (the builder shows the nearest buildable design meanwhile)
REFUSED_LINE = "Advanced holds a refused value: see its field, or move a control here."


def _qc(hex_: str, alpha: Optional[int] = None) -> QColor:
    c = QColor(str(hex_)[:7])
    if alpha is not None:
        c.setAlpha(int(alpha))
    return c


class SliderRow(QWidget):
    """A label over a slider and its number field. `edited(value, final)`: the slider and Enter / Tab are final (a
    value is snapped at once); typing is not (it is applied after a pause only when it needs no snap).
    1.9: `wire_field=False` leaves the field's typing to the owner (the angle row: its slider works live, its field
    snaps when the typing ends); the slider's range is set inside the buildable range (`set_range`)."""

    edited = Signal(float, bool)

    def __init__(self, key: str, text: str, unit: str, *, res: float = 1.0, decimals: int = 0, integer: bool = False,
                 help_text: str = "", field_w: int = 96, wire_field: bool = True,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.key = key
        self.res = float(res)
        v = QVBoxLayout(self)
        v.setContentsMargins(22, 0, 0, 0)                 # lined up with the ParamRows' labels
        v.setSpacing(2)
        self.label = ElideLabel(text, "label")
        self.label.setToolTip(help_text)
        v.addWidget(self.label)
        h = QHBoxLayout()
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(8)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setToolTip(help_text)
        self.field = NumberField(minimum=0.0, maximum=1e9, step=res, decimals=decimals, integer=integer, unit=unit,
                                 value=None)
        self.field.setFixedWidth(field_w)
        self.field.setToolTip(help_text)
        h.addWidget(self.slider, 1)
        h.addWidget(self.field)
        v.addLayout(h)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(TYPE_MS)
        self._timer.timeout.connect(lambda: self._emit(False))
        if wire_field:
            self.slider.valueChanged.connect(self._slid)
            self.field.valueEdited.connect(lambda _v: self._timer.start())
            self.field.editingFinished.connect(lambda: (self._timer.stop(), self._emit(True)))

    def _slid(self, i: int) -> None:
        self.field.setValue(i * self.res)
        self.edited.emit(float(i * self.res), True)

    def _emit(self, final: bool) -> None:
        v = self.field.value()
        if v is not None and self.field.isValid():
            self.edited.emit(float(v), bool(final))

    def set_range(self, lo: float, hi: float) -> None:
        """The slider's ends inside [lo, hi] (1.9: the first position at or above `lo`, the last at or below `hi`,
        so no position lies outside a buildable range)."""
        i_lo = int(math.ceil(float(lo) / self.res - 1e-9))
        i_hi = int(math.floor(float(hi) / self.res + 1e-9))
        self.slider.blockSignals(True)
        self.slider.setRange(i_lo, max(i_lo, i_hi))
        self.slider.setPageStep(max(1, (self.slider.maximum() - self.slider.minimum()) // 20))
        self.slider.blockSignals(False)

    def set_value(self, v: float) -> None:
        self.slider.blockSignals(True)
        i = int(round(float(v) / self.res))
        if i > self.slider.maximum():
            self.slider.setMaximum(i)
        self.slider.setValue(i)
        self.slider.blockSignals(False)
        if not self.field.hasFocus() or self.field.value() != v:
            self.field.blockSignals(True)
            self.field.setValue(float(v))
            self.field.blockSignals(False)

    def value(self) -> Optional[float]:
        return self.field.value()

    def set_text(self, text: str, help_text: str = "") -> None:
        self.label.setText(text)
        if help_text:
            for w in (self.label, self.slider, self.field):
                w.setToolTip(help_text)


class LatticePreview(QWidget):
    """The lattice from its cell geometry, side (x–z) and top (x–y), drawn with the painter (no OpenGL): pillars,
    struts, nodes, walls; the pitch and the cell height marked on the side view."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.geo: Optional[dict] = None
        self.setMinimumHeight(200)
        self.setToolTip(f"Side and top view drawn from the unit cell (up to {PREVIEW_CELLS} × {PREVIEW_CELLS} cells "
                        f"and {PREVIEW_TIERS} tiers are drawn; the numbers are the whole lattice's). Generate builds "
                        "it drop by drop.")

    def set_geometry(self, geo: Optional[dict]) -> None:
        self.geo = geo
        self.update()

    def retheme(self, _theme: str = "") -> None:
        self.update()

    # ------------------------------------------------------------------ painting
    def paintEvent(self, _ev) -> None:                           # noqa: N802 (Qt name)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pal = S.pal()
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(_qc(pal["border"]), 1))
        p.setBrush(_qc(pal["surface_2"]))
        p.drawRoundedRect(r, 6, 6)
        g = self.geo
        f = QFont(self.font())
        f.setPointSizeF(max(7.5, f.pointSizeF() * 0.85))
        p.setFont(f)
        fm = p.fontMetrics()
        th = fm.height()
        if not g:
            p.setPen(_qc(pal["text_muted"]))
            p.drawText(r, int(Qt.AlignmentFlag.AlignCenter), "—")
            p.end()
            return
        pad, gap = 10.0, 14.0
        inner = r.adjusted(pad, pad + th + 2, -pad, -pad - th - 2)
        w_side = (inner.width() - gap) * self._side_share(g)
        side = QRectF(inner.left(), inner.top(), w_side, inner.height())
        top = QRectF(side.right() + gap, inner.top(), inner.width() - w_side - gap, inner.height())
        p.setPen(_qc(pal["text_muted"]))
        p.drawText(QPointF(side.left(), r.top() + pad + fm.ascent()), "Side")
        p.drawText(QPointF(top.left(), r.top() + pad + fm.ascent()), "Top")
        sx, sy, sz = g.get("shown", (0, 0, 0))
        tx, ty, tz = g.get("total", (0, 0, 0))
        foot = f"{sx} × {sy} of {tx} × {ty} cells" if (sx, sy) != (tx, ty) else f"{tx} × {ty} cells"
        if g.get("kind") in STRUT_KINDS and tz and sz != tz:
            foot += f" · {sz} of {tz} tiers"
        p.drawText(QPointF(r.left() + pad, r.bottom() - pad + 1), foot)
        self._side(p, side, g, pal, fm)
        self._top(p, top, g, pal)
        p.end()

    @staticmethod
    def _side_share(g: dict) -> float:
        """The side view's share of the width: more for a flat lattice, less for a tall one (0.4–0.7)."""
        sl = g.get("side") or g
        xs = [s[0] for s in sl.get("pillars", []) + sl.get("struts", [])] + [w[0] for w in sl.get("walls", [])]
        H = float(g.get("height_um") or 0.0)
        if not xs or H <= 0:
            return 0.56
        asp = max(1e-3, (max(xs) - min(xs) + float(g.get("pitch_um") or 0.0) * 0.2) / H)
        return min(0.7, max(0.4, 0.5 + 0.12 * math.log2(asp)))

    @staticmethod
    def _extent(vals: list, pad_um: float) -> tuple[float, float]:
        if not vals:
            return (-1.0, 1.0)
        lo, hi = min(vals) - pad_um, max(vals) + pad_um
        return (lo, hi) if hi > lo else (lo - 1.0, hi + 1.0)

    def _side(self, p: QPainter, box: QRectF, g: dict, pal: dict, fm) -> None:
        H = float(g.get("height_um") or 0.0)
        sl = g.get("side") or g
        pil, st, nodes, walls = sl.get("pillars", []), sl.get("struts", []), sl.get("nodes", []), sl.get("walls", [])
        rad = max(float(g.get("pillar_um") or 0.0), float(g.get("strut_um") or 0.0), float(g.get("wall_um") or 0.0)) / 2
        xs = [s[0] for s in pil + st] + [s[3] for s in pil + st] + [n[0] for n in nodes] + \
             [w[0] for w in walls] + [w[2] for w in walls]
        x0, x1 = self._extent(xs, rad)
        if H <= 0:
            return
        lab_w = fm.horizontalAdvance("h 0,000 µm") + 6
        avail = QRectF(box.left(), box.top(), max(10.0, box.width() - lab_w), max(10.0, box.height() - fm.height() - 4))
        s = min(avail.width() / (x1 - x0), avail.height() / H)
        ox = avail.left() + (avail.width() - (x1 - x0) * s) / 2.0
        base = avail.top() + (avail.height() + H * s) / 2.0

        def X(x):
            return ox + (x - x0) * s

        def Z(z):
            return base - z * s
        p.setPen(QPen(_qc(pal["border_strong"]), 1.5))
        p.drawLine(QPointF(X(x0), base), QPointF(X(x1), base))
        pad = float(g.get("pad_um") or 0.0)
        if pad > 0:                                 # 1.9: the base pad, a band on the plate (at least 3 px)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(_qc(pal["text_muted"], 120))
            hp = max(3.0, pad * s)
            p.drawRect(QRectF(X(x0), base - hp, (x1 - x0) * s, hp))
        if walls:                                   # walls stand from the plate (or the pad) to the top
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(_qc(pal["text_muted"], 150))
            w = float(g.get("wall_um") or 0.0)
            for a_, _b, c_, _d in walls:
                lo, hi = min(a_, c_) - w / 2.0, max(a_, c_) + w / 2.0
                p.drawRect(QRectF(X(lo), Z(H), max(1.0, (hi - lo) * s), (H - pad) * s))
        pw = max(1.5, min(4.0, float(g.get("pillar_um") or 0.0) * s))
        p.setPen(QPen(_qc(pal["text_muted"], 220), pw, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
        for x, _y, za, _x, _y2, zb in pil:
            p.drawLine(QPointF(X(x), Z(za)), QPointF(X(x), Z(zb)))
        sw = max(1.0, min(2.5, float(g.get("strut_um") or 0.0) * s))
        ys = [q[1] for q in st] + [q[4] for q in st]
        y_lo, y_hi = (min(ys), max(ys)) if ys else (0.0, 1.0)
        span = max(1e-6, y_hi - y_lo)
        col = _qc(pal["accent_text"])
        for x0_, y0_, z0_, x1_, y1_, z1_ in sorted(st, key=lambda q: -(q[1] + q[4])):     # back to front
            depth = ((y0_ + y1_) / 2.0 - y_lo) / span                                    # 0 = the front row
            col.setAlpha(int(235 - 150 * depth))
            p.setPen(QPen(col, sw, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(X(x0_), Z(z0_)), QPointF(X(x1_), Z(z1_)))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(_qc(pal["text"]))
        nr = max(1.5, min(2.5, sw))
        for x, _y, z in nodes:
            p.drawEllipse(QPointF(X(x), Z(z)), nr, nr)
        # the marks: the cell height (right) and the pitch (under the plate)
        p.setPen(QPen(_qc(pal["text_muted"]), 1))
        ch = g.get("cell_height_um")
        if ch and g.get("kind") in STRUT_KINDS:
            xr = X(x1) + 5
            p.drawLine(QPointF(xr, Z(pad)), QPointF(xr, Z(pad + ch)))
            for z in (pad, pad + ch):
                p.drawLine(QPointF(xr - 3, Z(z)), QPointF(xr + 3, Z(z)))
            p.drawText(QPointF(xr + 5, Z(pad + ch / 2.0) + fm.ascent() / 2.0), f"h {ch:,.0f} µm")
        a = float(g.get("pitch_um") or 0.0)
        if a > 0:
            xa = X(x0 + rad)
            yb = base + 4
            p.drawLine(QPointF(xa, yb), QPointF(xa + a * s, yb))
            for xx in (xa, xa + a * s):
                p.drawLine(QPointF(xx, yb - 3), QPointF(xx, yb + 3))
            ang = g.get("built_deg")
            txt = f"a {a:,.0f} µm" + (f" · {ang:.1f}°" if ang else "")
            p.drawText(QPointF(xa, yb + fm.ascent() + 2), txt)

    def _top(self, p: QPainter, box: QRectF, g: dict, pal: dict) -> None:
        pil, st, nodes, walls = g.get("pillars", []), g.get("struts", []), g.get("nodes", []), g.get("walls", [])
        rad = max(float(g.get("pillar_um") or 0.0), float(g.get("wall_um") or 0.0)) / 2.0
        xs = [s[0] for s in pil + st] + [s[3] for s in pil + st] + [n[0] for n in nodes] + \
             [w[0] for w in walls] + [w[2] for w in walls]
        ys = [s[1] for s in pil + st] + [s[4] for s in pil + st] + [n[1] for n in nodes] + \
             [w[1] for w in walls] + [w[3] for w in walls]
        if not xs:
            return
        x0, x1 = self._extent(xs, rad)
        y0, y1 = self._extent(ys, rad)
        s = min(box.width() / (x1 - x0), box.height() / (y1 - y0))
        ox = box.left() + (box.width() - (x1 - x0) * s) / 2.0
        oy = box.top() + (box.height() + (y1 - y0) * s) / 2.0

        def P(x, y):
            return QPointF(ox + (x - x0) * s, oy - (y - y0) * s)
        if walls:
            w = max(1.0, float(g.get("wall_um") or 0.0) * s)
            p.setPen(QPen(_qc(pal["text_muted"], 230), w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            for a_, b_, c_, d_ in walls:
                p.drawLine(P(a_, b_), P(c_, d_))
        sw = max(1.0, min(2.0, float(g.get("strut_um") or 0.0) * s))
        p.setPen(QPen(_qc(pal["accent_text"], 170), sw, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for x0_, y0_, _z0, x1_, y1_, _z1 in st:
            p.drawLine(P(x0_, y0_), P(x1_, y1_))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(_qc(pal["text_muted"]))
        pr = max(2.0, min(5.0, float(g.get("pillar_um") or 0.0) / 2.0 * s))
        for x, y, *_rest in pil:
            p.drawEllipse(P(x, y), pr, pr)
        p.setBrush(_qc(pal["text"]))
        nr = max(1.5, min(2.5, sw))
        seen = set()
        for x, y, _z in nodes:
            k = (round(x, 1), round(y, 1))
            if k in seen:
                continue
            seen.add(k)
            p.drawEllipse(P(x, y), nr, nr)


class SimpleBuilder(QWidget):
    """The simple builder (see the module docstring): `changed(values, touched)` with the card's values for the
    design on screen whenever the user moves a control; `load(kind, values, prof)` takes the card's values back (no
    snap, no signal)."""

    changed = Signal(object, str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._prof: Any = None
        self.design = Design()
        self.notes: list[str] = []
        self._trim: Optional[float] = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.cell = QComboBox()
        self.cell.currentIndexChanged.connect(lambda _i: self._pick("cell"))
        self.cell_row = ParamRow("lb_cell", "Unit cell", self.cell, field_w=150,
                                 help_text="The repeating cell: the lattice is this cell side by side and stacked.")
        lay.addWidget(self.cell_row)
        self.grid = QComboBox()
        self.grid.currentIndexChanged.connect(lambda _i: self._pick("grid"))
        self.grid_row = ParamRow("lb_grid", "Grid", self.grid, field_w=150,
                                 help_text="Hex: the cells on a triangular grid. Square: a square grid.")
        lay.addWidget(self.grid_row)
        # 1.9 (row B8): the angle is a slider too — it re-solves the height (or the pitch) and redraws the preview as
        # it moves (worked out off the GUI thread); its field snaps a typed value when the typing ends
        self.angle_row = SliderRow("lb_angle", "Critical angle", "°", res=ANGLE_STEP_DEG, decimals=2,
                                   wire_field=False, help_text=ANGLE_HELP)
        self.angle = self.angle_row.field
        self.angle.editingFinished.connect(lambda: self._typed("angle", self.angle.value()))
        self.angle_row.slider.valueChanged.connect(self._angle_slid)
        self.angle_row.slider.sliderReleased.connect(self._angle_released)
        lay.addWidget(self.angle_row)
        self.diam = NumberField(minimum=0.0, maximum=1e9, step=30.0, decimals=1, unit="µm", value=None)
        self.diam.editingFinished.connect(lambda: self._typed("drops" if self.design.kind in STRUT_KINDS else "wall",
                                                              self.diam.value()))
        self.diam_row = ParamRow("lb_diam", "Pillar diameter", self.diam, field_w=120, help_text="")
        lay.addWidget(self.diam_row)
        self.pitch = SliderRow("lb_pitch", "Pitch", "µm", res=1.0, decimals=0)
        self.pitch.edited.connect(lambda v, fin: self._moved("pitch", v, fin))
        lay.addWidget(self.pitch)
        self.height = SliderRow("lb_height", "Height", "µm", res=2.0, decimals=0,
                                help_text="The whole lattice, without a pad or cap. It holds as many cells as fit; "
                                          "the struts steepen a little to fill it.")
        self.height.edited.connect(lambda v, fin: self._moved("height", v, fin))
        lay.addWidget(self.height)
        self.size = SegmentedControl([("cells", "Cells", None, "Set the cells across (x and y)"),
                                      ("width", "Width", None, "Set the footprint's width: the cells that fit")],
                                     current="cells")
        self.size.changed.connect(lambda _k: self._pick("size"))
        lay.addWidget(ParamRow("lb_size", "Footprint", self.size, field_w=150,
                               help_text="Cells across, or a width the cells fill (a square footprint). Different "
                                         "counts in x and y: Advanced."))
        self.cells = SliderRow("lb_cells", "Cells across", "", res=1.0, integer=True,
                               help_text="Cells in x and in y. Different counts: Advanced.")
        self.cells.edited.connect(lambda v, fin: self._moved("cells", v, fin))
        lay.addWidget(self.cells)
        self.width = SliderRow("lb_width", "Width", "µm", res=10.0, decimals=0,
                               help_text="The footprint's width and depth: as many cells as fit in it.")
        self.width.edited.connect(lambda v, fin: self._moved("width", v, fin))
        lay.addWidget(self.width)
        # 1.9 (row B6): a base pad under the lattice, offered (off until chosen); the card's switch and layers
        from PySide6.QtWidgets import QCheckBox
        self.pad = QCheckBox("Base pad")
        self.pad.setToolTip(PAD_HELP)
        self.pad.setAccessibleName("Base pad")
        self.pad.toggled.connect(lambda _on: self._pad("on"))
        pad_wrap = QWidget()
        pw = QHBoxLayout(pad_wrap)
        pw.setContentsMargins(22, 0, 0, 0)                # lined up with the rows' labels
        pw.addWidget(self.pad)
        pw.addStretch(1)
        lay.addWidget(pad_wrap)
        self.pad_layers = NumberField(minimum=1, maximum=pad_layers_max("pillar_strut"), step=1, integer=True,
                                      value=4)
        self.pad_layers.editingFinished.connect(lambda: self._pad("layers"))
        self.pad_row = ParamRow("lb_pad_layers", "Pad layers", self.pad_layers, field_w=120,
                                help_text="Layers of the base pad; the lattice starts on top of them.")
        self.pad_row.hide()
        lay.addWidget(self.pad_row)
        self.preview = LatticePreview()
        lay.addWidget(self.preview)
        self.readout = KeyValueList(label_w=84)
        lay.addWidget(self.readout)
        self.line = StatusLine("info", "", small=True)
        self.line.hide()
        lay.addWidget(self.line)
        self._loading = False
        # the angle slider's live work: a short timer between positions, one worker at a time (cancelled by a newer
        # position and when the window closes), its result polled on the GUI thread
        self._angle_base: Optional[Design] = None         # the design as it was when the drag began
        self._angle_want: Optional[float] = None
        self._angle_job: Any = None
        self._angle_dirty = False                         # shown, not yet written to the card (the slider is held)
        self._angle_timer = QTimer(self)
        self._angle_timer.setSingleShot(True)
        self._angle_timer.setInterval(ANGLE_DEBOUNCE_MS)
        self._angle_timer.timeout.connect(self._angle_start)
        self._angle_poll = QTimer(self)
        self._angle_poll.setInterval(ANGLE_POLL_MS)
        self._angle_poll.timeout.connect(self._angle_poll_tick)
        self.setEnabled(False)

    # ------------------------------------------------------------------ in
    def set_trim(self, trim_um: Optional[float]) -> None:
        self._trim = float(trim_um) if trim_um else None

    def load(self, kind: str, values: dict, prof: Any) -> None:
        """The card's values (no snap: the card shows its own limits); keeps the footprint mode while it fits."""
        self._prof = prof
        self.setEnabled(prof is not None)
        size = self.design.size if self.design.kind == kind else "cells"
        d = from_values(kind, values, prof, size="cells")
        if size == "width" and self.design.kind == kind and prof is not None:
            w = self.design.width_um
            if w and cells_in(kind, d.shape if kind in STRUT_KINDS else d.cell, d.pitch_um, w, cells_max(kind)) == \
                    (d.nx, d.ny):
                d.size, d.width_um = "width", w
        self.design = d
        self.notes = []
        self._show()

    def apply_profile(self, prof: Any) -> Optional[dict]:
        """The preset changed: the design re-snapped (an angle below the new critical angle is raised, a height too low
        for one cell is raised). Returns the card's values when they change, else None."""
        self._prof = prof
        self.setEnabled(prof is not None)
        if prof is None:
            return None
        try:
            before = to_values(self.design, prof)
        except ValueError:
            before = None
        d, notes = solve(self.design, prof, "profile", trim_um=self._trim)
        self.design = d
        self.notes = notes
        self._show()
        after = to_values(d, prof)
        return after if notes or after != before else None

    # ------------------------------------------------------------------ user
    def _pick(self, what: str) -> None:
        if self._loading or self._prof is None:
            return
        d = replace(self.design)
        if what == "cell":
            d.cell = str(self.cell.currentData())
            if d.kind not in STRUT_KINDS:
                d.shape = d.cell
            if d.height_um is not None:
                d.nz = None
        elif what == "grid":
            d.shape = str(self.grid.currentData())
            if d.height_um is not None:
                d.nz = None
        elif what == "size":
            d.size = self.size.current()
            if d.size == "width":
                d.width_um = math.ceil(max(numbers(d, self._prof)["footprint_um"]))
        self._apply(d, what, True)

    def _typed(self, what: str, v: Optional[float]) -> None:
        if self._loading or self._prof is None or v is None:
            return
        d = replace(self.design)
        note = None
        if what == "angle":
            if d.angle is None and abs(float(v) - angle_min_deg(self._prof)) < 1e-9:
                return
            if d.angle is not None and abs(float(v) - float(d.angle)) < 1e-9:
                return
            d.angle = float(v)
            if d.height_um is not None:
                d.nz = None
        elif what == "drops":
            n, note = drops_for(float(v), self._prof)
            if n == d.drops and note is None and d.pillar_same:
                return
            d = set_drops(d, n)
        else:
            if d.wall_um is not None and abs(float(v) - d.wall_um) < 1e-9:
                return
            d.wall_um = float(v)
        self._apply(d, what, True, pre=[note] if note else [])

    def _moved(self, what: str, v: float, final: bool) -> None:
        if self._loading or self._prof is None:
            return
        d = replace(self.design)
        if what == "pitch":
            if abs(v - d.pitch_um) < 1e-9:
                return
            d.pitch_um = float(v)
            if d.height_um is not None:
                d.nz = None
        elif what == "height":
            if d.height_um is not None and abs(v - d.height_um) < 1e-9:
                return
            d.height_um = float(v)
            d.nz = None
        elif what == "cells":
            n = int(round(v))
            if d.size == "cells" and n == d.nx == d.ny:
                return
            d.size, d.nx, d.ny = "cells", n, n
        elif what == "width":
            if d.width_um is not None and abs(v - d.width_um) < 1e-9:
                return
            d.size, d.width_um = "width", float(v)
        self._apply(d, what, final)

    def _apply(self, d: Design, touched: str, final: bool, pre: Optional[list] = None) -> None:
        d2, notes = solve(d, self._prof, touched, trim_um=self._trim)
        notes = list(pre or []) + notes
        if notes and not final:
            return                                         # a typed value is snapped when the typing ends
        self.design = d2
        self.notes = notes
        self._show()
        self.changed.emit(to_values(d2, self._prof), touched)

    # ------------------------------------------------------------------ 1.9 (row B6): the base pad
    def _pad(self, what: str) -> None:
        if self._loading or self._prof is None:
            return
        d = replace(self.design)
        if what == "on":
            if bool(self.pad.isChecked()) == bool(d.base_pad):
                return
            d.base_pad = bool(self.pad.isChecked())
        else:
            v = self.pad_layers.value()
            if v is None or not self.pad_layers.isValid() or int(v) == int(d.pad_layers):
                return
            d.pad_layers = int(v)
        self._apply(d, "pad", True)

    # ------------------------------------------------------------------ 1.9 (row B8): the angle slider, live
    def _angle_slid(self, i: int) -> None:
        """A new angle position: shown in the field at once, worked out off the GUI thread (at most every
        ANGLE_DEBOUNCE_MS while it moves); the lowest position is the preset's own angle."""
        if self._loading or self._prof is None or self.design.kind not in STRUT_KINDS:
            return
        sl = self.angle_row.slider
        ang = None if i <= sl.minimum() else round(i * ANGLE_STEP_DEG, 6)
        if self._angle_base is None:
            self._angle_base = replace(self.design)
        self._angle_want = ang
        self.angle.blockSignals(True)
        self.angle.setValue(float(ang) if ang is not None else angle_min_deg(self._prof))
        self.angle.blockSignals(False)
        if not self._angle_timer.isActive():
            self._angle_timer.start()

    def _angle_start(self) -> None:
        if self._angle_base is None or self._prof is None:
            return
        job = self._angle_job
        if job is not None and job.running:
            job.cancel()                                   # a newer position: the older one stops
        from .tasks import ThreadJob
        self._angle_job = ThreadJob(angle_step, replace(self._angle_base), self._prof, self._angle_want, self._trim,
                                    name="ajslice-lattice-angle")
        self._angle_poll.start()

    def _angle_poll_tick(self) -> None:
        job = self._angle_job
        if job is None or job.running:
            return
        self._angle_poll.stop()
        self._angle_job = None
        if job.cancelled:
            return
        try:
            res = job.future.result()
        except BaseException:                              # noqa: BLE001 — display only: the slider stays usable
            log.debug("lattice angle step", exc_info=True)
            return
        self.design = res["design"]
        self.notes = list(res["notes"])
        self._show(pre=res)
        if self._angle_timer.isActive() or self.angle_row.slider.isSliderDown():
            self._angle_dirty = True                       # still moving: the card takes it when the slider stops
        else:
            self._angle_commit()

    def _angle_released(self) -> None:
        if self._angle_timer.isActive() or self._angle_job is not None:
            return                                         # the last position's result commits when it arrives
        if self._angle_dirty:
            self._angle_commit()
        else:
            self._angle_base = None

    def _angle_commit(self) -> None:
        """The angle the slider stopped at goes to the card (one change, one undo step)."""
        self._angle_base = None
        self._angle_dirty = False
        self.changed.emit(to_values(self.design, self._prof), "angle")

    def settle(self, timeout_s: float = 10.0) -> None:
        """Tests / demos: the angle slider's pending position worked out now and its result shown."""
        if self._angle_timer.isActive():
            self._angle_timer.stop()
            self._angle_start()
        job = self._angle_job
        if job is not None:
            job.join(timeout_s)
            self._angle_poll_tick()

    def stop_preview(self, wait_s: float = 1.0) -> None:
        """The window closes: the angle slider's worker is cancelled and waited for (briefly: it is light)."""
        self._angle_timer.stop()
        self._angle_poll.stop()
        job = self._angle_job
        if job is not None and job.running:
            job.cancel()
            job.join(wait_s)

    # ------------------------------------------------------------------ out
    def note(self) -> str:
        """The one line shown (the first snap), or ""."""
        return self.notes[0] if self.notes else ""

    def _show(self, pre: Optional[dict] = None) -> None:
        """The design on screen; `pre` (the angle slider's worker): its numbers, preview and ranges, not recomputed."""
        d, prof = self.design, self._prof
        self._loading = True
        try:
            strut = d.kind in STRUT_KINDS
            self.cell.blockSignals(True)
            self.cell.clear()
            for k, t in cell_choices(d.kind):
                self.cell.addItem(t, k)
            self.cell.setCurrentIndex(max(0, self.cell.findData(d.cell)))
            self.cell.blockSignals(False)
            self.grid.blockSignals(True)
            self.grid.clear()
            for k in shape_choices(d.kind, d.cell):
                self.grid.addItem(k.capitalize(), k)
            self.grid.setCurrentIndex(max(0, self.grid.findData(d.shape)))
            self.grid.blockSignals(False)
            self.grid_row.setVisible(strut)
            self.angle_row.setVisible(strut)
            self.size.set_current(d.size)
            self.cells.setVisible(d.size == "cells")
            self.width.setVisible(d.size == "width")
            self.pad.blockSignals(True)
            self.pad.setChecked(bool(d.base_pad))
            self.pad.blockSignals(False)
            self.pad_row.setVisible(bool(d.base_pad))
            if not self.pad_layers.hasFocus():
                self.pad_layers.blockSignals(True)
                self.pad_layers.setValue(int(d.pad_layers))
                self.pad_layers.blockSignals(False)
            if prof is None:
                self.preview.set_geometry(None)
                return
            dd = float(prof.arc_diameter_um)
            dragging = self.angle_row.slider.isSliderDown()
            if strut:
                th_min = angle_min_deg(prof)
                if not dragging:
                    self.angle.setValue(float(d.angle) if d.angle is not None else th_min)
                self.diam_row.label.setText("Pillar diameter" if d.kind == "pillar_strut" else "Strut diameter")
                tip = (f"Whole drops of {dd:g} µm (1 to {int(L.STRUT_DROPS_MAX)}); the struts take the same. "
                       "A different strut thickness: Advanced.")
                self.diam.set_unit("µm")
                self.diam._step = dd
                self.diam.setValue(d.drops * dd)
            else:
                self.diam_row.label.setText("Wall thickness")
                lw = float(prof.line_width_um)
                tip = f"One printed line is {lw:g} µm, the thinnest wall; thicker walls are drawn as loops."
                self.diam._step = 1.0
                self.diam.setValue(float(d.wall_um) if d.wall_um else lw)
            for w in (self.diam_row.label, self.diam):
                w.setToolTip(tip)
            refused = False
            if pre is not None:
                n, geo, rng = pre["numbers"], pre["preview"], pre["ranges"]
            else:
                try:
                    n = numbers(d, prof)
                except ValueError:                         # the full card holds a value the generator refuses:
                    refused = True                         # show the nearest buildable design, change nothing
                    d = solve(d, prof, "")[0]
                    n = numbers(d, prof)
                geo = preview(d, prof)
                rng = slider_ranges(d, prof, trim_um=self._trim)
            self.pitch.set_text("Pitch", "Centre-to-centre distance of neighbouring cells. Smaller pitch: more "
                                         "cells and tiers in the same space." if strut else
                                "Centre-to-centre distance of neighbouring cells.")
            # 1.9 (row B8): every slider spans what the lattice can build (`slider_ranges` says how each end is solved)
            self.pitch.set_range(*rng["pitch"])
            self.pitch.set_value(d.pitch_um)
            dz = _dz(prof)
            self.height.res = dz
            self.height.field._step = dz
            self.height.set_range(*rng["height"])
            self.height.set_value(float(n["height_um"]))
            if strut and not dragging:
                self.angle_row.set_range(*rng["angle"])
                sl = self.angle_row.slider
                sl.blockSignals(True)
                sl.setValue(sl.minimum() if d.angle is None else int(round(float(d.angle) / ANGLE_STEP_DEG)))
                sl.blockSignals(False)
            self.cells.set_range(*rng["cells"])
            self.cells.set_value(d.nx)
            self.width.set_range(*rng["width"])
            if d.width_um:
                self.width.set_value(float(d.width_um))
            self.preview.set_geometry(geo)
            self._readout(n, d)
            t = REFUSED_LINE if refused else self.note()
            self.line.set("warn" if refused else "info", _esc(t))
            self.line.setToolTip("\n".join(self.notes[1:]))
            self.line.setVisible(bool(t))
        finally:
            self._loading = False

    def _readout(self, n: dict, d: Optional[Design] = None) -> None:
        d = d or self.design
        self.readout.clear()
        fp = n["footprint_um"]
        wide = max(fp) > L.FOOTPRINT_MAX_MM * 1000.0 + 1e-6
        if d.kind in STRUT_KINDS:
            built = n.get("built_deg")
            self.readout.add("Struts", (f"{built:.1f}° · min {n['angle_deg']:.4g}°" if built else "—"),
                             tooltip="The shallowest strut as built and the angle asked. Whole layers per strut "
                                     "make the built angle a little steeper (est.).")
            ch = n.get("cell_height_um")
            self.readout.add("Cell", f"{d.pitch_um:,.0f} × {ch:,.0f} µm" if ch else "—",
                             tooltip=f"One cell, wide × tall: {n['levels']} strut level(s) of {n['m1']} layers each "
                                     f"at the asked angle ({n['tier_um']:,.0f} µm); spare layers of the height steepen "
                                     "the struts.")
            nz = int(n["nz"])
            self.readout.add("Cells", f"{d.nx} × {d.ny} · {nz} tier{'s' if nz != 1 else ''}",
                             tooltip="Cells in x × y, and the cells stacked in the height.")
        else:
            self.readout.add("Openings", f"{n['opening_um']:,.0f} µm",
                             tooltip="Inside each cell, between the printed walls (est.).")
            self.readout.add("Cells", f"{d.nx} × {d.ny}", tooltip="Cells in x × y.")
        self.readout.add("Footprint", f"{fp[0] / 1000:.2f} × {fp[1] / 1000:.2f} mm" + (" · over 8 mm" if wide else ""),
                         tooltip=("Rule of thumb: no more than 8 mm wide (a footprint warning)." if wide else
                                  "The nominal footprint, without a trim circle."), sev="warn" if wide else None)
        if n.get("pad_layers"):                            # 1.9 (row B6)
            k = int(n["pad_layers"])
            self.readout.add("Base pad", f"{k} layer{'s' if k != 1 else ''} · {float(n['pad_um']):,.4g} µm",
                             tooltip="Printed under the lattice; the lattice starts on top of it (est. at the layer "
                                     "height).")

    def retheme(self, theme: str = "") -> None:
        self.preview.update()
        self.line.retheme(theme or S.current_theme())


def _esc(text: Any) -> str:
    import html
    return html.escape(str(text), quote=False)


__all__ += ["SimpleBuilder", "LatticePreview", "SliderRow"]
