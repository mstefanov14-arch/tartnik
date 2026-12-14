"""
ajslice.lisp.dxf — OPTIONAL archive/interchange export of a plan as DXF (R2010, ezdxf).

The lab route is AutoLISP → AutoCAD → APPLOAD → command → VMTools extension (inside
AutoCAD) → .prg.  DXF is NOT part of that route and is never mentioned in run sheets
or route text; VMTools is an AutoCAD extension, so a print always goes through the
.lsp.  This module only writes an archive copy (e.g. for viewers without AutoCAD)
that mirrors `emit.emit_lisp` entity-for-entity, so the archive and the .lsp agree:

  * same layers (names + colours),
  * calibration square (closed LWPOLYLINE) first, then the two LABEL texts
    (`emit.label_lines` — one definition for both formats),
  * geometry layer-first with GLOBAL k; within a layer in the plan's print order
    (`lisp.order.layer_entities` — the same tours, reversed / rotated paths and
    growth-matched extra / left-out drops as the .lsp; v0.7),
  * passes honoured by appending (passes − 1) extra copies of the geometry
    after the first full pass — what AutoCAD's `._copy` loop leaves in the
    drawing database,
  * ARC angles in DEGREES (emit.py writes radians for entmake), end angle =
    start + sweep, both normalised to [0, 360);
  * LWPOLYLINE bulges carried as vertex bulge values (format 'xyb').

[VERIFY] (only if anyone ever wants to feed an archive DXF to VMTools — not the lab
route): VMTools has only ever converted drawings built by the .lsp inside AutoCAD.
"""
from __future__ import annotations

import logging
import math
from collections import Counter
from pathlib import Path
from typing import Optional, Union

import ezdxf

from ..model import BandSpec, BuildPlan, Column, PathFeature
from ..rules.constraints import validate_name
from .emit import LAYER_COLORS, label_lines
from .order import drawn_passes, layer_entities, plan_start, seq_layer, tour_cache

log = logging.getLogger(__name__)

DXF_VERSION = "R2010"


def _deg(a_rad: float) -> float:
    return math.degrees(a_rad) % 360.0


def _add_poly(msp, pf_vertices, pf_bulges, closed: bool, layer: str) -> None:
    pts = [(x, y, (pf_bulges[i] if i < len(pf_bulges) else 0.0))
           for i, (x, y) in enumerate(pf_vertices)]
    msp.add_lwpolyline(pts, format="xyb", close=closed, dxfattribs={"layer": layer})


def _add_text(msp, x: float, y: float, h: float, s: str, layer: str) -> None:
    t = msp.add_text(s.replace('"', "'"), height=h, dxfattribs={"layer": layer})
    t.set_placement((round(x, 3), round(y, 3)))


def emit_dxf(plan: BuildPlan, out_dir: Union[Path, str], *, name: Optional[str] = None,
             band: Optional[BandSpec] = None) -> Path:
    """Write `<name>.dxf` (whole plan, or one band when `band` is given) and
    return its path.  Entity order matches `emit_lisp` for the same arguments."""
    p = plan.profile
    name = name or plan.name
    probs = validate_name(name)
    if probs:
        raise ValueError("; ".join(probs))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.dxf"

    k0 = band.k_start if band else 0
    k1 = band.k_end if band else plan.n_layers
    passes = max(1, plan.passes)

    cols_active: list[Column] = [c for c in plan.columns if c.k_end > k0 and c.k_start < k1]
    paths_active: list[PathFeature] = [pf for pf in plan.paths if k0 <= pf.k < k1]
    n_arcs = sum(max(0, 1 + int(c.extra_drops.get(k, 0))) for c in cols_active for (k, _, _) in c.centers
                 if k0 <= k < k1)
    predicted = (n_arcs + len(paths_active)) * passes

    doc = ezdxf.new(DXF_VERSION)
    doc.header["$INSUNITS"] = 4          # millimetres
    msp = doc.modelspace()

    # layers — same names/colours as emit_lisp
    layer_names: list[str] = []
    for c in cols_active:
        if c.layer_name not in layer_names:
            layer_names.append(c.layer_name)
    for pf in paths_active:
        if pf.layer_name not in layer_names:
            layer_names.append(pf.layer_name)
    ref = getattr(plan, "reference_set", None)
    if ref is not None:                  # the reference set (ajslice.refset): its own layer, as in the .lsp
        from ..refset import REF_LAYER
        layer_names.append(REF_LAYER)
        _s, rk0, rk1 = ref.file_range(plan, band)
        predicted += 2 * max(0, rk1 - rk0) * passes
    for ln in layer_names:
        doc.layers.add(ln, color=LAYER_COLORS.get(ln.split("_")[0], 1))
    doc.layers.add("CALIB_BOX", color=3)
    doc.layers.add("LABEL", color=6)

    # calibration square — Tartnik 1.7a (A10): drawn by the first file of a print only, as
    # `lisp.bands.emit_bands` writes the .lsp of a later band (`later_file_plan`: no mark, the label at the origin)
    box = plan.cal_box_mm if (band is None or int(band.index) <= 1) else None
    if box:
        h = box / 2.0
        _add_poly(msp, [(-h, -h), (h, -h), (h, h), (-h, h)], [0, 0, 0, 0], True, "CALIB_BOX")

    # label block (same strings as emit_lisp)
    lab1, lab2 = label_lines(plan, name, band, predicted)
    ybase = -(box / 2.0 + 0.5) if box else -0.5
    xlab = -4.8 if box else 0.0
    _add_text(msp, xlab, ybase, 0.25, lab1, "LABEL")
    _add_text(msp, xlab, ybase - 0.35, 0.25, lab2, "LABEL")

    # geometry, layer-first, k GLOBAL, in the .lsp's print order — one pass, then duplicated for passes−1
    by_k: dict = {}
    for pf in paths_active:
        by_k.setdefault(pf.k, []).append(pf)
    order = getattr(plan, "order", "rows") or "rows"
    start = plan_start(plan)
    pos = start
    cache = tour_cache(plan)
    layers_out = []
    # alternate starts with copy passes: every pass drawn out, as `emit_lisp` writes it (`lisp.order.drawn_passes`);
    # the reference set at the end of each of the file's layers, in every drawn pass (merge of 1.9 A2e and A3g)
    reps = passes if drawn_passes(plan) else 1
    for r in range(reps):
        part = []
        for k in range(k0, k1):
            kw = {"seq_k": seq_layer(k, k0, k1, passes, r)} if reps > 1 else {}
            ents_k, _t, pos = layer_entities(plan, k, band, order=order, paths=by_k.get(k, []), start=start, pos=pos,
                                             cache=cache, **kw)
            if ents_k:
                part.append((k, ents_k))
        if ref is not None:
            from ..refset import merge_layers
            part = merge_layers(plan, band, part, start)[0]
        layers_out.extend(e for _k, e in part if e)

    def one_pass() -> None:
        for ents_k in layers_out:
            for e in ents_k:
                if e.kind == "arc":
                    msp.add_arc((e.cx, e.cy), e.r, _deg(e.a0), _deg(e.a1), dxfattribs={"layer": e.layer_name})
                else:
                    _add_poly(msp, e.vertices, e.bulges, e.closed, e.layer_name)

    for _ in range(passes // reps):
        one_pass()

    doc.saveas(path)
    log.info("emit_dxf: %s  (%d arcs + %d polylines) x %d passes = %d features",
             path.name, n_arcs, len(paths_active), passes, predicted)
    return path


def dxf_entity_counts(path: Union[Path, str]) -> dict:
    """Counts for tests / summaries: entity types, closed polylines, polylines
    that carry a non-zero bulge, per-layer entity counts, and geometry
    features (= ARC + LWPOLYLINE on non-furniture layers)."""
    doc = ezdxf.readfile(str(path))
    msp = doc.modelspace()
    types: Counter = Counter()
    layers: Counter = Counter()
    closed = bulged = geometry = 0
    for e in msp:
        t = e.dxftype()
        types[t] += 1
        layers[e.dxf.layer] += 1
        if t == "LWPOLYLINE":
            if e.closed:
                closed += 1
            if any(abs(b) > 1e-12 for _, _, b in e.get_points(format="xyb")):
                bulged += 1
        if t in ("ARC", "LWPOLYLINE") and e.dxf.layer not in ("CALIB_BOX", "LABEL"):
            geometry += 1
    return {"ARC": types.get("ARC", 0), "LWPOLYLINE": types.get("LWPOLYLINE", 0),
            "TEXT": types.get("TEXT", 0), "closed_polylines": closed,
            "polylines_with_bulge": bulged, "geometry_features": geometry,
            "layers": dict(layers), "types": dict(types)}


def dxf_entities(path: Union[Path, str]) -> list[dict]:
    """Ordered light-weight dump of ARC / LWPOLYLINE entities (for order checks)."""
    doc = ezdxf.readfile(str(path))
    out: list[dict] = []
    for e in doc.modelspace():
        t = e.dxftype()
        if t == "ARC":
            out.append({"type": t, "layer": e.dxf.layer, "center": tuple(e.dxf.center)[:2],
                        "radius": e.dxf.radius, "start": e.dxf.start_angle, "end": e.dxf.end_angle})
        elif t == "LWPOLYLINE":
            pts = [(float(x), float(y), float(b)) for x, y, b in e.get_points(format="xyb")]
            out.append({"type": t, "layer": e.dxf.layer, "closed": bool(e.closed), "points": pts})
    return out
