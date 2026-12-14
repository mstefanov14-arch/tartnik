"""
ajslice.electrode — electrode metrics for ANY plan or candidate (v1.1 Phase 2; docs/PLAN_v1.1.md §2 B,
docs/LATTICE.md). "This puts the battery numbers next to the geometry."

FROZEN API (builds the electrode-metrics card on parametric shapes and optimizer candidates from it):

    electrode_metrics(plan_or_stack, profile, *, ink=None, cancel=None) -> dict
    metrics_lines(metrics) -> list[str]       # the card / CLI lines, every value labelled (ours) with its basis
    INK_KEYS                                  # the ink fields the areal loading needs (the ink library defines them)

Every number is ajslice's own (ours), computed from the layer sections — `plan.design[k]` (generators, lattices,
optimizer stacks), else the slice polygons, else the deposit footprints (beads of the printed line width — with a width
table the bead width at the stack height under each bead, `preview.coverage.bead_layers` — drops of ArcR) — each
extruded by its layer spacing (the layer-height estimate [ASSUMED] for plans built directly). Nothing
is measured.

Areal loading needs the ink: loading (mg cm⁻²) = solid volume × the dried-solids density × the solids fraction of the
printed deposit, per footprint area. Both come from ``ink`` (a dict); without them the loading is "[MISSING]" and
omitted — never a "typical" value.
"""
from __future__ import annotations

from typing import Any, Optional

from .model import ProcessProfile

#: the ink fields the areal loading needs, with their meaning (the ink library defines the values)
INK_KEYS = {
    "dried_density_g_cm3": "density of the dried solids (g/cm³) — e.g. from the solids' composition [VERIFY per ink]",
    "solids_fraction": "share of the printed, dried volume that is solid material (0–1; 1 − the deposit's own "
                       "porosity) [VERIFY per ink]",
}
#: optional ink fields: the active-material share of the solids (mass fraction) → the active loading as well
INK_OPTIONAL_KEYS = {
    "active_fraction": "mass fraction of active material in the dried solids (0–1)",
    "name": "ink name (shown on the card)",
}


#: the dried density / solids fraction may also arrive under these names (the ink library's own fields)
_DENSITY_KEYS = ("dried_density_g_cm3", "dried_solids_density_g_cm3", "density_g_cm3")
_FRACTION_KEYS = ("solids_fraction", "dried_solids_fraction")


def _check(cancel) -> None:
    """1.9: a cancel token (``.check()`` raises when the work was cancelled); None = never cancelled."""
    if cancel is not None:
        cancel.check()


def _sections(obj: Any, profile: ProcessProfile, cancel=None) -> tuple[list, str, Any, int]:
    """[(k, dz mm, geometry)] of what each layer deposits by design, where they came from, an explicit footprint (or
    None) and the copy-pass count. `cancel` (1.9): checked per drop column and per layer."""
    import shapely
    from shapely.geometry import Point
    # a Candidate → its result's plan, else its stack; a SliceResult → its plan
    if hasattr(obj, "stack") and hasattr(obj, "ops"):
        obj = obj.result.plan if getattr(obj, "result", None) is not None else obj.stack
    if hasattr(obj, "plan") and hasattr(obj, "summary") and not hasattr(obj, "sections"):
        obj = obj.plan
    if hasattr(obj, "sections") and hasattr(obj, "z_mm"):          # optimize SectionStack
        from .optimize.stack import layer_geometry
        z = [float(v) for v in obj.z_mm]
        out = []
        for k in range(obj.n_layers):
            _check(cancel)
            g = layer_geometry(obj, k)
            dzk = (z[k] - z[k - 1]) if k > 0 else float(obj.layer_height_mm)
            out.append((k, dzk, g))
        return out, "the stack's sections ∪ its pillar drops", None, 1
    plan = obj
    lw = float(profile.line_width_mm)
    z_of = {L.k: L.z_mm for L in plan.layers} if plan.layers else {}
    poly_of = {L.k: L.polygons for L in plan.layers} if plan.layers else {}
    design = getattr(plan, "design", None) or {}
    deposits: dict = {}
    # v1.3: a drop prints a disc of stroke / 2 + ArcR − droplet / 2 (`slicer.widen`'s footprint, the 2D view's
    # printed width), not the ArcR disc of the design — a strut lattice's solid was a quarter of what prints
    from .model import printed_arc_radius_mm              # v1.5 E2: the one printed size of an Arc
    printed_drops: dict = {}
    for col in getattr(plan, "columns", None) or []:
        _check(cancel)
        for (k, x, y) in col.centers:
            printed_drops.setdefault(k, []).append(
                Point(x, y).buffer(printed_arc_radius_mm(col.radius_at(k), profile.droplet_mm,   # v1.6
                                                         profile.arc_stroke_mm),
                                   quad_segs=8))
    if not design and not any(poly_of.values()):
        from .slicer.support import path_coords
        from shapely.geometry import LineString
        from .model import bead_width_at_mm
        from .preview.coverage import bead_layers
        memo: dict = {}
        for pf in plan.paths:
            _check(cancel)
            # the bead at the stack height under it (`preview.coverage.bead_layers`); one value without a width table
            w = bead_width_at_mm(profile, bead_layers(plan, pf, memo=memo)) if profile.width_table() else lw
            c = path_coords(pf)
            g = LineString(c).buffer(w / 2.0, quad_segs=8) if len(c) > 1 else Point(c[0]).buffer(w / 2.0)
            deposits.setdefault(pf.k, []).append(g)
        for k, discs in printed_drops.items():
            deposits.setdefault(k, []).extend(discs)
    n = plan.n_layers
    dz0 = float(profile.layer_height_mm)
    out = []
    src = set()
    for k in range(n):
        _check(cancel)
        if k in design and design[k] is not None:
            g = design[k] if k not in printed_drops else shapely.union_all([design[k], *printed_drops[k]])
            src.add("plan.design" + (" + printed drops (radius stroke / 2 + ArcR − droplet / 2)" if printed_drops else ""))
        elif poly_of.get(k):
            g = shapely.union_all(list(poly_of[k]))
            src.add("slice sections")
        elif k in deposits:
            g = shapely.union_all(deposits[k])
            src.add("deposit footprints (beads of the line width" + (" at the stack height under each bead"
                    if profile.width_table() else "") + ", drops of radius stroke / 2 + ArcR − droplet / 2)")
        else:
            g = None
        if k in z_of and (k - 1) in z_of:
            dzk = float(z_of[k] - z_of[k - 1])
        else:
            dzk = dz0
        out.append((k, dzk, g))
    fp = (getattr(plan, "lattice_info", None) or {}).get("footprint")
    return out, " + ".join(sorted(src)) or "none", fp, max(1, int(plan.passes or 1))


def _overlap_area(a, b) -> float:
    """Area of a ∩ b, part by part (the parts of one layer's section do not overlap each other): fast on the many small
    drops of a lattice layer."""
    import numpy as np
    import shapely
    pa = np.array(shapely.get_parts(a), dtype=object)
    pb = np.array(shapely.get_parts(b), dtype=object)
    if not len(pa) or not len(pb):
        return 0.0
    if len(pa) * len(pb) <= 4:
        return float(shapely.intersection(a, b).area)
    i, j = shapely.STRtree(pb).query(pa, predicate="intersects")
    if not len(i):
        return 0.0
    return float(np.sum(shapely.area(shapely.intersection(pa[i], pb[j]))))


def _ink_value(ink: dict, keys) -> Optional[float]:
    for k in keys:
        if k in ink and ink[k] is not None:
            try:
                return float(ink[k])
            except (TypeError, ValueError):
                raise ValueError(f"ink[{k!r}] must be a number (got {ink[k]!r})") from None
    return None


def electrode_metrics(plan_or_stack: Any, profile: ProcessProfile, *, ink: Optional[dict] = None,
                      cancel: Any = None) -> dict:
    """Electrode metrics of a BuildPlan, a pipeline.SliceResult or an optimize SectionStack / Candidate.

    Returns a dict (mm, mm², mm³ in the values; µm where named):
        solid_volume_mm3, footprint_area_mm2, footprint_basis, height_um, n_layers, layer_height_um,
        solid_fraction, porosity, surface_area_mm2, surface_breakdown_mm2 {"sides", "top", "bottom", "ledges"},
        surface_area_per_footprint, areal_loading_mg_cm2 (None when the ink is missing), active_loading_mg_cm2,
        loading_status ("ok" or "[MISSING] …"), ink (the values used), basis {metric: one line}, label "(ours)",
        lines (= metrics_lines(result)).

    `cancel` (1.9, optional): a cancel token checked per drop column, per layer and per tread between layers — a
    cancelled call raises (the token's own exception) instead of running on; None (the default) changes nothing.
    """
    import shapely
    secs, src, fp, passes = _sections(plan_or_stack, profile, cancel)
    filled = [(k, dzk, g) for k, dzk, g in secs if g is not None and not g.is_empty and g.area > 0]
    lh_um = float(profile.layer_height_um)
    res: dict = {"label": "(ours)", "layer_height_um": lh_um, "passes": passes, "sections": src}
    if not filled:
        res.update(solid_volume_mm3=0.0, footprint_area_mm2=0.0, footprint_basis="nothing deposited",
                   height_um=0.0, n_layers=0, solid_fraction=None, porosity=None, surface_area_mm2=0.0,
                   surface_breakdown_mm2={"sides": 0.0, "top": 0.0, "bottom": 0.0, "ledges": 0.0},
                   surface_area_per_footprint=None, areal_loading_mg_cm2=None, active_loading_mg_cm2=None,
                   loading_status="[MISSING] nothing deposited", ink={}, basis={})
        res["lines"] = metrics_lines(res)
        return res
    vol = sum(g.area * dzk for _, dzk, g in filled) * passes
    sides = sum(g.length * dzk for _, dzk, g in filled) * passes
    k_first, k_last = filled[0][0], filled[-1][0]
    dz_of = {k: dzk for k, dzk, _ in secs}
    height = sum(dz_of[k] for k in range(0, k_last + 1)) * passes
    # horizontal faces: the bottom of the first layer, the top of the last, and every tread between two layers
    geo = {k: g for k, _, g in filled}
    bottom = float(geo[k_first].area)
    top = float(geo[k_last].area)
    ledges = 0.0
    prev = None
    for k in range(k_first, k_last + 1):
        _check(cancel)
        g = geo.get(k)
        if prev is not None:
            a_, b_ = prev, g
            if a_ is None and b_ is None:
                pass
            elif a_ is None or b_ is None:
                ledges += float((a_ if b_ is None else b_).area)
            elif a_ is not b_:
                ledges += float(a_.area + b_.area - 2.0 * _overlap_area(a_, b_))
        prev = g
    if fp is None or getattr(fp, "is_empty", True):
        pts, seen = [], set()
        for _, _, g in filled:
            if id(g) in seen:
                continue
            seen.add(id(g))
            pts.append(shapely.get_coordinates(g.convex_hull))
        import numpy as np
        fp = shapely.MultiPoint(np.concatenate(pts)).convex_hull
        fp_basis = "convex hull of every layer's section (ours)"
    else:
        fp_basis = "the plan's own footprint (the trim circle, or the lattice outline with its pad)"
    A = float(fp.area)
    sa = sides + bottom + top + ledges
    phi = vol / (A * height) if A > 0 and height > 0 else None
    res.update(solid_volume_mm3=vol, footprint_area_mm2=A, footprint_basis=fp_basis, height_um=height * 1000.0,
               n_layers=k_last + 1, solid_fraction=phi, porosity=(1.0 - phi) if phi is not None else None,
               surface_area_mm2=sa,
               surface_breakdown_mm2={"sides": sides, "top": top, "bottom": bottom, "ledges": ledges},
               surface_area_per_footprint=sa / A if A > 0 else None)
    ink = dict(ink or {})
    rho = _ink_value(ink, _DENSITY_KEYS)
    frac = _ink_value(ink, _FRACTION_KEYS)
    act = _ink_value(ink, ("active_fraction",))
    missing = [k for k, v in (("dried_density_g_cm3", rho), ("solids_fraction", frac)) if v is None]
    if rho is not None and not rho > 0:
        raise ValueError(f"ink dried density must be > 0 g/cm³ (got {rho:g})")
    if frac is not None and not 0.0 < frac <= 1.0:
        raise ValueError(f"ink solids fraction must be in (0, 1] (got {frac:g})")
    if act is not None and not 0.0 < act <= 1.0:
        raise ValueError(f"ink active fraction must be in (0, 1] (got {act:g})")
    used = {"name": ink.get("name"), "dried_density_g_cm3": rho, "solids_fraction": frac, "active_fraction": act}
    if missing:
        res.update(areal_loading_mg_cm2=None, active_loading_mg_cm2=None,
                   loading_status="[MISSING] ink " + ", ".join(missing) + " — areal loading not estimated "
                                  "(no typical value is assumed)")
    else:
        load = vol * rho * frac / (A * 0.01) if A > 0 else None   # mm³ × g/cm³ = mg; mm² / 100 = cm²
        res.update(areal_loading_mg_cm2=load, active_loading_mg_cm2=(load * act) if (load is not None and act)
                   else None, loading_status="ok")
    res["ink"] = used
    dz_txt = f"{lh_um:g} µm layer-height estimate [ASSUMED]"
    res["basis"] = {
        "solid_volume_mm3": f"Σ layer section area × its layer spacing ({dz_txt})" + (f" × {passes} copy passes"
                                                                                       if passes > 1 else ""),
        "footprint_area_mm2": fp_basis,
        "height_um": f"layers 0–{k_last} × their spacing ({dz_txt})",
        "solid_fraction": "solid volume / (footprint area × height); porosity = 1 − that",
        "surface_area_mm2": "section perimeters × layer spacing (sides) + the bottom and top faces + the treads "
                            "between layers (|Sₖ △ Sₖ₋₁|; the staircase of the layer model)",
        "areal_loading_mg_cm2": "solid volume × ink dried-solids density × solids fraction / footprint area "
                                "[VERIFY per ink]" if not missing else "[MISSING] needs the ink's dried density "
                                                                       "and solids fraction",
        "sections": src,
    }
    res["lines"] = metrics_lines(res)
    return res


def metrics_lines(metrics: dict) -> list[str]:
    """Human lines for the card / the CLI (µm, mm², mm³, mg cm⁻²), each value with (ours) and its basis."""
    m = metrics
    b = m.get("basis") or {}
    out = []
    if not m.get("n_layers"):
        return ["electrode metrics (ours): nothing deposited"]
    out.append(f"solid volume {m['solid_volume_mm3']:.4g} mm³ (ours) — {b.get('solid_volume_mm3', '')}")
    out.append(f"footprint {m['footprint_area_mm2']:.4g} mm² (ours) — {b.get('footprint_area_mm2', '')}")
    out.append(f"height {m['height_um']:.1f} µm (ours) — {b.get('height_um', '')}")
    if m.get("solid_fraction") is not None:
        out.append(f"solid fraction {m['solid_fraction']:.3f}, porosity {m['porosity']:.3f} (ours) — "
                   f"{b.get('solid_fraction', '')}")
    sb = m.get("surface_breakdown_mm2") or {}
    if m.get("surface_area_per_footprint") is not None:
        out.append(f"surface area {m['surface_area_mm2']:.4g} mm² = {m['surface_area_per_footprint']:.2f} × the "
                   f"footprint (ours) (sides {sb.get('sides', 0):.3g}, top {sb.get('top', 0):.3g}, bottom "
                   f"{sb.get('bottom', 0):.3g}, treads {sb.get('ledges', 0):.3g} mm²) — {b.get('surface_area_mm2', '')}")
    if m.get("areal_loading_mg_cm2") is not None:
        ink = m.get("ink") or {}
        nm = f" ({ink['name']})" if ink.get("name") else ""
        out.append(f"areal loading {m['areal_loading_mg_cm2']:.3g} mg cm⁻² (ours) with ink{nm} dried density "
                   f"{ink.get('dried_density_g_cm3'):g} g/cm³ × solids fraction {ink.get('solids_fraction'):g} — "
                   f"{b.get('areal_loading_mg_cm2', '')}"
                   + (f"; active {m['active_loading_mg_cm2']:.3g} mg cm⁻² (× active fraction "
                      f"{ink.get('active_fraction'):g})" if m.get("active_loading_mg_cm2") is not None else ""))
    else:
        out.append(f"areal loading: {m.get('loading_status', '[MISSING]')}")
    return out
