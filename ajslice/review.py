"""v1.6 (work-package step 2): ``ajslice review <model>`` — the defect counters of the 1.5.0 outside review as one line per
model, from the same slice the ``slice`` command makes. Nothing is written.

Counters (all ours, from the program's own models):

* **layers F / W / ok** — the slice's per-layer verdict;
* **drops off the material** — drop-column centres (one per column per layer) that do not lie in the model's own
  section of that layer (review F2: a strut drop must land on what it prints);
* **wider column starts** — columns that begin on a column ending the layer below whose Arc radius is larger by
  more than one allowed step (review F1: a pillar that widens too fast), and how many exceed the flat limit;
* **deposit ÷ design area** — what prints (``preview.coverage.deposited_geometry``) over the model's section, on
  every n-th layer (about 12), and the share printed outside the model's outline (review F5 / F16);
* with ``juts=True`` (CLI ``--juts``), the one-layer juts of what prints: layers where the deposit passes the layer
  below by more than one step and at most ``FLAT_STEP_ALLOWED`` steps — the band D5 makes a WARN. work-package counts it on
  user/process models before work-package is built.

"Printed" means the drop model in ``model.printed_arc_radius_mm`` — whichever model it holds at the time.
"""
from __future__ import annotations

import math
from typing import Any, Optional

import shapely
from shapely.geometry import Point

from .model import printed_arc_radius_mm

SAMPLE_LAYERS = 12          # about this many layers sampled for the area ratio (every n-th layer, as the review's t11)


def _union(polys) -> Any:
    polys = [p for p in (polys or []) if p is not None and not p.is_empty]
    if not polys:
        return shapely.Polygon()
    g = shapely.union_all(polys)
    return g if g.is_valid else g.buffer(0)


def _step_mm(profile) -> float:
    return float(profile.layer_height_mm) / math.tan(math.radians(float(profile.critical_angle_deg)))


def deposit(plan, k: int) -> Any:
    """v1.6 (work-package): what layer k of `plan` prints — THE deposit model every "printed" number uses (beads at the printed
    width along the paths, drops at their printed disc: ``preview.coverage.deposited_geometry``, M1). The review's
    counters and ``optimize.metrics.deviation`` both call this; there is no second one."""
    from .preview.coverage import deposited_geometry
    return deposited_geometry(plan, int(k))


def sample_ks(ks, sample_layers: int = SAMPLE_LAYERS) -> list:
    """v1.6 (work-package): the layers sampled for an area number — every n-th of `ks` (sorted), n = len // `sample_layers`
    (so about `sample_layers` of them, as the review's t11)."""
    ks = sorted(ks)
    return ks[:: max(1, len(ks) // max(1, int(sample_layers)))]


def review(res, *, juts: bool = False, sample_layers: int = SAMPLE_LAYERS) -> dict:
    """The counters for one `SliceResult` (see the module docstring). Lengths in µm; ratios as fractions."""
    plan = res.plan
    prof = plan.profile
    d = float(prof.droplet_mm)
    step = _step_mm(prof)
    sec = {L.k: _union(L.polygons) for L in plan.layers}
    counts = res.layer_status_counts()

    # drops off the material (as the review's t11: a layer with no section is not counted)
    n_drops = n_off = 0
    cols_off = set()
    for c in plan.columns:
        for k, x, y in c.centers:
            n_drops += 1
            g = sec.get(k)
            if g is not None and not g.is_empty and not shapely.intersects_xy(g, x, y):
                n_off += 1
                cols_off.add(c.id)

    # columns that start on a column ending the layer below, wider than it by more than one step (as t11: the
    # radii compared, the new centre within the larger of the two radii)
    ends: dict[int, list] = {}
    for c in plan.columns:
        if c.centers:
            k, x, y = c.centers[-1]
            ends.setdefault(k, []).append((x, y, c.radius_at(k)))        # v1.6 (work-package): its last drop's size
    wider = []
    for c in plan.columns:
        if not c.centers:
            continue
        k0, x, y = c.centers[0]
        r1 = c.radius_at(k0)                                              # v1.6 (work-package): its first drop's size
        for x0, y0, r0 in ends.get(k0 - 1, []):
            if (x - x0) ** 2 + (y - y0) ** 2 <= max(r0, r1) ** 2 and r1 - r0 > step + 1e-12:
                wider.append((c.id, k0, r1 - r0))

    # deposit ÷ design area, and the share printed outside the model's outline, on ~12 layers (as t11)
    pick = [k for k in sample_ks(sec, sample_layers) if not sec[k].is_empty]
    dep_a = des_a = out_a = 0.0
    for k in pick:
        dg = deposit(plan, k)
        dep_a += dg.area
        des_a += sec[k].area
        out_a += dg.difference(sec[k]).area

    out = {
        "name": plan.name, "layers": plan.n_layers,
        "fail": counts.get("fail", 0), "warn": counts.get("warn", 0),
        "ok": counts.get("ok", 0) + counts.get("info", 0),
        "drops": n_drops, "drops_off": n_off, "columns": len(plan.columns), "columns_off": len(cols_off),
        "wider_starts": len(wider), "wider_largest_um": round(max((w[2] for w in wider), default=0.0) * 1000, 1),
        "wider_over_flat": sum(1 for w in wider if w[2] > 3 * step + 1e-12),
        "wider": [{"column": w[0], "k": w[1], "wider_um": round(w[2] * 1000, 1)} for w in wider],
        "deposit_over_design": (dep_a / des_a) if des_a > 0 else None,
        "printed_outside": (out_a / des_a) if des_a > 0 else None, "sampled_layers": pick,
        "step_um": round(step * 1000, 2),
    }
    if juts:
        out.update(_juts(plan, step))
    return out


def _juts(plan, step: float) -> dict:
    """One-layer juts of the deposit past one allowed step and up to FLAT_STEP_ALLOWED steps — the band D5 makes a
    WARN (a FAIL today only past FLAT_STEP_ALLOWED steps).  v1.6.0 (blind QA Q2-16): with the coupon's measured ledge
    (`flat_ledge_um`) the band ends at that ledge, as the support check's does (`slicer.support._measured_ledge_mm`)."""
    from .slicer.support import FLAT_STEP_ALLOWED, _measured_ledge_mm
    ledge = _measured_ledge_mm(plan.profile)
    top = (FLAT_STEP_ALLOWED * step) if ledge is None else ledge
    d = float(plan.profile.droplet_mm)
    noise_a = (0.5 * d) ** 2                               # the support check's own noise floor (0.25 droplet²)
    dep = {L.k: deposit(plan, L.k) for L in plan.layers}
    ks = sorted(dep)
    band, worst = [], 0.0
    for i, k in enumerate(ks[1:], start=1):
        A, B = dep[k], dep[ks[i - 1]]
        if A.is_empty or B.is_empty:
            continue
        over = A.difference(B.buffer(step, quad_segs=16))
        parts = [p for p in shapely.get_parts(over) if p.area > noise_a]
        if not parts:
            continue
        reach = max(max(B.distance(Point(xy)) for xy in p.exterior.coords) for p in parts)
        if reach > top + 1e-9:
            continue                                       # past the band: a FAIL already
        band.append(k)
        worst = max(worst, reach)
    return {"jut_band_layers": len(band), "jut_band_largest_um": round(worst * 1000, 1), "jut_band_ks": band[:60]}


def review_line(stl_name: str, r: dict) -> str:
    """One line for the console."""
    ratio = r.get("deposit_over_design")
    s = (f"review: {stl_name} | {r['layers']:,} layers, F / W / ok {r['fail']} / {r['warn']} / {r['ok']} | "
         f"drops off the material {r['drops_off']} of {r['drops']} ({r['columns_off']} of {r['columns']} columns) | "
         f"wider column starts {r['wider_starts']}"
         + (f" (largest {r['wider_largest_um']:g} µm wider; over the flat limit: {r['wider_over_flat']})"
            if r["wider_starts"] else "")
         + f" | deposit ÷ design {('%.0f %%' % (100 * ratio)) if ratio is not None else '—'}"
         + (f", printed outside the model {100 * r['printed_outside']:.0f} %" if r.get("printed_outside") is not None
            else "")
         + f" ({len(r['sampled_layers'])} layers)")
    if "jut_band_layers" in r:
        s += (f" | one-layer juts of 1–3 steps: {r['jut_band_layers']} layers (largest {r['jut_band_largest_um']:g} "
              f"µm)")
    return s
