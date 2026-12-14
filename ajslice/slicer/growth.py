"""
ajslice.slicer.growth — every feature type builds at its own measured rate; match them to the layer height (v0.7).

user/process NMC calibration coupon (2026-10-28, 0.25 mm/s, FR 2.5; measured from his images, ours): pillars build 3.6 µm per
drop, single-trace walls 2.7 µm per layer, spiral fills 1.35 µm per layer — one number ("layer height", 2 µm
[ASSUMED] until then) cannot describe all three.  A part that mixes them grows unevenly: printed one pass per layer,
the pillars outgrow the walls ×1.3 and the walls outgrow the fills ×2.

The slicer still cuts the part at ONE plane spacing, the layer height h (for the measured NMC preset = the pillar rate,
so a pillar gets one drop per layer as before).  `apply_growth` then gives each feature type the passes it needs to keep
up with the planes: a type that builds g µm per pass needs h / g passes per layer on average — scheduled exactly, from
layer 0:

    passes(k) = round((k + 1) · h / g) − round(k · h / g)        (0, 1, 2, … — never drifts more than half a pass)

* paths (walls, outlines, rings: `path_layer_um`; fills: `fill_layer_um`) with h / g > 1 get repeats: the same path
  again on the same layer (`PathFeature.repeat` = 1, 2, …; one more AutoCAD entity = one more PRG feature each); with
  h / g < 1 some layers print that path not at all (skipped);
* pillars (`pillar_drop_um`) with h / g > 1 get extra drops (`Column.extra_drops[k]` = n: n more Arcs at the same
  centre); with h / g < 1 some drops are left out (`extra_drops[k]` = −1; the centre list keeps every layer, so the
  rules and reports still see the geometry).  The STEP rule (rules.constraints) checks the step between the drops that
  ARE printed: an extra drop adds no step, a left-out drop puts two layer steps into one.
* never a whole feature lost: a column keeps at least its first drop; a skipped path that no printed path overlaps
  within the layers a skip can span gets one pass back (`_keep_isolated`; a 1-layer line at < 0.5 passes per layer).

`auto` (the pipeline default) applies it when the profile carries per-type rates that differ from the layer height by
more than 5 % (the measured NMC preset); the v0.6 presets have none, so nothing changes for them.  The rule checks run
on the plan BEFORE growth (every layer once); the repeats and skips are reported (GROWTH INFO, summary["growth"], a
header line).  For a part with no pillars, set the layer height to the wall rate (e.g. 2.7 µm for NMC) — the walls then
need no repeats and the build is faster.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Optional

import numpy as np

from ..model import BuildPlan, Flag, Severity

#: "auto" = when the profile's per-type rates differ from the layer height (> GROWTH_TOL); "match" = always; "off"
GROWTH_MODES = ("auto", "match", "off")
#: a per-type rate within this share of the layer height is treated as equal (no repeats) [ASSUMED] (ours)
GROWTH_TOL = 0.05


def passes_at(k: int, ratio: float) -> int:
    """Passes on layer k for a feature type that needs `ratio` = h / g passes per layer (cumulative rounding)."""
    if ratio <= 0:
        return 0
    return int(math.floor((k + 1) * ratio + 0.5) - math.floor(k * ratio + 0.5))


def _ratio(h: float, g: Optional[float]) -> float:
    if not g or g <= 0:
        return 1.0
    r = h / g
    return 1.0 if abs(r - 1.0) <= GROWTH_TOL else r


def growth_active(profile, mode: str = "auto") -> bool:
    """Whether `apply_growth(plan, mode)` changes anything for this profile."""
    if mode not in GROWTH_MODES:
        raise ValueError(f"growth must be one of {GROWTH_MODES} (got {mode!r})")
    return mode == "match" or (mode == "auto" and bool(profile.growth_differs(GROWTH_TOL)))


def pillar_drop_counts(plan, column) -> list[int]:
    """Arcs printed per centre of `column` (in centre order): the applied schedule when growth has run on the plan,
    otherwise the schedule `plan.growth_mode` will apply (1 per layer when it applies nothing)."""
    if (getattr(plan, "growth", None) or {}).get("applied"):
        return [max(0, 1 + int(column.extra_drops.get(k, 0))) for (k, _, _) in column.centers]
    p = plan.profile
    if not growth_active(p, getattr(plan, "growth_mode", "off") or "off"):
        return [1] * len(column.centers)
    r = growth_ratios(p)["pillar"]
    if r == 1.0:
        return [1] * len(column.centers)
    n = [passes_at(k, r) for (k, _, _) in column.centers]
    if n and not any(n):
        n[0] = 1
    return n


def growth_ratios(profile) -> dict:
    """{'pillar', 'wall', 'fill'} → passes per layer (1.0 = one pass, the v0.6 behaviour)."""
    h = float(profile.layer_height_um)
    return {k: _ratio(h, profile.growth_um(k)) for k in ("pillar", "wall", "fill")}


def apply_growth(plan: BuildPlan, mode: str = "auto") -> dict:
    """Repeat / skip paths and pillar drops so every feature type keeps up with the layer height (in place).  Returns
    the report (``applied`` False when nothing was needed)."""
    if mode not in GROWTH_MODES:
        raise ValueError(f"growth must be one of {GROWTH_MODES} (got {mode!r})")
    if (getattr(plan, "growth", None) or {}).get("applied"):      # already matched: never twice
        return dict(plan.growth)
    p = plan.profile
    rep = {"mode": mode, "applied": False, "layer_um": float(p.layer_height_um),
           "rates_um": {k: round(float(p.growth_um(k)), 4) for k in ("pillar", "wall", "fill")},
           "ratios": {}, "paths_added": 0, "paths_skipped": 0, "drops_added": 0, "drops_skipped": 0,
           "features_before": plan.predicted_features(), "features_after": None}
    if mode == "off" or (mode == "auto" and not p.growth_differs(GROWTH_TOL)):
        rep["features_after"] = rep["features_before"]
        return rep
    ratios = growth_ratios(p)
    rep["ratios"] = {k: round(v, 4) for k, v in ratios.items()}
    # paths: a filled section builds at the fill rate as a whole — its outline and hole rings too (the measured pad
    # rate is outline + spiral printed once per layer); everything else at the path rate
    from ..rules.constraints import path_feature_key
    keys = [path_feature_key(plan, pf) for pf in plan.paths]
    filled = {kk for kk, pf in zip(keys, plan.paths) if pf.kind == "fill"}
    npass = []
    for pf, kk in zip(plan.paths, keys):
        if pf.repeat:                      # already a repeat: keep as is
            npass.append(1)
            continue
        r = ratios["fill" if (pf.kind == "fill" or kk in filled) else "wall"]
        npass.append(1 if r == 1.0 else passes_at(pf.k, r))
    # never a feature lost: a skipped path with no printed path over it within the layers a skip can span keeps one
    # pass (a 1-layer line at < 0.5 passes per layer would otherwise print on no layer at all)
    _keep_isolated(plan.paths, npass, ratios, p)
    out = []
    for pf, n in zip(plan.paths, npass):
        if n <= 0:
            rep["paths_skipped"] += 1
            continue
        out.append(pf)
        for i in range(1, n):
            out.append(replace(pf, repeat=i, id=f"{pf.id}_r{i + 1}" if pf.id else f"r{i + 1}"))
            rep["paths_added"] += 1
    plan.paths = out
    # pillar drops
    r = ratios["pillar"]
    if r != 1.0:
        for c in plan.columns:
            extra = dict(c.extra_drops)
            ns = [passes_at(k, r) for (k, _, _) in c.centers]
            if ns and not any(ns):         # never delete a whole column: keep its first drop
                ns[0] = 1
            for (k, _, _), n in zip(c.centers, ns):
                if n <= 0:
                    extra[k] = -1          # left out (the centre stays: rules / reports keep the geometry)
                    rep["drops_skipped"] += 1
                elif n > 1:
                    extra[k] = extra.get(k, 0) + (n - 1)
                    rep["drops_added"] += n - 1
            c.extra_drops = extra
    rep["applied"] = True
    rep["features_after"] = plan.predicted_features()
    plan.growth = rep
    return rep


def _bbox(pf, pad: float) -> tuple:
    v = np.asarray(pf.vertices, dtype=float).reshape(-1, 2)
    b = np.abs(np.asarray(pf.bulges, dtype=float)) if pf.bulges else np.zeros(1)
    chord = float(np.max(np.hypot(*(v[1:] - v[:-1]).T))) if len(v) > 1 else 0.0
    if pf.closed and len(v) > 1:
        chord = max(chord, float(np.hypot(*(v[0] - v[-1]))))
    pad = pad + (float(b.max()) * chord / 2.0 if b.size else 0.0)       # an arc segment bulges out by |b| × chord / 2
    lo, hi = v.min(axis=0) - pad, v.max(axis=0) + pad
    return (lo[0], lo[1], hi[0], hi[1])


def _keep_isolated(paths: list, npass: list, ratios: dict, profile) -> int:
    """Give one pass back to every skipped path that no printed path overlaps (bounding boxes, ± half a line width)
    within ceil(1 / ratio) layers — the most layers a skip spans.  In layer order, so of a short stack skipped
    entirely only the first comes back.  Returns how many were kept."""
    span = max((math.ceil(1.0 / r - 1e-9) for r in ratios.values() if 0 < r < 1.0), default=0)
    if span <= 0 or not any(n <= 0 for n in npass):
        return 0
    pad = profile.line_width_mm / 2.0
    boxes = [_bbox(pf, pad) for pf in paths]
    printed: dict = {}
    for i, (pf, n) in enumerate(zip(paths, npass)):
        if n > 0:
            printed.setdefault(pf.k, []).append(boxes[i])
    arr = {k: np.asarray(v, dtype=float) for k, v in printed.items()}
    extra: dict = {}
    kept = 0
    for i in sorted((i for i, n in enumerate(npass) if n <= 0), key=lambda i: paths[i].k):
        x0, y0, x1, y1 = boxes[i]
        k = paths[i].k
        hit = False
        for kk in range(k - span, k + span + 1):
            for a in (arr.get(kk), np.asarray(extra[kk], dtype=float) if kk in extra else None):
                if a is not None and len(a) and bool(np.any((a[:, 0] <= x1) & (a[:, 2] >= x0) &
                                                            (a[:, 1] <= y1) & (a[:, 3] >= y0))):
                    hit = True
                    break
            if hit:
                break
        if not hit:
            npass[i] = 1
            extra.setdefault(k, []).append(boxes[i])
            kept += 1
    return kept


def growth_line(rep: dict) -> Optional[str]:
    """One line for the header / notes (None when growth was not applied)."""
    if not rep or not rep.get("applied"):
        return None
    r, g = rep["ratios"], rep["rates_um"]
    bits = []
    for k, what in (("pillar", "pillars"), ("wall", "walls / outlines"), ("fill", "fills")):
        if r.get(k, 1.0) != 1.0:
            bits.append(f"{what} {g[k]:g} um per pass -> x{r[k]:.3g} passes per layer")
    adds = []
    if rep["paths_added"] or rep["paths_skipped"]:
        adds.append(f"{rep['paths_added']:,} path repeat(s), {rep['paths_skipped']:,} path(s) skipped")
    if rep["drops_added"] or rep["drops_skipped"]:
        adds.append(f"{rep['drops_added']:,} extra drop(s), {rep['drops_skipped']:,} drop(s) left out")
    return (f"growth matched to the {rep['layer_um']:g} um layer height ({'; '.join(bits) or 'no change'}): "
            f"{'; '.join(adds) or 'nothing added'} -> {rep['features_before']:,} -> {rep['features_after']:,} "
            "features (measured rates, slicer.growth)")


def growth_flag(rep: dict) -> Optional[Flag]:
    line = growth_line(rep)
    return None if line is None else Flag(Severity.INFO, "GROWTH", line)


def growth_hint(plan: BuildPlan, rep: dict) -> Optional[str]:
    """A faster setting, when there is one: a part with no pillars printed at the pillar rate repeats its walls."""
    if not rep or not rep.get("applied") or plan.columns:
        return None
    p = plan.profile
    g = p.growth_um("wall")
    if rep.get("paths_added", 0) and abs(g - p.layer_height_um) > GROWTH_TOL * p.layer_height_um:
        return (f"this part has no pillars: a {g:g} um layer height (the wall rate) prints it without the "
                f"{rep['paths_added']:,} wall repeats")
    return None
