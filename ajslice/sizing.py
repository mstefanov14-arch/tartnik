"""
ajslice.sizing — size-to-fit: "no taller than H, no wider than W, no deeper than D" (v0.6).

process rule ("when we scale for height in this factor, why aren't x and y shrinking? It should be a uniform
scale factor (or a toggle-able option for such)") and 15:24 ("if we had it as ideal parameter of constraint (no
taller than x, no wider than y, etc.)"); his answer to the follow-up: uniform by default + a toggle.

`fit_box(extents, box, …)` → the LARGEST scale at which the model fits every limit that is given (a limit left
blank does not constrain).  It shrinks a large model and enlarges a small one.

* Uniform (default): one factor for X, Y and Z = min(W / x, D / y, H / z) over the given limits.
* ``separate_height=True`` (flat parts — the coasters are 729 × 747 × 4 mm, 182 : 1): X and Y keep ONE factor
  (the in-plane pattern is never distorted) = min(W / x, D / y); with no width / depth limit it is the uniform fit.
  v1.3 (process rule, "go ahead"): the height limit is the TARGET — Z is exactly the box's Z (taller or
  shorter than the X / Y factor gives); with no height limit Z keeps the X / Y factor (the model's proportions).
  Was (v0.6–v1.2): Z only shrank to the limit, and grew to a 50-layer floor — so a 4 × 4 mm × 150 µm box gave the
  coasters 100 µm.
  A separate Z factor changes slopes: every angle check runs on the scaled mesh, so the verdict is for the part as
  it will print.
* No 50-layer minimum (process rule: "Theres no such requirement in our printing"; it was ours, 2026-10-24,
  for the size suggestion).  MIN_LAYERS = 1: a part only has to be at least one layer tall.

Pure functions of the extents and the limits (ours); the pipeline applies the result as ``scale`` (+ ``z_scale``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

#: the fewest layers a fit gives: one (process rule — the printer has no layer minimum).  Was 50 (ours, 2026-10-24,
#: the size suggestion's floor; pipeline.MIN_SUGGEST_LAYERS follows the same change).
MIN_LAYERS = 1


def min_layers_words(n: int) -> str:
    """"one layer" / "50 layers" — the minimum as the notes say it."""
    return "one layer" if int(n) == 1 else f"{int(n):,} layers"


@dataclass(frozen=True)
class FitBox:
    """Size limits in µm; None = no limit on that axis.  Width = X, depth = Y, height = Z (as loaded)."""
    max_height_um: Optional[float] = None
    max_width_um: Optional[float] = None
    max_depth_um: Optional[float] = None

    def given(self) -> dict[str, float]:
        return {k: float(v) for k, v in (("height", self.max_height_um), ("width", self.max_width_um),
                                         ("depth", self.max_depth_um)) if v is not None}

    def describe(self) -> str:
        g = self.given()
        names = {"width": "wide", "depth": "deep", "height": "tall"}
        return ", ".join(f"≤ {v:,.6g} µm {names[k]}" for k, v in g.items()) or "no limits"


@dataclass
class FitResult:
    scale: float                       # X / Y factor (and Z when z_scale is None)
    z_scale: Optional[float]           # the Z factor when it differs from `scale` (separate height); else None
    limited_by: str                    # "width" / "depth" / "height" — the limit that set the X / Y factor
    size_um: tuple[float, float, float]  # X, Y, Z after scaling
    n_layers: int
    separate_height: bool
    notes: list[str] = field(default_factory=list)

    @property
    def z_factor(self) -> float:
        return self.scale if self.z_scale is None else self.z_scale

    def line(self) -> str:
        x, y, z = self.size_um
        zs = "" if self.z_scale is None else f", Z ×{self.z_scale:.6g} (height scaled separately)"
        return (f"fit: ×{self.scale:.6g}{' in X / Y' if self.z_scale is not None else ''}{zs} → "
                f"{x:,.0f} × {y:,.0f} × {z:,.1f} µm, {self.n_layers:,} layer{'' if self.n_layers == 1 else 's'} (set by the "
                f"{self.limited_by} limit)")


def _layers(height_um: float, layer_um: float) -> int:
    """Layer count of a part `height_um` tall at `layer_um` (the pipeline's planes at the default tolerance)."""
    from .slicer.slice import layer_heights
    if height_um <= 0:
        return 0
    return int(len(layer_heights(0.0, height_um / 1000.0, layer_um / 1000.0)))


def _z_for_layers(source_h_mm: float, layer_um: float, n: int) -> float:
    """The smallest Z factor that gives ≥ n layers (the float nudge suggest_scale uses)."""
    f = n * layer_um / 1000.0 / source_h_mm
    for _ in range(64):
        if _layers(source_h_mm * f * 1000.0, layer_um) >= n:
            break
        f = float(math.nextafter(f, math.inf)) * (1.0 + 1e-12)
    return f


def fit_box(extents_mm: Sequence[float], box: FitBox, layer_height_um: float, *,
            separate_height: bool = False, min_layers: int = MIN_LAYERS) -> FitResult:
    """The largest scale at which a model of `extents_mm` (X, Y, Z as loaded) fits `box` — see the module doc."""
    x, y, z = (float(v) for v in extents_mm)
    lim = box.given()
    if not lim:
        raise ValueError("give at least one limit (max height, width or depth)")
    for k, v in lim.items():
        if not (v > 0 and math.isfinite(v)):
            raise ValueError(f"max {k} must be > 0 µm (got {v:g})")
    src = {"width": x, "depth": y, "height": z}
    ratios = {k: lim[k] / 1000.0 / src[k] for k in lim if src[k] > 0}
    if not ratios:
        raise ValueError("the model has no extent along the limited axes")
    notes: list[str] = []
    least = min_layers_words(min_layers)
    if separate_height and any(k in ratios for k in ("width", "depth")):
        xy = {k: r for k, r in ratios.items() if k in ("width", "depth")}
        limited_by = min(xy, key=lambda k: (xy[k], k))
        s = xy[limited_by]
        fz = s
        if "height" in ratios:
            # v1.3 (process rule): the box's Z is the height, up or down — not only a ceiling
            fz = ratios["height"]
            if not math.isclose(fz, s, rel_tol=1e-12):
                notes.append(f"height set to the box's {lim['height']:,.6g} µm (Z ×{fz:.6g}, X / Y ×{s:.6g})")
        n = _layers(z * fz * 1000.0, layer_height_um)
        if z > 0 and n < min_layers:
            fz_floor = _z_for_layers(z, layer_height_um, min_layers)
            notes.append(f"height raised to {least}: {z * fz * 1000:,.2f} → {z * fz_floor * 1000:,.1f} µm")
            fz = fz_floor
        z_scale = None if math.isclose(fz, s, rel_tol=1e-12) else fz
    else:
        if separate_height:
            notes.append("height scaled separately, but no width / depth limit — the uniform fit is used")
        limited_by = min(ratios, key=lambda k: (ratios[k], k))
        s = ratios[limited_by]
        z_scale = None
        fz = s
        n = _layers(z * s * 1000.0, layer_height_um)
        if z > 0 and n < min_layers:
            notes.append(f"thinner than {least} at this size — tick 'Scale height separately' to keep X / Y in the "
                         "box and set the height")
    size = (x * s * 1000.0, y * s * 1000.0, z * fz * 1000.0)
    n_layers = _layers(size[2], layer_height_um)
    if s > 1.0:
        notes.append(f"the model is enlarged ×{s:.6g} to fill the {box.describe()} box")
    return FitResult(scale=float(s), z_scale=None if z_scale is None else float(z_scale), limited_by=limited_by,
                     size_um=size, n_layers=n_layers, separate_height=bool(separate_height), notes=notes)
