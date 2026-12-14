"""
ajslice.explain — per-layer printability explanations (v0.4 interface freeze, 2026-10-24, parent session).

Why: user/process tests on simple models (a cable holder, a vase) showed early layers failing SUPPORT with messages that did
not make sense — the cross-section was identical layer to layer; the wall centreline was routed differently. v0.4 makes
the support verdict depend on the GEOMETRY (cross-sections), not on how paths happen to be routed, and explains every
flagged layer in plain words with the shapes needed to draw an overlay.

Implemented by the pipeline (`SliceResult.explain_layer(k)`, `SliceResult.section(k)`); consumed by the app (the
"why does this layer fail?" panel and the 3D build-up view), the CLI (`explain`) and the Blender scene export.
Do not rename fields; adding optional fields with defaults is fine.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class OverhangSpot:
    """One contiguous region of layer k that sticks out beyond what layer k-1 can support."""
    xy_mm: tuple[float, float]       # centroid of the region (absolute XY, mm)
    protrusion_um: float             # largest distance the region reaches beyond layer k-1's cross-section
    beyond_allowed_um: float         # protrusion minus the allowed step (layer_height / tan(critical)); > 0 = too far
    slope_deg: float                 # implied wall slope from the substrate = atan(layer_height / protrusion), ours
    edge_len_um: float               # length of layer k's outline that overhangs here
    area_um2: float
    polygon: Any = None              # shapely geometry of the region (for overlays)


@dataclass
class LayerExplain:
    k: int
    z_mm: float
    severity: str                    # "ok" | "info" | "warn" | "fail" — same as layer_status()[k]
    codes: tuple[str, ...] = ()      # flag codes on this layer
    text: str = ""                   # 1–3 plain sentences for the user, e.g. "Layer 34's outline sticks out up to 3.4 µm
                                     # beyond layer 33 along 120 µm of its edge (a 30° slope; the limit is 40° = 2.38 µm per
                                     # 2 µm layer [ASSUMED layer height]). Nothing below supports it."
    section: Any = None              # shapely geometry: this layer's cross-section (design)
    below: Any = None                # shapely geometry: layer k-1's cross-section (None for k = 0)
    spots: list[OverhangSpot] = field(default_factory=list)
    allowed_step_um: float = 0.0     # layer_height / tan(critical)
    layer_height_um: float = 0.0
    overhang_edge_fraction: float = 0.0   # share of this layer's outline length that overhangs (0..1)
    other: list[str] = field(default_factory=list)   # one plain line per non-overhang flag (ANGLE, CLEARANCE, …)
