"""
ajslice.optimize.contracts — FROZEN CONTRACT for the v1.0 shape optimizer (parent, 2026-10-31). Change only through the
parent. Plan: design specification (process rule / 01:59).

user/process rules the optimizer must keep (verbatim where quoted):
* "removing details should NOT be done, it should instead be redesigned to maintain the general appearance" — no
  operator may delete a design element (a body, a hole / opening of the pattern, a leg, a scallop family): it thickens,
  coarsens (fewer, larger repeats), re-angles or merges it into a solid that keeps its outline;
* "more material and thicker walls is fine";
* "the overall volume is key" — volume IoU is the first score; silhouette IoU (top / front / side) second; mean
  surface distance third;
* two intents chosen by the user: "maximizing infill and solid geometry (3D battery style)" = INTENT "solid", or
  "preserving design elements (boat shape, Eiffel shape, articulated bodies, etc.)" = INTENT "preserve";
* target envelope (a rule of thumb, the user decides): ~500 µm tall, ≤ 8 mm wide; preset 300-LFP (critical 55°
  [ASSUMED]); supports stay part of the print (design rule).

Geometry convention: mm in every object; µm only in text shown to the user. A layer's section is a shapely Polygon /
MultiPolygon in the XY plane; layer k sits at z_mm[k] (the slice plane, k = 0 is the substrate layer).

Owners of the implementations (each module registers its operators in `registry.OPERATORS`):
  stack.py, envelope.py (G1 widen_below, G2 trim_unsupported), metrics.py, candidates.py, pipeline.slice_sections
                                                                                  — module (core-3D)
  contour.py (F1 contour_harmonics), pattern.py (F2 lattice_coarsen, F3 thicken_strokes)   — module (core-2D)
  skeleton.py (G3 abstract_members), lowpoly.py (G4 lowpoly_rigid), joints.py (G5 articulate_chevron;
  G6 ajslice.joint_coupon)                                                          — module (abstraction)
  GUI (optimizer sheet, candidate compare, heatmap)                               — module (GUI)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol, Sequence

INTENTS = ("solid", "preserve")
INTENT_LABELS = {"solid": "Solid / max infill", "preserve": "Preserve design"}
#: process rule: "try to maintain a height of about 500 microns and width of no more than 8mm" (user-editable)
DEFAULT_TARGET_HEIGHT_MM = 0.5
DEFAULT_MAX_WIDTH_MM = 8.0
DEFAULT_PRESET = "300-LFP"

#: operator names (the registry keys) and the workstream letter of design specification
OPERATOR_NAMES = {
    "contour_harmonics": "F1",     # fewer, larger scallops / lobes on a contour so they stay visible (trashbin)
    "lattice_coarsen": "F2",       # opts variant="utilization" (fewer, larger cells, thick struts) | "fine" (more,
                                   # smaller cells at 1 trace) — maintainer: offer both (coasters)
    "thicken_strokes": "F3",       # too-thin strokes drawn at the full printed width on their skeleton; never deleted
    "widen_below": "G1",           # top-down S'(k-1) = S(k-1) ∪ erode(S'(k), δ), δ = h / tan θc (Benchy hull, legs)
    "trim_unsupported": "G2",      # bottom-up S'(k) = S(k) ∩ dilate(S'(k-1), δ) — only when the user allows removal
    "abstract_members": "G3",      # skeleton → solid legs / re-angled struts / tapered spire pillar (Eiffel)
    "lowpoly_rigid": "G4",         # angle-constrained decimation, links fused into one body (manta, option a)
    "articulate_chevron": "G5",    # bodies cut at links, chevron joints with an open space below (manta, option b)
    "fill_with_lattice": "A2",     # v1.2: a solid skin + a self-supporting strut lattice inside (user/process item 4)
}


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
@dataclass
class PillarSpec:
    """An explicit droplet column the optimizer wants printed as pillar Arcs (G3 spire, struts): centre per layer
    from k0 (None = no drop on that layer), drop radius. slice_sections turns each into a model.Column."""
    id: str
    k0: int
    centers: list                    # [(x, y) | None, ...] in mm, one per layer from k0
    radius_mm: float


@dataclass
class SectionStack:
    """A design as layer sections — the optimizer's working object (every AJ rule is a layer rule)."""
    sections: list                   # shapely Polygon / MultiPolygon (or empty) per layer, mm
    z_mm: list                       # slice-plane z per layer, mm (z_mm[k] = (k + 0.5) * layer_height_mm by default)
    layer_height_mm: float
    name: str = ""
    pillars: list = field(default_factory=list)      # list[PillarSpec]
    meta: dict = field(default_factory=dict)         # provenance: source file, scale factor, ops applied, intent

    @property
    def n_layers(self) -> int:
        return len(self.sections)


@dataclass
class OpReport:
    """What one operator did — shown in the candidate's "What changed" dropdown (plain words first)."""
    op: str                          # a key of OPERATOR_NAMES
    params: dict = field(default_factory=dict)
    summary: str = ""                # one plain sentence, e.g. "Rim: 48 scallops → 18 larger ones"
    details: list = field(default_factory=list)      # extra plain lines (shown in the dropdown)
    added_mm3: float = 0.0
    removed_mm3: float = 0.0
    elements_before: dict = field(default_factory=dict)   # e.g. {"holes": 120, "bodies": 1, "symmetry": 6}
    elements_after: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


@dataclass
class Metrics:
    """Fidelity + printability of a candidate against the ORIGINAL (scaled to the same envelope)."""
    volume_iou: float                # voxel IoU — the first score ("the overall volume is key")
    silhouette_iou: dict             # {"top": f, "front": f, "side": f}
    mean_dist_um: float              # mean surface distance (symmetric), µm
    max_dist_um: float
    volume_ratio: float              # candidate / original volume
    added_mm3: float
    removed_mm3: float
    elements: dict = field(default_factory=dict)     # {"holes": (orig, new), "bodies": (orig, new), "symmetry": ...}
    fail_layers: int = 0
    warn_layers: int = 0
    features: int = 0
    print_time_s: Optional[float] = None
    coverage: Optional[float] = None                 # mean filled-section coverage (preview.coverage), 0..1


@dataclass
class Candidate:
    name: str                        # e.g. "Widen below (solid)", "Abstract (preserve)"
    intent: str                      # one of INTENTS
    ops: list                        # list[OpReport], in the order applied
    stack: SectionStack
    metrics: Optional[Metrics] = None
    result: Any = None               # pipeline.SliceResult of slice_sections(stack) (plan, statuses, summary)
    mesh: Any = None                 # trimesh.Trimesh of the stack (for the 3D view / STL export / heatmap)
    heat: Any = None                 # per-vertex signed distance (µm) on `mesh`: + added, − removed (heatmap)


@dataclass
class Reason:
    """Why a slice is not printable as is — the input of the "Slice as is / Optimize" prompt."""
    code: str                        # flag code: SUPPORT, ANGLE, OVERHANG, GAP, DROPPED, STEP, CLEARANCE, …
    k0: int
    k1: int
    severity: str                    # "fail" | "warn"
    detail: dict = field(default_factory=dict)       # numbers for the rationale dropdown (µm, °, counts)
    suggested_ops: tuple = ()        # operator names that address it


@dataclass
class Diagnosis:
    reasons: list                    # list[Reason], worst first
    printable: bool                  # no FAIL layer and no "pattern not kept"
    suggested_ops: tuple = ()        # union over reasons, in a sensible order


# --------------------------------------------------------------------------- #
# behaviour
# --------------------------------------------------------------------------- #
class Operator(Protocol):
    """`op(stack, profile, *, intent, **opts) -> (new_stack, OpReport)`. Pure: never mutates `stack`; deterministic;
    honours `cancel` (a callable returning True → raise progress.Cancelled) when given."""
    def __call__(self, stack: SectionStack, profile: Any, *, intent: str = "preserve",
                 **opts: Any) -> tuple[SectionStack, OpReport]: ...


#: the public API (implemented in the modules named above; the GUI and the CLI call only these):
#:   stack.stack_from_mesh(mesh, profile, *, target_height_mm=None, max_width_mm=None, scale=None, name="")
#:         -> SectionStack                     (uses the existing slicer's section_polygons; keeps meta["scale"])
#:   stack.stack_to_mesh(stack) -> trimesh.Trimesh      (layer prisms unioned with manifold3d; pillars as cylinders)
#:   pipeline.slice_sections(stack, profile, *, name=None, **slice_kw) -> pipeline.SliceResult
#:         (classifies the given sections like slice_mesh_obj would, + explicit pillars; plan.design = the sections)
#:   metrics.compare(original: SectionStack, candidate: SectionStack, *, profile=None, result=None) -> Metrics
#:   candidates.diagnose(result) -> Diagnosis           (result = a SliceResult of the ORIGINAL)
#:   candidates.optimize(source, profile, *, intent, target_height_mm=DEFAULT_TARGET_HEIGHT_MM,
#:                       max_width_mm=DEFAULT_MAX_WIDTH_MM, allow_removal=False, progress=None, cancel=None)
#:         -> list[Candidate]                   (2–3, best first; source = mesh | SliceResult | SectionStack)
#:   candidates.save_candidate(candidate, folder) -> dict[str, Path]   ({"stl", "plan_json", "lsp", "summary_json"})
OpFn = Callable[..., "tuple[SectionStack, OpReport]"]


def check_operator(fn: Any) -> list[str]:
    """Problems with an operator object (empty list = usable). Used by the tests."""
    problems = []
    if not callable(fn):
        problems.append("not callable")
    return problems
