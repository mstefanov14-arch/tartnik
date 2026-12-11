"""Registry of assumed process and threshold constants used across ``ajslice``.

Each entry names a threshold or a process value that decides a verdict or a size, where it comes from, and the print
that would replace it with a measurement. Modules register their own entries next to the constant (`register`); this
module adds the rest from `_CATALOGUE` the first time the registry is read (`all_assumptions`, `find`): it imports
each module and reads the constant itself when asked (``value()``), so the table never holds a copy of a value. An
entry a module registers itself wins.

The assumptions coverage test fails when a module-level constant marked assumed in ``slicer/``, ``rules/`` or
``optimize/`` is missing here, and when one of the core thresholds is missing. The desktop app's *Assumptions* view
lists them.
"""
from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional, Union

Number = Union[int, float]

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Assumption:
    """One assumed value.

    name        the constant's name as it stands in the code (``"FLAT_STEP_ALLOWED"``), or a preset field
                (``"ProcessProfile.layer_height_um"``)
    module      the module that holds it (``"ajslice.slicer.support"``)
    value       a callable returning the current value, so the table never holds a stale copy (a number, or a tuple /
                dict of them for a few settings)
    unit        ``"µm"``, ``"°"``, ``"× step"``, ``""`` …
    decides     what it decides, in plain words ("how far a layer may jut in one step before it FAILs")
    source      where the value came from ("process rule", "ours, set on the Benchy", "[ASSUMED]")
    measured_by the print that would measure it ("ledge coupon, rows L1–L4"), or "" when none exists yet
    group       "decides" (a verdict, a size or a design depends on it) or "inner" (a numerical tolerance, a sampling
                step or a time limit of the program) — v1.6 work-package, for the *Assumptions* tab
    """

    name: str
    module: str
    value: Callable[[], Any]
    unit: str
    decides: str
    source: str
    measured_by: str = ""
    group: str = "decides"


_REGISTRY: dict[tuple[str, str], Assumption] = {}
_LOADED = False
#: modules of `_CATALOGUE` that could not be imported in this build: {module: "ExcType: message"}
LOAD_ERRORS: dict[str, str] = {}


def register(a: Assumption) -> Assumption:
    """Add (or replace) one entry, keyed by (module, name). Returns the entry."""
    _REGISTRY[(a.module, a.name)] = a
    return a


def all_assumptions() -> list[Assumption]:
    """Every registered entry, sorted by module then name (the catalogue loaded first)."""
    _load()
    return [_REGISTRY[k] for k in sorted(_REGISTRY)]


def find(name: str, module: Optional[str] = None) -> Optional[Assumption]:
    """The entry for ``name`` (and ``module`` when given), or None."""
    _load()
    for (mod, nm), a in _REGISTRY.items():
        if nm == name and (module is None or mod == module):
            return a
    return None


def value_text(a: Assumption) -> str:
    """The entry's current value as the table shows it: numbers to 4 significant figures, a tuple or a dict of them
    joined; "per preset" when the value depends on the preset in use (None)."""
    try:
        v = a.value()
    except Exception as exc:                            # a constant renamed: said, never a crash of the table
        return f"(not found: {exc.__class__.__name__})"
    return _fmt(v)


def _fmt(v: Any) -> str:
    if v is None:
        return "per preset"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, float)):
        return f"{v:,.4g}" if abs(float(v)) >= 1e-3 or v == 0 else f"{v:.2g}"
    if isinstance(v, (tuple, list)):
        return ", ".join(_fmt(x) for x in v)
    if isinstance(v, dict):
        return "; ".join(f"{k}: {_fmt(x)}" for k, x in v.items())
    return str(v)


# --------------------------------------------------------------------------------------------------------------------- #
# the catalogue: (name, unit, scale, decides, source, measured_by, group) per module.  `scale` turns the constant into
# the unit shown (1000: mm → µm, 100: a share → %); None for a tuple or a dict, shown as it is.
# --------------------------------------------------------------------------------------------------------------------- #
_D, _I = "decides", "inner"
_OURS = "ours [ASSUMED]"

_CATALOGUE: dict[str, list[tuple]] = {
    "ajslice.workmeter": [
        ("WORK_UNITS_PER_S", "units / s", 1, "under Optimize's work budget (1.8): the work that stands for one second "
         "of CPU on the reference machine — every limit in seconds is this many units per second (a unit is one "
         "microsecond of the reference machine's CPU since 1.8 E3)",
         "ours, 1.8 package E3 (2026-12-02): the weights are fitted microseconds, so 10**6; one work-second was "
         "0.54-1.35 CPU s per calibration run (was 7,920 vertices per second, package D1, 8 synthetic runs) "
         "(docs/v1.8/WORK_BUDGET_CALIBRATION.md) [ASSUMED]", "", _I),
        ("WORK_WEIGHTS", "units per step", None, "under Optimize's work budget (1.8): the work units each counted "
         "step adds (a contour classified, a layer prepared, a vertex handed to a slice, a centreline search point, "
         "a vertex handed to an operator; the other counts are reports)",
         "ours, 1.8 package E3 (2026-12-02): non-negative least squares of relative error on 98 step groups of 45 "
         "calibration runs incl. user/process Benchy and manta (was {section vertices: 1}, package D1) "
         "(docs/v1.8/WORK_BUDGET_CALIBRATION.md) [ASSUMED]", "", _I),
    ],
    "ajslice.lisp.emit": [
        ("MAX_CALLS_PER_FUNCTION", "calls", 1, "the most calls (opening parentheses of code) one function of the .lsp "
         "holds; a larger command is written as parts it calls in order (AutoCAD refuses an oversized function at "
         "load: 'does not fit in word: 65536')", "the size that loaded: 84,468 calls in one function failed, the same "
         "file cut into functions of at most 6,000 loaded (process rule, again 2026-11-20); 28,435 also loaded "
         "[ASSUMED]", "load files cut at larger sizes in AutoCAD", _I),
    ],
    "ajslice.slicer.support": [
        # 2026-11-30 (1.8, D4): registered, value unchanged (PRINTABILITY_CALCULUS §10 item 11)
        ("SAME_DROP_TOL_MM", "µm", 1000, "a column drop whose centre is within this of its column's drop on the layer "
         "below (same Arc radius) repeats it and is left to the column checks (ANGLE / OVERLAP), not SUPPORT", "ours, "
         "v1.6 work-package: float noise of the section centroids [ASSUMED]", "", _I),
        ("AREA_EPS_MM2", "µm²", 1e6, "a part of a layer's overhang smaller than this is numerical, not geometry, and "
         "is not judged", "ours [ASSUMED]", "", _I),
        ("NOISE_EDGE_DROPLETS", "× droplet", 1, "an overhang spot whose edge is shorter than this … (with the area "
         "below) is a facet sliver of the mesh, not a ledge, and is not judged", "ours, v0.4.2 (review §6) [ASSUMED]",
         "", _D),
        ("NOISE_AREA_DROPLETS2", "× droplet²", 1, "… and whose area is under this share of a droplet squared",
         "ours, v0.4.2 (review §6) [ASSUMED]", "", _D),
    ],
    "ajslice.slicer.classify": [
        # 2026-11-30 (1.8, D4): registered, value unchanged (PRINTABILITY_CALCULUS §10 item 11)
        ("WALL_MAX_WIDTH_DROPLETS", "× droplet", 1, "a section narrower than this many droplets prints as a wall (one "
         "trace on its centre line); also the width limit of a tilted ring wall", "v0.1 rule set (docs/classify_rules.md "
         "§4, process rule: a bowl wall is one ring) [ASSUMED]", "", _D),
        ("ARC_R_CAP_DROPLETS", "× droplet", 1, "the largest Arc radius of one drop column (a strut wider than one Arc "
         "prints at this radius: 115 µm at preset 300, ours)", "process rule (checkpoint 1 item 3: ArcR cap = 3 × "
         "droplet / 2)", "the coupon's Arc row", _D),
        ("PILLAR_MAX_ASPECT", "long ÷ short", 1, "a compact section longer than this many times its width is a wall, "
         "not a drop column", "v0.1 value (review §6) [ASSUMED]", "", _D),
        ("STRUT_MIN_LEAN_DEG", "°", 1, "a strut leaning less than this from vertical is not tilt-corrected before it "
         "is sized", _OURS, "", _D),
        ("THICK_WALL_MAX_WIDTH_DROPLETS", "droplets", 1, "the widest a long section may be and still print as a "
         "thick wall (outline traces only)", _OURS, "the wall ladder rows", _D),
        ("THICK_WALL_MIN_ELONGATION", "area ÷ width²", 1, "how long for its width a section must be to count as a "
         "thick wall", _OURS, "", _D),
        ("STRUT_DROP_COVER_MIN", "%", 100, "a strut whose one drop covers less of its section than this gets a "
         "warning (print that layer slower)", "process rule (review §6) [ASSUMED]", "", _D),
        ("RING_MIN_COVER", "%", 100, "a one-hole ring prints as one closed ring when its bead covers at least this "
         "much of the section", "parent 2026-10-24 [ASSUMED]", "", _D),
        ("GUIDED_RING_ITER", "rounds", 1, "how many times a ring's path is re-centred in its wall", _OURS, "", _I),
        ("RING_MIN_MEAN_SPACING_DROPLETS", "droplets", 1, "the closest a simplified ring's points may sit on average",
         _OURS, "", _I),
        ("WIDE_WALL_DROPLETS", "× line", 1, "a wall wider than this many line widths at its widest cannot be covered "
         "by one trace", "process rule (55 µm line) [ASSUMED]", "the wall ladder rows", _D),
        ("SUBDROPLET_MAX_POINTS", "points", 1, "how many edge points are sampled for the centre line of a section "
         "thinner than a droplet", _OURS, "", _I),
        ("TILT_WALL_MIN_LEAN_DEG", "°", 1, "a section leaning less than this is a plate, not a leaning wall", _OURS, "",
         _D),
        ("EDGE_SLIVER_LINES", "× line", 1, "parts and holes of a built outline smaller than (this × the line width)² "
         "are numerical slivers", _OURS, "", _I),
        ("RING_WALL_MAX_LINES", "× line", 1, "a one-hole section at most this many line widths wide prints as one "
         "closed ring (a vase or bowl wall)", "parent 2026-10-25, maintainer to confirm [ASSUMED]", "the wall ladder rows",
         _D),
        ("EDGE_HOLE_MIN_LINES", "× line", 1, "a hole smaller than (this × the line width)² of area is mesh noise, not "
         "a designed hole", "ours, v0.8 (review §6) [ASSUMED]", "", _D),
        ("SAME_SECTION_TOL_MM", "µm", 1000, "two sections closer than this are the same section (its paths are "
         "reused)", _OURS, "", _I),
    ],
    "ajslice.slicer.fill": [
        ("MRR_TIE_REL", "relative", 1, "two sides of a section's bounding rectangle this close are equal (float "
         "noise)", _OURS, "", _I),
    ],
    "ajslice.slicer.fillets": [
        ("FILLET_MAX_DROPLETS", "droplets", 1, "the tallest rounded or chamfered bottom / top edge that is squared off "
         "before slicing", "parent 2026-10-25, maintainer to confirm [ASSUMED]", "", _D),
        ("FILLET_MIN_WIDTH_DROPLETS", "× droplet", 1, "a fillet footprint narrower than this is mesh noise, not an "
         "edge round", "parent 2026-10-26 [ASSUMED]", "", _I),
    ],
    "ajslice.slicer.growth": [
        ("GROWTH_TOL", "%", 100, "a measured growth rate this close to the layer height is treated as equal (no "
         "repeated passes)", _OURS, "", _I),
    ],
    "ajslice.slicer.parallel": [
        ("PROBE_S", "s", 1, "how long a stage runs alone before it may split across processes", _OURS, "", _I),
        ("PARALLEL_MIN_SECONDS", "s", 1, "the least work left (projected) for a stage to split across processes",
         _OURS, "", _I),
    ],
    "ajslice.slicer.scale": [
        ("BODY_MIN_SHARE", "%", 100, "a part smaller than this share of the top view is left out of the as-designed "
         "size search (and named)", _OURS, "", _D),
    ],
    "ajslice.slicer.slice": [
        ("Z_TOL_MIN_LAYERS", "layers", 1, "the smallest tolerance used when matching a mesh height to a layer", _OURS,
         "", _I),
        ("Z_TOL_MAX_LAYERS", "layers", 1, "the largest tolerance used when matching a mesh height to a layer", _OURS,
         "", _I),
        ("Z_TOL_ULPS", "× float32 eps", 1, "the rounding allowed on two stored heights", _OURS, "", _I),
    ],
    "ajslice.slicer.reuse": [
        ("REUSE_STORE_MAX_BYTES", "MiB", 1.0 / (1024 * 1024), "the most memory one optimizer call or repair loop keeps "
         "for reusing the results of layers that did not change; past it the oldest are computed again — it "
         "decides how fast, never a result", "ours: about 20 slices of a 250-layer design on a 7 GB machine "
         "[ASSUMED]", "", _I),
    ],
    "ajslice.slicer.widen": [
        # 2026-11-30 (1.8, D4): registered, value unchanged (PRINTABILITY_CALCULUS §10 item 11)
        ("GRID_MM", "µm", 1000, "only when GEOS refuses a union or a difference are the parts made valid, put on this "
         "grid and the operation repeated (where it works nothing is snapped)", "ours: a numerical step, equal by test "
         "to optimize.pins.SNAP_MM [ASSUMED]", "", _I),
        ("NOISE_SIDE_DROPLETS", "× droplet", 1, "a dropped piece smaller than (this × the droplet)² is slicing noise",
         _OURS, "", _I),
        ("THIN_WALL_MIN_FULLNESS", "%", 100, "a thin wall of a wider section must fill at least this much of its "
         "outline to be traced on its centre line", "ours, v1.1 [ASSUMED]", "", _D),
        ("THIN_WALL_LOST_MIN_LINES", "× line", 1, "a thin wall with no centre line is reported as not printed when it "
         "is at least this many line widths long", _OURS, "", _D),
        ("UNCOVERED_WARN_SHARE", "%", 100, "a layer whose section is left under no bead or drop by at least this "
         "share of its area gets a warning that says where (nothing is dropped silently)", "ours, 1.7a: above the "
         "corner loss of a sharp tip or star, which is not flagged (6.3 %) [ASSUMED]", "", _D),
        ("UNCOVERED_MIN_WIDTH_DROPLETS", "× droplet", 1, "an uncovered piece counts toward that warning only when "
         "its mean width is at least this many droplets (a feature, not the bead's own edge: strips of 3–8 µm are "
         "the bead's edge)", "ours, 1.7a: half the droplet [ASSUMED, to confirm with maintainer]", "", _D),
        ("GAP_LAYER_WARN_SHARE", "%", 100, "a layer whose printed-over gaps reach this share of its area gets a "
         "warning (the pattern is lost)", _OURS, "", _D),
        ("KEEP_GAP_AREA_SHARE", "%", 100, "the size suggestion keeps this much of the warned gaps' area open", _OURS, "",
         _D),
    ],
    "ajslice.rules.constraints": [
        # 2026-11-30 (1.8, D4): registered, value unchanged (PRINTABILITY_CALCULUS §10 item 11)
        ("CLEARANCE_TOL_MM", "µm", 1000, "two pillars' printed edge gap equal to the clearance within this is clear "
         "(float error never says \"60 µm < 60 µm\")", "ours, v1.6.0 (blind QA Q2-06) [ASSUMED]", "", _I),
        ("OVERLAP_MIN", "%", 100, "a drop that overlaps the drop below by less than this gets a warning",
         "v0.1 starter, no lab source [ASSUMED]", "", _D),
        ("LEAN_TOL_DEG", "°", 1, "a column within this of vertical is not leaning (for the converging-pair note)",
         _OURS, "", _I),
        ("CONVERGE_TOL_MM", "µm", 1000, "how much two columns must close in before they count as converging", _OURS,
         "", _I),
        ("MAX_PAIR_INFO", "notes", 1, "converging-pair notes listed one by one before they are summed up", _OURS, "",
         _I),
        ("OVERLAP_EPS", "", 1, "an overlap equal to the limit within float noise passes", _OURS, "", _I),
        ("MAX_PATH_CLEARANCE_FLAGS", "warnings", 1, "path clearance warnings listed one by one before they are summed "
         "up", _OURS, "", _I),
        ("BULGE_CHORD_DEG", "°", 1, "the arcs of a path are cut into chords of at most this angle to measure clearance",
         _OURS, "", _I),
        ("STEP_EPS_MM", "µm", 1000, "a drop's sideways step must pass the critical-angle limit by more than this to "
         "count", _OURS, "", _I),
        ("BY_DESIGN_LAYERS", "layers", 1, "two features joined by the design within this many layers above or below "
         "are one shape there (\"touching by design\", not a warning)", "ours, v1.5 (review §6) [ASSUMED]", "", _D),
    ],
    "ajslice.optimize.bridge": [
        ("FILLET_MIN_L", "line widths", 1, "the smallest fillet where the Solid body bridges two parts",
         "process rule [ASSUMED]", "", _D),
    ],
    "ajslice.optimize.candidates": [
        ("PATTERN_MIN_BODIES", "bodies", 1, "a static pattern of like separate bodies (redesigned in place, not spread "
         "as loose parts) has at least this many", "process rule: \"the pattern seems right, yes\" (11:28: \"a similar "
         "design case as our coasters\"); the redesign of such a pattern is left for 1.8", "", _D),
        ("SEPARATE_CUT_LAST", "on / off", None, "a Separate parts design may still cut a part in place when laying it "
         "apart, whole, gives no design (off: separate bodies are spread, never cut)", "process rule (\"for "
         "loose parts and designs, (such as the manta) yes, you can just split and spread a bit more\") [VERIFY: the "
         "reading]", "", _D),
        ("PRESERVE_OPENINGS_SHARE", "%", 100, "a design keeping fewer of the openings than this is not called "
         "\"Preserve design\"", "ours, v1.5 [ASSUMED]", "", _D),
        ("ARTICULATED_CHAIN_BUDGET_S", "s", 1, "the time limit of each articulated design (Jointed, Solid body)",
         "ours, v1.1 [ASSUMED]", "", _I),
        ("PILLAR_SIZE_MARGIN", "×", 1, "a drop column wider than this × the pillar size prints as a wall", _OURS, "",
         _D),
        ("STL_GATE_REPAIR_ROUNDS", "rounds", 1, "repair rounds of the one quick redesign tried before an STL is "
         "refused", _OURS, "", _I),
        ("PROBE_CHAIN_BUDGET_S", "s", 1, "the time limit of one design in a Find a size try", "ours, v1.3 [ASSUMED]",
         "", _I),
    ],
    "ajslice.optimize.contour": [
        ("PEAK_SNR", "×", 1, "a scallop order stands this far above the median of the others", _OURS, "", _D),
        ("DOMINANCE", "×", 1, "… and this many times every other order at or above half of it", _OURS, "", _D),
        ("DEPTH_FRAC", "%", 100, "a scallop family at least this deep for the outline's size counts as a pattern",
         _OURS, "", _D),
        ("RESLICE_MARGIN", "%", 100, "a suggested height is taken this much above the exact threshold", _OURS, "", _I),
    ],
    "ajslice.optimize.elements": [
        ("KEEP_SHARE", "%", 100, "a hole, window or room counts as kept while at least this much of it is open",
         _OURS, "", _D),
        ("KEEP_PRINT_MIN", "%", 100, "… or this share of what the original's own print keeps open, whichever is "
         "less", _OURS, "", _D),
        ("PRINTABLE_SHARE", "%", 100, "an element of the original prints at this size when this much of it is open "
         "in its own print", _OURS, "", _D),
        ("VIABLE_SHARE", "%", 100, "an element is worth keeping when a print keeps at least this much of it open",
         _OURS, "", _D),
        ("RECESS_DEPTH_FACTOR", "× width", 1, "a hollow no deeper than this × its stroke width is surface lettering "
         "(may be filled)", _OURS, "", _D),
        ("RECESS_MAX_STROKE_L", "line widths", 1, "… and its strokes at most this wide", _OURS, "", _D),
        ("BELOW_OPEN_SHARE", "%", 100, "a hollow is open below when this much of its footprint is empty under it",
         _OURS, "", _D),
        ("WALLED_SHARE", "%", 100, "a hollow is walled (a room) when this much of its rim has material under it",
         _OURS, "", _D),
        ("BORE_MIN_LAYERS", "layers", 1, "a bore runs through at least this many layers", _OURS, "", _D),
        ("BORE_HOST_SHARE", "%", 100, "share of a bore's layers on which its column must be compact", _OURS, "", _D),
        ("BORE_WIDTH_MARGIN", "×", 1, "a redesigned bore is this much wider than the narrowest line", _OURS, "", _D),
        ("OPENING_MIN_W_L", "line widths", 1, "a front or side opening counts when it is at least this wide",
         _OURS, "", _D),
        ("FILLED_LAYER_SHARE", "%", 100, "a layer of a space is filled when at most this much of it stays open",
         _OURS, "", _D),
        ("MOUTH_SHARE", "%", 100, "the mouth of a socket is this share of its depth, from the bottom", _OURS, "", _D),
        ("OPENED_BELOW", "%", 100, "an element the original kept less open than this, and a design opens more, is "
         "\"opened\"", _OURS, "", _D),
    ],
    "ajslice.optimize.envelope": [
        ("SLACK", "%", 100, "added support rises this much steeper than the critical angle allows (a margin)", "ours "
         "(review §6) [ASSUMED]", "", _D),
        ("SHELL_BEADS", "line widths", 1, "the thickness of the shell of a hollow support", "ours (review §6) "
         "[ASSUMED]", "", _D),
        ("OPENING_CORE", "%", 100, "the middle share of every front / side opening support keeps out of", "ours, v1.1 "
         "[ASSUMED]", "", _D),
        ("BODY_MARGIN_L", "line widths", 1, "added support keeps the clearance plus this from every other part",
         _OURS, "", _D),
        ("PAIR_TOL_RUNS", "× 0.1 µm", 1, "two layers of the same shape take their parts as listed in the same order "
         "when each part's bounds agree within this (otherwise the parts are paired by where they overlap)",
         "ours, work-package (v1.7) 2026-11-17 [ASSUMED]", "", _I),
    ],
    "ajslice.optimize.find_size": [
        ("HEIGHT_FACTORS", "× the asked height", None, "the heights Find a size tries", "process rule "
         "(review §6) [ASSUMED]", "", _D),
        ("SHAPE_KEPT_MIN", "%", 100, "Find a size passes a height only when its design keeps at least this much of "
         "the model's outline (est.)", "ours, v1.5 (review §6) [ASSUMED]", "", _D),
        ("TRY_CAP_S", "s", 1, "one Find a size try stops after this long (it is then not settled, never a pass)",
         "ours, v1.5 (review §6) [ASSUMED]", "", _D),
        ("SAME_FEATURE_SHARE", "%", 100, "two failures at different heights are the same feature when their middles "
         "lie this close", _OURS, "", _I),
    ],
    "ajslice.optimize.infill": [
        ("MIN_SOLID_LAYERS", "layers", 1, "the fewest solid bottom / top layers of a lattice fill", _OURS, "", _D),
        ("GAP_SETTLE_SHARE", "%", 100, "a gap under the top this close to the allowed step needs no closing", _OURS,
         "", _I),
        ("GROW_A_GAP_SHARE", "%", 100, "the wall's growth stays this share of the allowed step clear of a strut tip",
         _OURS, "", _I),
        ("LEFT_SPECK_FAIL_SHARE", "%", 100, "a pocket left unfilled stays shallower than this share of a FAIL", _OURS,
         "", _I),
        ("CHAMFER_STEP_FACTOR", "× step", 1, "a chamfer grows by this share of the allowed step a layer", _OURS, "",
         _D),
        ("STRUT_STEP_FACTOR", "× step", 1, "a lattice strut moves this share of its step a layer (a margin on the "
         "angle)", _OURS, "", _D),
    ],
    "ajslice.optimize.hold": [
        # v1.7 work-package: the directions a pair's own parts give (they only propose; a direction is free by the 66's rule)
        ("HOLD_OWN_BAND", "× closest gap", 1, "where two parts face each other across their gap: the voxels within "
         "this × the closest gap (at least two pixels or layers more) give the gap's normals, whose axis of least "
         "spread is a bore's or a slot's axis", "ours, work-package [ASSUMED]", "", _I),
        ("HOLD_OWN_SAMPLES", "voxels", 1, "the gap's normals are taken from at most this many voxels of each part "
         "near the other (evenly)", "ours, work-package [ASSUMED]", "", _I),
        ("HOLD_REFINE_SHARE", "%", 100, "when no candidate direction frees a part, the nearest one is refined only "
         "if it meets the other part on at most this share of the part's lines", "ours, work-package (QA's bore 8° off: "
         "0.3 %; a truly held peg: 7.6 %) [ASSUMED]", "", _I),
        ("HOLD_REFINE_RING", "directions", 1, "how many directions each ring around a near miss holds",
         "ours, work-package [ASSUMED]", "", _I),
        ("HOLD_REFINE_DEG", "°", None, "the rings' angles from a near miss", "ours, work-package [ASSUMED]", "", _I),
        ("HOLD_OWN_SAME_DEG", "°", 1, "a candidate direction this close to one already tried is not tried again",
         "ours, work-package [ASSUMED]", "", _I),
    ],
    "ajslice.optimize.joints": [
        ("MATERIALS", "", None, "per ink kind: the margin added to the clearance, the strut thickness, the label",
         _OURS, "the joint coupon", _D),
        ("MEASURED_EXTRA_L", "line widths", None, "what a ceramic ink still adds with a measured joint gap", _OURS,
         "the joint coupon", _D),
        ("VIEW_TOL_L", "line widths", 1, "an arch's struts stay this close to the design's front / side views",
         _OURS, "", _D),
        ("CAPTURE_SHARE", "%", 100, "an arch captures a tongue when this much of it is roofed", _OURS, "", _D),
        ("PIN_KNOB_MIN_L", "line widths", 1, "the smallest knob of a pin hinge", "ours, v1.3 [ASSUMED]", "", _D),
        ("HOOK_POST_R_L", "line widths", 1, "the post's radius of a hook from below", "ours, v1.1.1 [ASSUMED]", "",
         _D),
        ("ASM_SHAPES", "", None, "the shapes tried for parts printed apart and assembled", "ours, v1.2 [ASSUMED]", "",
         _D),
        ("PLATE_MM", "mm", 1, "the plate parts are laid out on (a glass slide is 25 × 75 mm)", _OURS, "", _D),
        ("REST_CLEARANCE_G", "gaps", 1, "a part over another within this many gaps rests on it", _OURS, "", _D),
        ("CUT_MAX_SHARE", "%", 100, "separating parts in place may cut at most this much of the part that gives way",
         _OURS, "", _D),
        ("POSE_GAIN_MIN", "%", 100, "a part printed apart is turned only when that adds at least this share less "
         "support", "ours, v1.7 work-package; process rule: these assumptions seem fine", "", _D),
        ("POSE_CONFIRM_MAX", "poses", 1, "how many of a part's ways up are supported for real before one is chosen "
         "(a cost cap)", "ours, v1.7 work-package; process rule: these assumptions seem fine", "", _I),
        ("FLAT_TOL_SHARE", "%", 100, "a part lies flat when it is at most its least thickness × (1 + this) + one layer "
         "tall (process rule: a ring that can lie flat prints flat)", "ours, v1.7 work-package; process rule: these "
         "assumptions seem fine", "", _D),
    ],
    "ajslice.optimize.lowpoly": [
        ("T_MIN", "faces", 1, "the coarsest low-poly body", _OURS, "", _I),
        ("DEFAULT_DETAIL", "0–1", 1, "the low-poly body's default detail", _OURS, "", _I),
        ("MAX_ITER", "rounds", 1, "rounds of the angle-constrained low-poly body", _OURS, "", _I),
        ("SETTLED_SHARE", "%", 100, "the low-poly rounds stop when a round adds less than this", _OURS, "", _I),
        ("BOTTOM_LAYERS", "layers", 1, "faces this close to the bottom stand on the substrate", _OURS, "", _D),
        ("SURFACE_PER_L", "voxels per line", 1, "the voxel pitch of the smooth surface the low-poly body starts from",
         _OURS, "", _I),
        ("OPENING_TARGET_L", "line widths", 1, "a kept hole is widened to the clearance plus this", _OURS, "", _D),
        ("HAIRLINE_MM", "µm", 1000, "hairlines a cut leaves narrower than twice this are dropped", _OURS, "", _I),
        ("FLOOD_FACTOR", "× coordinates", 1, "the Solid body's layer-run unions are taken all at once when one taken "
         "layer by layer holds more than this times the coordinates of its sections (a vertex flood)",
         "ours, v1.7 work-package: 1.0 on the link fixtures, 90 / 870 on QA's ring at 300 / 300-LFP", "", _I),
    ],
    "ajslice.optimize.metrics": [
        ("SYM_MAX_ORDER", "", 1, "the highest rotational symmetry tested", _OURS, "", _I),
        ("SIDE_MAX_FRAMES", "grids", 1, "how many voxel grids and top rasters of the original the scoring keeps at "
         "once (a cost cap)", "ours, v1.7; process rule: these assumptions seem fine", "", _I),
    ],
    "ajslice.optimize.openings": [
        ("SLACK", "%", 100, "an opening's supports step this far inside the limit", _OURS, "", _D),
        ("SUPPORT_SLACK", "%", 100, "a space's corbels and capitals step this far inside the limit", _OURS, "", _D),
        ("SEED_HALF_STEPS", "× step", 1, "the seed gap under a ceiling, each side", _OURS, "", _D),
        ("COLUMN_MARGIN_L", "line widths", 1, "a column keeps this far from a room's walls and its openings", _OURS, "",
         _D),
        ("ARCH_STEPS", "× step", 1, "a gap in a room's wall narrows to its pointed arch by this a layer", _OURS, "",
         _D),
        ("HOLE_PATTERN_MIN", "holes", 1, "more holes than this are a pattern (left to the pattern operators)", _OURS,
         "", _D),
        ("WIDEN_SMOOTH_STEPS", "× step", 1, "how smoothly a widened hole grows between layers", _OURS, "", _I),
        ("ISLAND_COLUMNS", "× column radius", 1, "the capital on a column under a ceiling", _OURS, "", _D),
        ("RIDGE_PRUNE", "%", 100, "a room's middle line keeps this far from its walls", _OURS, "", _I),
        ("MAX_ROOM_SPOTS", "spots", 1, "a support leaving at most this many spots over a room is kept", _OURS, "", _D),
        ("REM_LIMIT", "%", 100, "the strut fallback catches only what lies past this share of the limit", _OURS, "",
         _I),
    ],
    "ajslice.optimize.pattern": [
        ("STRUT_BEADS", "line widths", None, "struts of a re-drawn pattern, per variant", _OURS, "", _D),
        ("FINE_MARGIN_L", "line widths", 1, "fine holes of a re-drawn pattern: the clearance plus this", _OURS, "", _D),
    ],
    "ajslice.optimize.pins": [
        ("PIN_FLANGE_L", "line widths", 1, "the flange under a pin, in lines", _OURS, "", _D),
        ("PIN_FLANGE_MAX_SHARE", "%", 100, "… at most this share of the part's height", _OURS, "", _D),
        ("FIT_TOL_UM", "µm", 1, "a pin's clearance as printed may fall this far under the target before it is "
         "narrowed", "ours, v1.5 [ASSUMED]", "the joint coupon", _D),
        ("PIN_CORE_MAX_D", "× droplet", 1, "a pin prints as one drop column while the core its Arc leaves unsprayed "
         "is at most this; wider pins print as a filled circle", "ours, v1.5 (review §6) [ASSUMED]",
         "the coupon's Arc row", _D),
        ("PIN_WALL_L", "line widths", 1, "the wall round a pin's new hole", _OURS, "", _D),
        ("PIN_OVER_L", "line widths", 1, "how far a pin reaches above the part set on it", "process rule "
         "(\"Id say one line width above\")", "", _D),
        ("PIN_MIN_LUG_L", "line widths", 1, "the lug round a new hole is at least this tall", _OURS, "", _D),
        ("SHED_MAX_SHARE", "%", 100, "a part with a pin drops at most this much of itself (its old knob)",
         "ours, v1.4 [ASSUMED]", "", _D),
        ("KNOB_INSIDE_SHARE", "%", 100, "a narrow piece counts as the knob when this much of it lies inside the "
         "other part", _OURS, "", _D),
        ("CUT_MAX_SHARE", "%", 100, "a part with a hole may lose at most this much of itself to the cut", _OURS, "",
         _D),
        ("SLOT_PITCH_DIV", "÷", 1, "a slotted loop's hold is checked on a grid of the joint fit divided by this",
         "the work-package brief (as joints._assemble checks its joints), v1.7", "", _D),
        ("PIN_CLEAR_D", "× droplet", 1, "a pin's clearance in its hole, each side (15 µm at a 30 µm droplet) until "
         "the joint coupon sets it", "process rule [ASSUMED]", "the joint coupon's fit row", _D),
        ("PIN_ONE_DROP_ARC_D", "× droplet", 1, "the smallest pin is one drop column of this Arc radius, as the drop "
         "model prints it: a hole takes a pin from 2 × (one drop's printed radius + fit) — 85.0 µm at preset 300, "
         "86.3 µm at 300-LFP / 300-NMC (ours; was 2 × (droplet + fit) = 90 µm)", "process rule (design rule): "
         "\"sounds fine\", read as yes to lowering [ASSUMED]", "the coupon's Arc row (the stroke) and the joint "
         "coupon's fit row", _D),
        ("PAD_L", "line widths", 1, "the pad under a loop reaches this far round its hole", "process rule "
         "[ASSUMED]", "", _D),
        ("SNAP_MM", "µm", 1000, "the parts of a loose link are put on this grid before the test for cutting them "
         "apart in place, so near-identical sliced outlines do not multiply in the unions", "ours: far under a "
         "droplet; a numerical step, not a print value [ASSUMED]", "", _I),
        ("LOST_OPEN_MM", "µm", 1000, "what a flat slotted ring's cut took is opened by this before it is read (the "
         "slivers the 0.1 µm grid leaves along the part's outline are not cut)", "ours, v1.7 work-package: a numerical "
         "step, not a print value [ASSUMED]", "", _I),
        ("SLIT_CLOSE_L", "line widths", 1, "under a turned loop's even wall, a slit narrower than twice this is "
         "filled by one support column — only where the part still fails a layer there", "ours, v1.7 work-package (QA's "
         "ring_angle at 300 / 354 µm: an 8 µm slit, 3.2 µm past a 2.4 µm step) [ASSUMED]", "", _D),
    ],
    "ajslice.optimize.repair": [
        # 2026-11-30 (1.8, D4): registered, value unchanged (PRINTABILITY_CALCULUS §10 item 11)
        ("ROOF_OPEN_SHARE", "%", 100, "a hole is \"roofed\" when at most this share of it is open in the layer above; "
         "a roofed hole is filled down to its floor by the repair", "ours [ASSUMED]", "", _D),
        ("SLACK", "%", 100, "a repair cone rises this much steeper than the critical angle allows (a margin)",
         "ours (review §6) [ASSUMED]", "", _D),
        ("OPENING_GIVE", "line widths", None, "how far an opening's edge may give way for a drop column (tried in "
         "order)", "ours, v1.1 [ASSUMED]", "", _D),
        ("COLLINEAR_MM", "µm", 1000, "the struts a support carries down drop the points that lie this close to the "
         "straight line through their neighbours, once they flood", "ours, v1.7 work-package: the points a walk adds lie "
         "within 6e-17 mm of their edge; a numerical step, not a print value [ASSUMED]", "", _I),
        ("CURTAIN_FLOOD_FACTOR", "× coordinates", 1, "the struts a support carries down are cleaned of collinear "
         "points only when they hold more than this times the coordinates of their shape (a vertex flood)",
         "ours, v1.7 work-package: the tilted bore's struts at 300 / 439 µm grow ×1.17 a layer; as work-package's FLOOD_FACTOR "
         "[ASSUMED]", "", _I),
    ],
    "ajslice.optimize.skeleton": [
        ("VOXEL_PER_L", "voxels per line", 1, "the voxel pitch of the skeleton", _OURS, "", _I),
        ("SPUR_L", "line widths", 1, "a skeleton branch shorter than this is a spur, not a member", _OURS, "", _I),
        ("SHEET_VOXELS", "voxels", 1, "junctions bigger than this are plates, not joints", _OURS, "", _I),
        ("ANGLE_MARGIN_DEG", "°", 1, "re-angled struts lean this much steeper than the critical angle", _OURS, "", _D),
        ("COLUMN_TOL_DEG", "°", 1, "a leg counts as a column within this of the critical angle", _OURS, "", _D),
        ("TIP_DRIFT_FRACTION", "× step", 1, "a tapered tip drifts at most this share of the step a layer", _OURS, "",
         _D),
        ("TIP_MAX_STEPS", "steps", 1, "a tapered tip narrows in at most this many steps", _OURS, "", _I),
        ("WIDEN_FRACTION", "× step", 1, "support below grows by this share of the step a layer", _OURS, "", _D),
        ("DROP_R_MARGIN", "%", 100, "a drop stays this much wider than the narrowest line", _OURS, "", _I),
        ("CORE_FACTOR", "×", 1, "the narrowest support core, × the larger of the narrowest line and the droplet",
         _OURS, "", _D),
        ("ARCH_REACH_L", "line widths", 1, "an overhang reaching at most this far is held by a slope toward its part; "
         "farther, by a cone straight down", _OURS, "", _D),
        ("SIMPLIFY_FRACTION", "× step", 1, "added material is simplified to this share of the step", _OURS, "", _I),
        ("SANITIZE_GRID_MM", "µm", 1000, "a broken section is snapped to this grid as a last resort", _OURS, "", _I),
        ("SANITIZE_MIN_AREA_MM2", "µm²", 1e6, "pieces smaller than this are numerical dust", _OURS, "", _I),
        ("OPENING_SLOPE_FRACTION", "× step", 1, "a kept arch widens downward by at most this a layer", _OURS, "", _D),
        ("KEEP_OPENING_MIN_W_MT", "× narrowest line", 1, "support and repair keep every opening at least this wide",
         "ours, v1.1 [ASSUMED]", "", _D),
        ("COMPACT_SLACK", "× pillar size", 1, "parts within this may become drop columns", _OURS, "", _D),
        ("CLEAN_EPS_MM", "µm", 1000, "seams narrower than twice this are closed", _OURS, "", _I),
        ("QUAD", "segments", 1, "the points per quarter circle of support outlines", _OURS, "", _I),
    ],
    "ajslice.optimize.stack": [
        ("VOXEL_MIN_ACROSS", "voxels", 1, "the voxel grid of a design is at least this many voxels across", _OURS, "",
         _I),
        ("RUN_TOL_MM", "µm", 1000, "two layers closer than this are one run for the mesh and the scores", _OURS, "",
         _I),
        ("HOLE_FILL_TRACE_SHARE", "× line", 1, "a hole narrower than this share of a line is left out of a design's "
         "STL (the slicer prints over it)", _OURS, "", _I),
        ("DEFAULT_DROPLET_UM", "µm", 1, "the droplet used for those limits when a design names none", "ours, a "
         "fallback for old designs [ASSUMED]", "", _I),
    ],
    "ajslice.joint_coupon": [                          # v1.7 work-package: the slotted-loop row (opt-in)
        ("DEFAULT_SLOT_FITS_UM", "µm", 1, "the fits a side the coupon's slotted-loop row steps through",
         "ours, v1.7 work-package [ASSUMED]", "the coupon itself", _D),
        ("SLOT_BASE_LAYERS", "layers", 1, "the base bar of the coupon's standing U", "ours, v1.7 work-package [ASSUMED]",
         "", _D),
        ("SLOT_LAYERS", "layers", 1, "the coupon's standing U is this tall", "ours, v1.7 work-package [ASSUMED]", "", _D),
        ("SLOT_ARM_Y_L", "line widths", 1, "each arm of the coupon's U is this long", "ours, v1.7 work-package [ASSUMED]",
         "", _D),
        ("SLOT_RING_LAYERS", "layers", 1, "the coupon's ring that slides down the channel is this tall",
         "ours, v1.7 work-package [ASSUMED]", "", _D),
        ("RING_LAYERS", "layers", 1, "the coupon's flat C-ring and the ring that threads its gap are this tall",
         "ours, v1.7 work-package (as the slotted-loop row's ring) [ASSUMED]", "", _D)],
    "ajslice.model": [
        # 2026-11-30 (1.8, D4): registered, value unchanged (PRINTABILITY_CALCULUS §10 item 11)
        ("ANGLE_EPS_DEG", "°", 1, "an angle equal to the critical angle within this passes (every angle comparison "
         "uses it: ProcessProfile.below_critical)", "ours (fix round, Fixer B): sliced centroids carry ~2e-4° of float "
         "noise at 2 µm layers [ASSUMED]", "", _I),
    ],
    "ajslice.rules.morph": [                           # 2026-11-30 (1.8, D4): the calculus's shared module
        ("ROTATION_TOL_UM", "µm", 1, "the most a result of the layer-set operations may move (mean distance) when the "
         "layers are turned about z or moved; the buffer's chords follow each edge's own direction", "ours, measured by "
         "test_v18_morph: 0.0086 µm at most at presets 300 and 300-LFP, set at about twice that [ASSUMED]", "", _I),
        ("IDEMPOTENCE_TOL_SAGITTAS", "chord sagittas", 1, "opening (or closing) a set twice may move it by at most this "
         "many chord sagittas of the buffer (the exact operation does not move it)", "ours, measured by test_v18_morph: "
         "1.88 at most, set at about twice that [ASSUMED]", "", _I),
    ],
    "ajslice.slicer.deposit_support": [                # 2026-11-30 (1.8, D5): the deposit check, off by default
        ("DEPOSIT_MOSTLY_SHARE", "%", 100, "with the deposit check on (--deposit-support), a printed piece that touches "
         "what prints below it is warned as starting mostly over nothing when more than this share of its area lies "
         "past the allowed step from it", "ours, chosen from the shares measured on the synthetic models and the "
         "Benchy (docs/v1.8/DEPOSIT_SUPPORT.md) [ASSUMED]", "", _D),
    ],
    "ajslice.pipeline": [
        # 2026-11-30 (1.8, D4): registered, value unchanged (PRINTABILITY_CALCULUS §10 item 11)
        # 2026-11-30 (1.8, D4): found when the registry test began to scan pipeline.py; registered, values unchanged
        ("OVERHANG_LAYER_SHARE", "%", 100, "on a model that fails the mesh surface check, a layer is marked from that "
         "check only where at least this share of its own slab's surface faces down below the critical angle",
         "ours, v0.4 (S2) — maintainer to confirm [ASSUMED]", "", _D),
        ("OVERHANG_LAYER_MAX_RANK", "rank", 1, "the most the mesh surface check can do to a layer: 2 = amber (WARN); "
         "a layer FAILs only on its cross-section", "ours, v0.4.1 (2026-10-25) — maintainer to confirm [ASSUMED]", "", _D),
        ("EST_BUDGET_S", "s", 1, "seconds the estimate before slicing spends timing sample layers", _OURS, "", _I),
        ("EST_WINDOW_DROPLETS", "droplets", 1, "the estimate times large contours clipped to a window this many "
         "droplets wide", _OURS, "", _I),
        ("REPAIR_S_PER_FACE", "s", 1, "the estimate's cost of the mesh repair per face", "ours, timed on the 162,044-"
         "face test plate on this container [ASSUMED]", "", _I),
        ("POOL_START_S", "s", 1, "the estimate's start-up time of the worker pool", _OURS, "", _I),
        ("MIN_SUGGEST_LAYERS", "layers", 1, "the size suggestion gives at least this many layers", "process rule "
         "10:10 (\"Theres no such requirement in our printing\" → one layer)", "", _D),
        ("DROPPED_LAYER_WARN_SHARE", "%", 100, "a layer is WARN when at least this share of its design area is narrower "
         "than the min trace and dropped (not printed); FAIL when everything on it is dropped", "ours, v0.4.2 — maintainer "
         "to confirm [ASSUMED]", "", _D),
        ("ETA_SAMPLE_SHARE", "", 1, "timing sample layers for the time-left estimate may cost about this share of "
         "the job", "ours: the estimate must not slow the slice it describes [ASSUMED]", "", _I),
        ("ETA_MIN_JOB_S", "s", 1, "a job predicted shorter than this, from one probe pair of layers, times no "
         "samples: its time-left figure comes from the run's own rates", "ours: a time-left figure is of no use on a "
         "job of a few seconds [ASSUMED]", "", _I),
    ],
    "ajslice.baseline": [
        ("RATIO_ABS", "", 1, "two records of a version agree on a ratio (material, volume match, printed outside) "
         "when they differ by no more than this", "ours: the plan's ± 0.5 % for areas, read for a ratio [ASSUMED]", "",
         _I),
        ("TEXT_NUM_ABS", "", 1, "two records agree on a number inside a design's line when it moved by no more than "
         "this", "ours: the plan's ± 1 µm, applied to numbers in sentences [ASSUMED]", "", _I),
    ],
}
#: modules that register their own entries (imported so that the registry is complete when it is read)
_SELF_REGISTERING = ("ajslice.slicer.support", "ajslice.optimize.envelope", "ajslice.optimize.metrics",
                     "ajslice.optimize.find_size", "ajslice.optimize.repair", "ajslice.optimize.stack", "ajslice.orient",
                     # (merge of work-package and work-package, coordinator 2026-11-12: the angled struts register their own)
                     "ajslice.optimize.strut_support", "ajslice.multimat", "ajslice.multimat_bodies",
                     # (the wave 3 gate, coordinator 2026-12-04: E6's pointed tops register their own seed share; the
                     # module was not in this list, so `assumptions coverage check` could not find SEED_TRACE_SHARE)
                     "ajslice.optimize.pointed")


def _getter(mod: Any, name: str, scale: Optional[float]) -> Callable[[], Any]:
    """The constant read from its module when asked (never a copy), in the unit shown."""
    def value() -> Any:
        v = getattr(mod, name)
        if scale in (None, 1) or isinstance(v, bool) or not isinstance(v, (int, float)):
            return v
        return float(v) * float(scale)
    return value


def _load() -> None:
    """Import every module of the catalogue (its own entries register themselves) and add the catalogue's entries a
    module did not register.  Once; a module that cannot be imported is named in `LOAD_ERRORS`."""
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    for modname in sorted(set(_CATALOGUE) | set(_SELF_REGISTERING)):
        try:
            mod = importlib.import_module(modname)
        except Exception as exc:                        # pragma: no cover - a build without that module
            LOAD_ERRORS[modname] = f"{exc.__class__.__name__}: {exc}"
            log.warning("assumptions: %s not loaded (%s)", modname, LOAD_ERRORS[modname])
            continue
        for name, unit, scale, decides, source, measured_by, group in _CATALOGUE.get(modname, ()):
            if (modname, name) in _REGISTRY or not hasattr(mod, name):
                if not hasattr(mod, name):
                    LOAD_ERRORS[f"{modname}.{name}"] = "no such constant"
                continue
            register(Assumption(name, modname, _getter(mod, name, scale), unit, decides, source, measured_by, group))



# --------------------------------------------------------------------------- #
# v1.6 (work-package): the calibration coupon's new rows — the values they are built from (read lazily: no import cycle)
# --------------------------------------------------------------------------- #
def _calibration(name: str):
    def value():
        from . import calibration
        return getattr(calibration, name)
    return value


register(Assumption(
    "LEDGE_JUT_STEPS", "ajslice.calibration", _calibration("LEDGE_JUT_STEPS"), "× allowed step",
    "the juts of the coupon's ledge row (walls and pillars with one ledge at half height): one under the allowed step, "
    "two inside the warning band, three past its FAIL edge — 2 / 4 / 7 / 10 / 15 / 20 µm at preset 300",
    "ours, v1.6 work-package: the plan's 2–20 µm (M2) as multiples of the step, so every ink gets the same straddle "
    "[ASSUMED]", "its own row: the ledges that stood set flat_ledge_um"))
register(Assumption(
    "TALL_GAP_CLEARANCES", "ajslice.calibration", _calibration("TALL_GAP_CLEARANCES"), "× clearance",
    "the edge gaps of the coupon's 50-layer gap comb, as multiples of the preset's clearance (60 / 90 / 120 / 150 µm "
    "at preset 300)",
    "ours, v1.6 work-package: brackets the predicted 50-layer clearance at the three presets in 4 pairs, keeping the coupon "
    "under an hour [ASSUMED]", "a wider list (--tall-gaps) if every gap stays open or none does"))
