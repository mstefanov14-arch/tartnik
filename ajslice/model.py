"""
ajslice.model — shared data model for the AJ slicer.

UNITS: all geometry is stored in **millimetres** (the AutoCAD / VMTools unit).
Process parameters that users think of in micrometres are stored in µm and
converted with the helpers below.  Never mix the two inside a function.

Build axis is +Z. Layer index k is GLOBAL (0 = first layer on the substrate)
and stays global across band files — see ajslice.lisp.bands.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Optional

UM_PER_MM = 1000.0


def um(mm: float) -> float:
    return mm * UM_PER_MM


def mm(um_: float) -> float:
    return um_ / UM_PER_MM


def printed_arc_radius_mm(arc_r_mm: float, droplet_mm: float, stroke_mm: Optional[float] = None) -> float:
    """THE printed radius of an Arc (a pillar / strut drop) of radius `arc_r_mm` — the one source for the as-printed
    preview (`preview.coverage`) and the checks (`slicer.widen`'s footprint, `slicer.support`'s drop discs, the
    STRUT_DROP cover, `electrode`, the pins).

    v1.6 (work-package, process rule): an Arc's stroke is one line width — "use the line thickness for now as best estimate
    … this arc can change ink to ink, and is why we have a calibration file to sync inks to builds"; asked how wide an
    R15 pillar prints, "55" (one line at preset 300). So the printed width of a column = stroke + 2 · (ArcR −
    droplet / 2): the parametric files' column (ArcR = droplet / 2) prints one line wide, and the radius here is
    stroke / 2 + ArcR − droplet / 2.  `stroke_mm` = the profile's `arc_stroke_mm` (its `arc_stroke_um`, else its line
    width); None = the default line width for this droplet (55 µm at 30 µm).  [ASSUMED] until the coupon's arc row
    is measured (ours).  (v1.5 E2 modelled ArcR + droplet / 2, i.e. a stroke of two droplets.)"""
    d = float(droplet_mm)
    stroke = float(stroke_mm) if stroke_mm else d * 55.0 / 30.0
    return stroke / 2.0 + float(arc_r_mm) - d / 2.0


def printed_arc_radius_for(profile: "ProcessProfile", arc_r_mm: float) -> float:
    """`printed_arc_radius_mm` with the profile's droplet and Arc stroke."""
    return printed_arc_radius_mm(arc_r_mm, profile.droplet_mm, profile.arc_stroke_mm)


def arc_radius_for_printed(profile: "ProcessProfile", r_print_mm: float) -> float:
    """The inverse: the Arc radius whose drop prints a disc of radius `r_print_mm` (v1.6 drop model)."""
    return float(r_print_mm) - profile.arc_stroke_mm / 2.0 + profile.droplet_mm / 2.0


# --------------------------------------------------------------------------- #
# Process profile — everything the user supplies about the printer + ink
# --------------------------------------------------------------------------- #
import json as _json
import os as _os
from pathlib import Path as _Path

_DEFAULT_PRESET_FILE = _Path(__file__).with_name("config") / "nozzles.json"
_PRESET_FIELDS = ("droplet_um", "min_trace_um", "layer_height_um", "clearance_um",
                  "leaning_clearance_um", "scan_speed_mm_s", "focus_ratio", "line_width_um",
                  # v0.7 (measured presets, user/process NMC coupon 2026-10-28): optional — absent = the v0.6 behaviour
                  "critical_angle_deg", "pillar_drop_um", "path_layer_um", "fill_layer_um", "line_width_by_layers",
                  "clearance_layers", "max_lean_step_um", "rapid_speed_mm_s", "shutter_cycle_s",
                  # v1.0 (frozen, parent 2026-10-31): measured by coupon v1.0 (pad pitch row) / the joint coupon
                  "pad_pitch_um", "joint_min_gap_um", "joint_max_span_um",
                  # v1.0 QA m5 (coordinator 2026-10-31): the dense pad pitch per layer count it was measured at
                  "pad_pitch_by_layers",
                  # v1.3 (H2): the joint coupon's pin-hinge row — the smallest gap that turns freely
                  "joint_fit_um",
                  # v1.6 (work-package, M1): the printed stroke of one Arc; None = the line width (set by the coupon's arc row)
                  "arc_stroke_um",
                  # v1.6 (work-package, M2): the largest one-layer ledge that stood on the coupon's ledge rows; None = the
                  # D5 band (1–3 allowed steps WARN) — read by the support check only when present
                  "flat_ledge_um")
#: v0.7 fields a preset may carry that the v0.6 header PROCESS block does not print (they get their own lines)
GROWTH_FIELDS = ("pillar_drop_um", "path_layer_um", "fill_layer_um")
#: the AJ300 rapid (travel) speed — process rule: "rapid travel speed was 12mm/s" (gDblRapidSpeed)
RAPID_SPEED_MM_S = 12.0


def load_presets(path: Optional[str] = None) -> dict[int, dict]:
    """Nozzle/system preset table (config/nozzles.json, or $AJSLICE_NOZZLES, or `path`).

    Returns {nozzle_id: {field: value, ..., "label": str, "notes": {field: marker}}}.
    Keys that are integers in the JSON ("300") become int; other ids stay str.
    A new system (rebuilt AJ300, NanoJet-class head, …) is a new JSON entry — no code change.
    """
    p = _Path(path or _os.environ.get("AJSLICE_NOZZLES") or _DEFAULT_PRESET_FILE)
    raw = _json.loads(p.read_text(encoding="utf-8"))["presets"]
    out: dict = {}
    for key, entry in raw.items():
        k = int(key) if str(key).isdigit() else key
        out[k] = dict(entry)
    return out


class PresetTableError(ValueError):
    """The preset table (config/nozzles.json or $AJSLICE_NOZZLES) could not be read."""


# Loaded once at import. Starting points only; the user-supplied droplet_um and
# layer_height_um ALWAYS win.  Kept under the v0.1 name for compatibility.
# A broken table never raises at import: NOZZLE_PRESETS is empty, PRESET_ERROR says why, and
# from_nozzle() / the CLI / the app report it as one clean line.
PRESET_ERROR: Optional[str] = None
try:
    NOZZLE_PRESETS: dict = load_presets()
except Exception as _exc:                       # bad path, bad JSON, missing "presets"
    NOZZLE_PRESETS = {}
    PRESET_ERROR = (f"nozzle preset table could not be read "
                    f"({_os.environ.get('AJSLICE_NOZZLES') or _DEFAULT_PRESET_FILE}): "
                    f"{_exc.__class__.__name__}: {_exc}")

# Angles equal to the critical angle (within float noise) PASS. Every angle comparison uses this.
ANGLE_EPS_DEG = 1e-3   # [ASSUMED] (ours): sliced centroids carry ~2e-4 deg float noise at 2 um layers (fix round, refinement pass)


@dataclass
class ProcessProfile:
    """Printer + ink + rule set. Every field is user-editable in the UI."""
    nozzle_um: int = 300
    droplet_um: float = 30.0          # deposited dot/line diameter, supplied by the user (measured if possible)
    layer_height_um: float = 2.0      # build height per layer — a USER ESTIMATE; label [ASSUMED] in outputs
    min_trace_um: float = 30.0        # narrowest continuous line the nozzle makes
    critical_angle_deg: float = 40.0  # from the SUBSTRATE; 90 = vertical
    clearance_um: float = 60.0        # min edge-to-edge gap between separate features (process rule: ~60 µm)
    leaning_clearance_um: float = 300.0   # min centre gap for LEANING columns (angled sweeps 300-500 µm) [ASSUMED]
    line_width_um: Optional[float] = None   # printed width of ONE continuous trace (process rule: 50-60 µm);
                                          # None = 55 µm-equivalent from the preset, or 1.83 x droplet if no preset
    pillar_max_diam_um: Optional[float] = None   # classifier: compact contour ≤ this → pillar Arc; None = 4 × droplet [ASSUMED]
    # v1.6 (work-package, M1 — process rule: "use the line thickness for now as best estimate … this arc can change ink to
    # ink"): the printed stroke of one Arc, µm; None = the line width.  Printed column width = stroke + 2·(ArcR − d/2).
    arc_stroke_um: Optional[float] = None
    # v1.6 (work-package, M2 — process rule: "Go ahead with the ledge coupon"): the largest jut in one layer (µm) that stood
    # on the coupon's ledge rows.  None = not measured: the support check keeps D5's band (past one allowed step a
    # WARN, from FLAT_STEP_ALLOWED steps a FAIL); set: a jut past one step and up to this is a WARN, past it a FAIL.
    flat_ledge_um: Optional[float] = None
    arc_sweep_deg: float = 350.0      # 10° gap = intentional shutter open/close
    arc_rotation_deg: float = 90.0    # arc start rotates this much per layer
    scan_speed_mm_s: float = 0.25
    focus_ratio: float = 2.5          # sheath / (pneumatic - exhaust)
    surface_fail_fraction: float = 0.01  # Rule R-01: ≤1 % of surface below critical angle still "printable"
    # ---- v0.7 (user/process NMC calibration coupon, 2026-10-28): measured growth, width and lean limits ----------------
    # Build height per pass of each feature type.  None = the layer height (one pass per layer, the v0.6 behaviour).
    # NMC at 0.25 mm/s: pillars 3.6 µm per drop, single-trace walls 2.7, spiral fills 1.35 µm per layer (ours).
    pillar_drop_um: Optional[float] = None
    path_layer_um: Optional[float] = None
    fill_layer_um: Optional[float] = None
    # printed (optical) width of a stack of N layers of one trace, {N: µm}; None = line_width_um at every height
    line_width_by_layers: Optional[dict] = None
    # the layer count the clearance was measured at (the gap comb's lines); with the width table the clearance
    # grows with the plan's height by the width growth (clearance_at_um)
    clearance_layers: Optional[int] = None
    # largest lateral step per drop that still stood (the angle sweep: 1.16 stood, 1.68 split); None = angle only
    max_lean_step_um: Optional[float] = None
    rapid_speed_mm_s: float = RAPID_SPEED_MM_S   # travel between features (gDblRapidSpeed, process rule)
    shutter_cycle_s: Optional[float] = None      # time per feature (shutter open + close); None = unknown, not counted
    # v1.0: spiral-pad pitch that prints a DENSE pad (coupon v1.0 pitch row; None = from the bead width, [ASSUMED]);
    # joint coupon: the smallest gap that stays open between two bodies, the longest chevron arch that stands
    pad_pitch_um: Optional[float] = None
    # the pitch row's answer per layer count, {N: µm} (QA m5: a 4-pass pad is not held to the 1-layer pitch); None =
    # pad_pitch_um at every pass count
    pad_pitch_by_layers: Optional[dict] = None
    joint_min_gap_um: Optional[float] = None
    joint_max_span_um: Optional[float] = None
    # v1.3 (H2): the joint coupon's pin-hinge row — the smallest gap at which a printed pin hinge turns freely (µm);
    # None = not measured (the pin hinge then keeps the joint gap; a part printed apart fits with one line width)
    joint_fit_um: Optional[float] = None
    # Provenance for headers / run sheets: which fields the user typed (CLI flag / app widget) and the
    # preset-table marker for every field that came from the table instead.
    user_supplied: tuple[str, ...] = ()
    preset_notes: dict = field(default_factory=dict)
    preset_label: str = ""

    @classmethod
    def from_nozzle(cls, nozzle_um, *, user_supplied: tuple[str, ...] = (), **overrides) -> "ProcessProfile":
        """Preset values from the table, then `overrides` (user values) on top.

        Every key in `overrides` is recorded in `user_supplied` unless the caller passes
        `user_supplied` explicitly.
        """
        if PRESET_ERROR:
            raise PresetTableError(PRESET_ERROR)
        if nozzle_um not in NOZZLE_PRESETS:
            raise KeyError(f"nozzle {nozzle_um!r} not in the preset table "
                           f"({sorted(map(str, NOZZLE_PRESETS))}); add it to config/nozzles.json")
        entry = NOZZLE_PRESETS[nozzle_um]
        base = {k: entry[k] for k in _PRESET_FIELDS if k in entry}
        base.update(overrides)
        supplied = tuple(user_supplied) if user_supplied else tuple(overrides)
        return cls(nozzle_um=nozzle_um, user_supplied=supplied,
                   preset_notes=dict(entry.get("notes", {})),
                   preset_label=entry.get("label", str(nozzle_um)), **base)

    def is_measured(self, f: str) -> bool:
        """v1.6.0 (UI review UI-02): field `f` holds a measured preset value — the preset's note says "measured" and
        the value is the preset's own.  Typed again, or confirmed with *These are my values*, it is still measured (user/process
        intake rule: a measured preset is a fine answer when he says to use it); a different value is the user's."""
        note = str(self.preset_notes.get(f, "") or "")
        if not note.startswith("measured"):
            return False
        entry = NOZZLE_PRESETS.get(self.nozzle_um)
        if not isinstance(entry, dict) or entry.get(f) is None:
            return f not in self.user_supplied
        try:
            v, v0 = float(getattr(self, f)), float(entry[f])
        except (TypeError, ValueError):
            return False
        return abs(v - v0) <= 1e-9 * max(1.0, abs(v0))

    def provenance_lines(self) -> list[str]:
        """One line per preset-derived value that carries a marker — for headers and run sheets.

        The layer height is ALWAYS reported as an estimate, user-typed or not.
        """
        lines = []
        for f in _PRESET_FIELDS:
            if f in self.user_supplied or f == "layer_height_um":   # layer height: always the line below
                continue
            note = self.preset_notes.get(f)
            if note:
                lines.append(f"{f} = {getattr(self, f)} (preset {self.preset_label}): {note}")
        if not self.pillar_max_diam_um:
            lines.append(f"pillar_max_diam_um = {4.0 * self.droplet_um:g} (= 4 x droplet, default) [ASSUMED] — "
                         "checkpoint 1 item 3; compact sections up to this diameter print as pillar Arcs")
        note = self.preset_notes.get("layer_height_um", "")
        if self.is_measured("layer_height_um"):              # v1.6.0: confirmed or typed again, still measured
            # v0.5.2: a preset fitted from the calibration coupon — measured, not assumed (still check real parts)
            lines.append(f"layer_height_um = {self.layer_height_um} (preset {self.preset_label}): {note} "
                         "[VERIFY on your part] — drives lean angles and the band Z-raise schedule")
        else:
            lines.append(f"layer_height_um = {self.layer_height_um} [ASSUMED] user estimate — "
                         "drives lean angles and the band Z-raise schedule")
        return lines

    @property
    def line_width_mm(self) -> float:
        """Printed width of one continuous trace (walls / outlines / fills), mm. Pillar layers are discs of 2·ArcR."""
        return mm(self.line_width_um if self.line_width_um else self.droplet_um * 55.0 / 30.0)

    @property
    def arc_stroke_mm(self) -> float:
        """v1.6 (M1): the printed stroke of one Arc, mm — `arc_stroke_um`, else the line width [ASSUMED]."""
        return mm(self.arc_stroke_um) if self.arc_stroke_um else self.line_width_mm

    @property
    def pillar_max_diam_mm(self) -> float:
        return mm(self.pillar_max_diam_um if self.pillar_max_diam_um else 4.0 * self.droplet_um)

    # Derived, in mm
    @property
    def droplet_mm(self) -> float: return mm(self.droplet_um)
    @property
    def arc_r_mm(self) -> float: return mm(self.droplet_um) / 2.0
    @property
    def layer_height_mm(self) -> float: return mm(self.layer_height_um)
    @property
    def min_trace_mm(self) -> float: return mm(self.min_trace_um)
    @property
    def clearance_mm(self) -> float: return mm(self.clearance_um)

    def max_dx_mm(self, growth: str = "auto") -> float:
        """Largest per-layer XY drift that still meets the critical angle — and, v0.7, the measured lateral-step limit
        per drop (`max_lean_step_um`) when the preset has one, for the drops that get printed: one per layer without
        growth matching; with it, extra drops sit at the same centre (the whole layer step is one drop's step) and a
        left-out drop puts up to ceil(drop / layer) layer steps into one (`growth` = the pipeline's mode)."""
        import math
        lim = self.layer_height_mm / math.tan(math.radians(self.critical_angle_deg))
        if self.max_lean_step_um:
            lim = min(lim, mm(self.max_lean_step_um) / self.layers_per_printed_drop(growth))
        return lim

    def layers_per_printed_drop(self, growth: str = "auto") -> int:
        """The most layer steps between two printed drops of a pillar: 1, or ceil(drop / layer) when growth matching
        leaves drops out (slicer.growth: a drop taller than the layer height)."""
        import math
        from .slicer.growth import growth_active, GROWTH_TOL
        if not growth_active(self, growth) or self.layer_height_um <= 0:
            return 1
        r = self.layer_height_mm / self.pillar_drop_mm
        if r >= 1.0 - GROWTH_TOL:
            return 1
        return int(math.ceil(1.0 / r - 1e-9))

    # ---- v0.7: growth per feature type, width / clearance vs stack height (user/process NMC coupon, 2026-10-28) ----
    @property
    def pillar_drop_mm(self) -> float:
        """Build height of one pillar drop (one Arc), mm; the layer height unless the preset measured it."""
        return mm(self.pillar_drop_um) if self.pillar_drop_um else self.layer_height_mm

    def growth_um(self, kind: str) -> float:
        """Build height per pass, µm, of a feature kind: 'pillar' / 'fill' / any path kind (wall, outline, frame)."""
        if kind == "pillar":
            return float(self.pillar_drop_um or self.layer_height_um)
        if kind == "fill":
            return float(self.fill_layer_um or self.path_layer_um or self.layer_height_um)
        return float(self.path_layer_um or self.layer_height_um)

    def growth_differs(self, tol: float = 0.05) -> bool:
        """True when some feature type builds more than `tol` faster or slower per pass than the layer height."""
        h = float(self.layer_height_um)
        return any(abs(self.growth_um(k) - h) > tol * h for k in ("pillar", "wall", "fill"))

    def width_table(self) -> list[tuple[int, float]]:
        """The width table as sorted (layers, µm) pairs ([] when the preset has none)."""
        t = self.line_width_by_layers or {}
        out = []
        for n, w in t.items():
            try:
                out.append((int(n), float(w)))
            except (TypeError, ValueError):
                continue
        return sorted(p for p in out if p[0] >= 1 and p[1] > 0)

    def pad_pitch_at_um(self, n_layers: int) -> Optional[float]:
        """The dense spiral-pad pitch for a pad `n_layers` deep, µm: from `pad_pitch_by_layers` (linear between the
        measured layer counts, the nearest measured one outside them), else `pad_pitch_um`, else None."""
        pts = []
        for n, v in (self.pad_pitch_by_layers or {}).items():
            try:
                pts.append((int(n), float(v)))
            except (TypeError, ValueError):
                continue
        pts = sorted(p for p in pts if p[0] >= 1 and p[1] > 0)
        if not pts:
            return float(self.pad_pitch_um) if self.pad_pitch_um else None
        n = max(1, int(n_layers))
        if n <= pts[0][0]:
            return pts[0][1]
        if n >= pts[-1][0]:
            return pts[-1][1]
        for (n0, v0), (n1, v1) in zip(pts, pts[1:]):
            if n0 <= n <= n1:
                return v0 + (v1 - v0) * (n - n0) / (n1 - n0)
        return pts[-1][1]

    def line_width_at_um(self, n_layers: int) -> float:
        """Printed (optical) width of a stack of `n_layers` layers of one trace, µm: log-linear between the table's
        points, held at the end values outside them (no data beyond the tallest measured stack [ASSUMED]); without a
        table the line width."""
        tab = self.width_table()
        base = self.line_width_mm * 1000.0
        if not tab:
            return base
        import math
        n = max(1, int(n_layers))
        if n <= tab[0][0]:
            return tab[0][1]
        if n >= tab[-1][0]:
            return tab[-1][1]
        for (n0, w0), (n1, w1) in zip(tab, tab[1:]):
            if n0 <= n <= n1:
                t = (math.log(n) - math.log(n0)) / (math.log(n1) - math.log(n0)) if n1 > n0 else 0.0
                return w0 + t * (w1 - w0)
        return tab[-1][1]

    def clearance_at_um(self, n_layers: int) -> float:
        """Edge-to-edge design gap (at the 1-layer line width) that stays open for features `n_layers` tall: the
        clearance measured at `clearance_layers` plus the width growth from there to `n_layers`, never below the min
        trace [ASSUMED floor]; the plain clearance without a width table."""
        if not self.width_table() or not self.clearance_layers:
            return float(self.clearance_um)
        grow = self.line_width_at_um(n_layers) - self.line_width_at_um(int(self.clearance_layers))
        return max(float(self.min_trace_um), float(self.clearance_um) + grow)

    def clearance_at_mm(self, n_layers: int) -> float:
        return mm(self.clearance_at_um(n_layers))

    def below_critical(self, angle_deg: float) -> bool:
        """True only when the angle is below critical by more than float noise (ANGLE_EPS_DEG)."""
        return angle_deg < self.critical_angle_deg - ANGLE_EPS_DEG

    def angle_from_dx(self, dx_mm: float) -> float:
        import math
        if dx_mm <= 0: return 90.0
        return math.degrees(math.atan(self.layer_height_mm / dx_mm))


# --------------------------------------------------------------------------- #
# Geometry produced by the slicer
# --------------------------------------------------------------------------- #
@dataclass
class SliceLayer:
    """One Z-slice. polygons are shapely Polygons (exterior + holes) in mm."""
    k: int
    z_mm: float
    polygons: list = field(default_factory=list)   # list[shapely.Polygon]
    dropped_subtrace: int = 0                       # contours below min_trace, dropped
    # v0.4.2: what the min-trace filter dropped on this layer (drawn grey in the frame; DROPPED flags)
    dropped_polygons: list = field(default_factory=list)
    dropped_area_mm2: float = 0.0
    # v0.6 (process rule): contours thinner than the min trace kept and printed as ONE trace (slicer.widen); they
    # are also in `polygons`
    widened_polygons: list = field(default_factory=list)
    widened_area_mm2: float = 0.0
    # v0.6: holes narrower than the min trace that the slicer printed over (closed gaps of the design; slicer.widen)
    filled_holes: list = field(default_factory=list)
    # v0.6: widened features whose one-trace beads overlap print as ONE region (slicer.widen): the regions (in
    # `polygons`), how many widened features went into them, and [(factor, area)] = the size keeping them apart (est.)
    merged_polygons: list = field(default_factory=list)
    merged_features: int = 0
    merge_needs: list = field(default_factory=list)


class ColumnKind(str, Enum):
    PILLAR = "pillar"      # compact contour tracked layer-to-layer → Arc entities


@dataclass
class Column:
    """A pillar-like feature tracked across layers. One Arc entity per layer."""
    id: str
    centers: list[tuple[int, float, float]]   # (k, x_mm, y_mm) — GLOBAL k, absolute xy
    radius_mm: float                           # commanded arc radius (droplet/2 unless overridden)
    base_xy: tuple[float, float] = (0.0, 0.0)
    lean_deg: list[float] = field(default_factory=list)   # per-step angle from substrate
    min_lean_deg: float = 90.0
    flags: list[str] = field(default_factory=list)
    layer_name: str = ""
    # v0.7 growth matching (slicer.growth): drops on top of the one per layer, {k: n} — a pillar that builds less per
    # drop than the layer height gets two Arcs on some layers (n = 1: same centre, consecutive in the file); n = -1 =
    # that layer's drop is left out (a pillar that builds MORE per drop than the layer height).  The centre list keeps
    # every layer either way (the rules and reports see the geometry; only the emitted Arcs change).
    extra_drops: dict = field(default_factory=dict)
    # v1.6 (work-package, process rule "fix it now in wave 1"): a drop size per layer — {k: ArcR mm} for ONLY the layers
    # whose Arc differs from `radius_mm` (the classifier sets it where one ArcR would print a layer's edge more than
    # one allowed step off its own section).  Empty = today's column: one ArcR on every layer, every output unchanged.
    radii: dict = field(default_factory=dict)

    def radius_at(self, k: int) -> float:
        """The ArcR this column prints on layer k (mm): its per-layer radius there, else `radius_mm`."""
        r = getattr(self, "radii", None)         # (a column pickled before v1.6 work-package has no `radii`)
        return float(r.get(k, self.radius_mm)) if r else self.radius_mm

    @property
    def max_radius_mm(self) -> float:
        """The widest ArcR the column prints on any layer (= `radius_mm` for a column of one radius)."""
        r = getattr(self, "radii", None)
        return max(self.radius_mm, max(r.values())) if r else self.radius_mm

    def drops_at(self, k: int) -> int:
        """Arcs this column prints on layer k (0 when it has no centre there or its drop is left out)."""
        return max(0, 1 + int(self.extra_drops.get(k, 0))) if self.center_at(k) is not None else 0

    @property
    def n_drops(self) -> int:
        return sum(max(0, 1 + int(self.extra_drops.get(k, 0))) for (k, _, _) in self.centers)

    @property
    def k_start(self) -> int: return self.centers[0][0]
    @property
    def k_end(self) -> int: return self.centers[-1][0] + 1   # exclusive

    def center_at(self, k: int) -> Optional[tuple[float, float]]:
        for kk, x, y in self.centers:
            if kk == k: return (x, y)
        return None


PathKind = Literal["wall", "outline", "fill", "frame"]


@dataclass
class PathFeature:
    """A continuous deposited path on ONE layer → ONE LWPOLYLINE entity.

    bulge[i] is the bulge of the segment from vertex i to i+1 (AutoCAD convention,
    tan(θ/4); ±1 = semicircle). len(bulges) == len(vertices); last is ignored on
    open paths.
    """
    k: int
    kind: PathKind
    vertices: list[tuple[float, float]]
    bulges: list[float]
    closed: bool = False
    layer_name: str = ""
    id: str = ""
    # v0.7 growth matching (slicer.growth): 0 = the layer's own pass; n ≥ 1 = the n-th repeat of the same path on
    # the same layer (a feature type that builds less per pass than the layer height)
    repeat: int = 0


class Severity(str, Enum):
    INFO = "info"
    WARN = "warn"
    FAIL = "fail"


@dataclass
class Flag:
    severity: Severity
    code: str            # e.g. "ANGLE", "SUBTRACE", "CLEARANCE", "DRIFT", "SHUTTER"
    message: str
    k: Optional[int] = None
    xy_mm: Optional[tuple[float, float]] = None
    feature_id: Optional[str] = None
    feature_ids: tuple[str, ...] = ()      # pairwise flags (CLEARANCE) list both ids here


@dataclass
class BandSpec:
    """One print file in a multi-band sequence. k is GLOBAL."""
    index: int                 # 1-based
    k_start: int
    k_end: int                 # exclusive
    droplet_um: float
    scan_speed_mm_s: float
    z_raise_um: float          # nozzle raise before this band (hold standoff)
    note: str = ""

    @property
    def label(self) -> str:
        """File-stem suffix, defined once: 'B1', 'B2', …"""
        return f"B{self.index}"


@dataclass
class BuildPlan:
    """Everything needed to emit AutoLISP / DXF and to preview."""
    name: str                         # command name == file stem (see rules.validate_name)
    profile: ProcessProfile
    layers: list[SliceLayer] = field(default_factory=list)
    columns: list[Column] = field(default_factory=list)
    paths: list[PathFeature] = field(default_factory=list)
    passes: int = 1                   # repeat copies for 2D structures (pads/walls)
    cal_box_mm: Optional[float] = 10.0   # None = no calibration square
    flags: list[Flag] = field(default_factory=list)
    source_stl: Optional[str] = None
    scale_note: str = ""
    extra_header: list[str] = field(default_factory=list)
    # v0.7 (process rule: "builds should be optimized for build speeds"): the order features are printed in within
    # a layer — "rows" (v0.1-v0.6, the generators' known-good files) or "nearest" (lisp.order; sliced parts, coupon)
    order: str = "rows"
    # v0.7: slicer.growth report when growth matching ran on this plan (None = not applied)
    growth: Optional[dict] = None
    # v0.7: the growth mode the pipeline WILL apply after the checks ("off" for plans built directly — generators,
    # coupon); the STEP rule reads it to know which drops get printed
    growth_mode: str = "off"
    # v1.0 (frozen contract, parent 2026-10-31): the area each layer is MEANT to cover, k -> shapely geometry (mm), for
    # plans built directly (generators, coupon, optimizer stacks); sliced plans use their slice sections instead.
    # preview.coverage compares the deposited beads with it (gaps / spill / coverage %).
    design: dict = field(default_factory=dict)

    @property
    def n_layers(self) -> int:
        if self.layers: return len(self.layers)
        ks = [c.k_end for c in self.columns] + [p.k + 1 for p in self.paths]
        return max(ks) if ks else 0

    def predicted_features(self, k_start: int = 0, k_end: Optional[int] = None,
                           include_cal_box: bool = False) -> int:
        """VMTools: one AutoCAD entity == one PRG feature (×passes).

        Geometry only by default. The CALIB_BOX polyline IS a convertible entity
        and it prints (process rule, M7: the box prints, its text does not —
        emit's CAL_BOX_LINE), so a file that draws it expects one feature more:
        pass include_cal_box=True for that file. Only the first file of a print
        draws the square (process rule, A10); later band / segment / run
        files do not, and their predicted count is the whole file.
        """
        k_end = self.n_layers if k_end is None else k_end
        n_arcs = sum(max(0, 1 + int(c.extra_drops.get(k, 0))) for c in self.columns for (k, _, _) in c.centers
                     if k_start <= k < k_end)
        n_paths = sum(1 for p in self.paths if k_start <= p.k < k_end)
        n = (n_arcs + n_paths) * max(1, self.passes)
        if include_cal_box and self.cal_box_mm:
            n += 1
        return n

    def worst_flag(self) -> Severity:
        order = {Severity.INFO: 0, Severity.WARN: 1, Severity.FAIL: 2}
        return max((f.severity for f in self.flags), key=lambda s: order[s], default=Severity.INFO)
