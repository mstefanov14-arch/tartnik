"""
ajslice.multimat — one solid model printed as segments of different inks by height (multi-material, method 2).

Solid prints split by layer count (layers 1-20 silver, 21-32 LFP, and so on).

A segment list from the plate up: each segment is a profile (a preset of the table, or a preset of a fitted table
file) and either a number of layers, a height in µm, or "to the top".  Everything below is arithmetic on the profiles'
own values — nothing here holds a value for an ink:

    segment i:  n_i layers of its ink's layer height h_i;  start z_i = sum of n_j · h_j below it;  end = z_i + n_i · h_i
    a height in µm is rounded to whole layers of that ink (half up) and the difference is reported, never hidden;
    "top" takes every whole layer of that ink that fits under the model's top (the slicer's own count).

Each segment is sliced by the existing pipeline (`pipeline.slice_mesh_obj`) with its own profile: the model is scaled
and centred once (`io.stl.prepare_mesh`); the WHOLE model, from its ink's layer grid continued down to the plate up to
the top, is sliced and classified on that ink's grid (once per ink and grid, `center_xy=False`, no scale), and the
segment keeps that slice's layers between its start and end (`segment_of`): a column or wall that crosses an interface
is the same column or wall on both sides, as in one plan (Tartnik 1.7a A8).  The checks inside a segment are that
profile's own; the flags kept are those of the segment's layers, its first layer's support is judged by the interface
check, and the mesh overhang check (`_piece_overhang`) runs on the model cut to the segment's Z span (start to end,
capped), while the slice/classify stages run on the whole model on each ink's grid and `segment_of` keeps the
segment's layers.
Inside a segment's plan the layer index k and the heights count from that segment's own start; its
FILE is written with the layer numbers GLOBAL over the stack (`file_plan`: k = the segment's first
global layer at its start, so the arc start angle k · rotation and the "; k=" lines go on from the file below, as one
plan of one ink would draw them — Tartnik 1.7a A8, plan `docs/howto/multi-material.md` R2-c); the run sheet and the
summary give the absolute heights.  The calibration mark (`plan.cal_box_mm`) is drawn by the first file only; a later
file says in its header that XY is found on the mark file 1 printed (printed once, on the first
layer of the print; Tartnik 1.7a A10).  A single segment covering the whole model is sliced by
`pipeline.slice_stl` with exactly the arguments `ajslice slice` uses, so its file is the file `slice` writes.

The interface between two segments is judged with the existing layer-on-layer rule
(`slicer.support._support_layer`): the first layer of the upper segment against the last layer of the segment below,
with the UPPER profile's step limit (its layer height / tan its critical angle; the step across an interface uses the
upper ink's layer height, confirmed by) and each layer's own printed footprint
(the lower layer's drops at the lower profile's printed width).  The result is a list of ``model.Flag`` objects (code
INTERFACE, FAIL / WARN with place and size) plus the area of the upper first layer that has nothing under it.

The uncertainty of an interface height: a preset entry may carry `layer_height_interval_um: [lo, hi]` (no table in
1.0 does, and `calibrate-fit` does not write one yet); the interface height is then [sum n·lo, sum n·hi] over the
segments below.  Without it on every segment below: "no interval".

All numbers this module computes are ours (calculated from the inputs, not measured).
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from .assumptions import Assumption, register
from .model import (NOZZLE_PRESETS, PRESET_ERROR, BuildPlan, Flag, PresetTableError, ProcessProfile, Severity,
                    load_presets, printed_arc_radius_for, read_old_names, record_dict)

# --------------------------------------------------------------------------- #
# thresholds (E-14)
# --------------------------------------------------------------------------- #
#: [ASSUMED] (ours): how far, in layers of that ink, a segment's end may pass the model's top and still count as ending
#: at the top — float rounding of the mesh bounds and of n · h, not a physical tolerance
TOP_TOL_LAYERS = 1e-3

register(Assumption(
    "TOP_TOL_LAYERS", __name__, lambda: TOP_TOL_LAYERS, "layers",
    "how far past the model's top a segment of whole layers may end and still count as ending at the top (float "
    "rounding of the mesh height and of layers × layer height); farther = the segment is refused",
    "ours, AJ-MM1 2026-11-21 [ASSUMED]", "", "inner"))

#: The caution every multi-material output carries between files (the ink is changed as usual): the software does not check registration
INK_CHANGE_NOTE = ("as for any print and find the origin again; the software does not check registration between "
                   "files")
#: The order inside a layer (2026-11-22): every file is ordered from the whole model's corner
ORDER_RULE = ("Order inside a layer: every file orders each layer from the whole model's lower-left corner; a later "
              "file is a new print after the ink change, so its first layer starts from that corner, not from where "
              "the file below ended.")
#: What the software does not decide (plan, "What both methods share")
NOT_DECIDED = ("not decided by this software: whether the upper ink wets and holds on the lower one, whether the "
               "stack survives one sintering schedule, and how the AJ300 is re-registered after the ink change")
#: The Z raise wording (same datum rule as the band files: the Z raise is absolute)
Z_DATUM = "absolute from the plate (the first file's datum)"
#: Tartnik 1.7a A10 (the calibration mark is printed once, on the first layer of the whole print): the run sheet's line when several files share one mark
MARK_ONCE_SHEET = ("Calibration mark: printed once, by file 1 only; every later file has no mark, its "
                   "predicted feature count is the whole .prg, and XY is found on the mark printed by file 1")
CALC_NOTE = ("(ours) = calculated by ajslice from the model, the segment list and each profile's own values, not "
             "measured: heights, layer counts, rounding, Z raise, interface findings and areas, estimated times")

_SEG_RE = re.compile(r"^\s*(?P<n>\d+)\s*$|^\s*(?P<um>\d+(?:\.\d*)?|\.\d+)\s*(?:um|µm|μm)\s*$|^\s*(?P<top>top)\s*$",
                     re.IGNORECASE)


class SegmentError(ValueError):
    """A segment list that cannot be (bad syntax, a profile that does not exist, a segment past the top)."""


# --------------------------------------------------------------------------- #
# segment list → profiles → heights (arithmetic only)
# --------------------------------------------------------------------------- #
@dataclass
class SegmentSpec:
    """One segment as the user wrote it: a profile reference and exactly one of layers / height_um / to_top."""
    profile_ref: str
    layers: Optional[int] = None
    height_um: Optional[float] = None
    to_top: bool = False

    @property
    def amount_text(self) -> str:
        if self.to_top:
            return "top"
        if self.layers is not None:
            return f"{self.layers} layers"
        return f"{self.height_um:g} µm"


@dataclass
class Segment:
    """One segment with its arithmetic (all heights µm, ours)."""
    index: int                     # 1-based, from the plate up
    spec: SegmentSpec
    profile: ProcessProfile
    layer_height_um: float
    n_layers: int
    z_start_um: float
    z_end_um: float
    k_start: int                   # the first layer's number counted over the whole stack (global)
    rounding_um: Optional[float] = None    # n·h − the requested height (a height in µm only); 0 = exact
    interval_um: Optional[tuple] = None    # the profile's layer-height interval (lo, hi), or None

    @property
    def label(self) -> str:
        return f"S{self.index}"

    @property
    def height_um(self) -> float:
        return self.z_end_um - self.z_start_um

    def as_dict(self) -> dict:
        p = self.profile
        return {"index": self.index, "label": self.label, "profile": self.spec.profile_ref,
                "profile_label": p.preset_label, "requested": self.spec.amount_text,
                "layer_height_um": self.layer_height_um, "n_layers": self.n_layers,
                "k_start_global": self.k_start, "k_end_global": self.k_start + self.n_layers,
                "z_start_um": _r(self.z_start_um), "z_end_um": _r(self.z_end_um), "height_um": _r(self.height_um),
                "rounding_um": None if self.rounding_um is None else _r(self.rounding_um),
                "layer_height_interval_um": None if self.interval_um is None else list(self.interval_um),
                "critical_angle_deg": p.critical_angle_deg, "line_width_um": round(p.line_width_mm * 1000.0, 6),
                **record_dict({"arc_diameter_um": p.arc_diameter_um}), "scan_speed_mm_s": p.scan_speed_mm_s}


def _r(v: float, nd: int = 6) -> float:
    return round(float(v), nd)


def parse_segments(text: str) -> list[SegmentSpec]:
    """"<profile>:<layers | <x>um | top>,…" → specs.  The profile is everything before the LAST ':' (a table file path
    may hold a drive letter); a bare whole number is a layer count, a number with um / µm a height."""
    if not text or not str(text).strip():
        raise SegmentError("--segments: no segments given (e.g. 300:20,300-LFP:top)")
    out = []
    for i, tok in enumerate(str(text).split(",")):
        tok = tok.strip()
        if ":" not in tok:
            raise SegmentError(f"segment {i + 1} {tok!r}: expected <profile>:<layers | <x>um | top>")
        ref, amount = tok.rsplit(":", 1)
        ref = ref.strip()
        if not ref:
            raise SegmentError(f"segment {i + 1} {tok!r}: no profile before ':'")
        m = _SEG_RE.match(amount)
        if not m:
            raise SegmentError(f"segment {i + 1} {tok!r}: {amount.strip()!r} is not a layer count, a height "
                               "(e.g. 40um) or 'top'")
        if m.group("n") is not None:
            n = int(m.group("n"))
            if n < 1:
                raise SegmentError(f"segment {i + 1} {tok!r}: a segment needs at least one layer")
            out.append(SegmentSpec(ref, layers=n))
        elif m.group("um") is not None:
            h = float(m.group("um"))
            if not h > 0:
                raise SegmentError(f"segment {i + 1} {tok!r}: the height must be > 0")
            out.append(SegmentSpec(ref, height_um=h))
        else:
            out.append(SegmentSpec(ref, to_top=True))
    for i, s in enumerate(out[:-1]):
        if s.to_top:
            raise SegmentError(f"segment {i + 1}: only the last segment may run to the top")
    return out


#: The three values the user gives (never assumed): critical angle, arc diameter, layer height — the fields of the
#: profile, as `slice --crit / --arc-diameter / --layer` set them.  Given to a multi-material job, each one is every
#: ink's value; a value not given is each ink's own preset value.
USER_VALUE_FIELDS: tuple[str, ...] = ("critical_angle_deg", "arc_diameter_um", "layer_height_um")
#: the order `slice` (and the app's Settings) record the user's values in (`ProcessProfile.user_supplied`)
_RECORD_ORDER: tuple[str, ...] = ("arc_diameter_um", "layer_height_um", "critical_angle_deg")


def user_values(values: Optional[dict] = None) -> dict:
    """The user's values for every ink, checked: only the three fields of `USER_VALUE_FIELDS`, a value None left out,
    each > 0 and the critical angle in (0, 90] (as `slice` checks them).  {} when none is given (each ink's preset)."""
    out: dict = {}
    try:
        given = read_old_names(values or {}, "The values for every ink")   # an earlier name: read as its field
    except ValueError as e:
        raise SegmentError(str(e)) from None
    for k, v in given.items():
        if v is None:
            continue
        if k not in USER_VALUE_FIELDS:
            raise SegmentError(f"{k!r} is not a value given to every ink ({', '.join(USER_VALUE_FIELDS)})")
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise SegmentError(f"{k}: {v!r} is not a number") from None
        if not math.isfinite(f) or f <= 0:
            raise SegmentError(f"{'arc diameter (arc_diameter_um)' if k == 'arc_diameter_um' else k} must be > 0 "
                               f"(got {f:g})")
        if k == "critical_angle_deg" and f > 90:
            raise SegmentError(f"the critical angle must be in (0, 90] degrees from the substrate (got {f:g})")
        out[k] = f
    return {k: out[k] for k in _RECORD_ORDER if k in out}


def _profile_from_entry(key, entry: dict, values: Optional[dict] = None) -> ProcessProfile:
    """`ProcessProfile.from_nozzle` for an entry of a preset table that is not the loaded one; `values` (the user's,
    see `user_values`) go on top and are recorded as the user's, as `from_nozzle` records them."""
    from .model import _PRESET_FIELDS, growth_low_from_entry, short_stroke_from_entry
    base = {k: entry[k] for k in _PRESET_FIELDS if k in entry}
    low = growth_low_from_entry(entry)                  # a fitted table's growth range: its low end per type
    if low is not None:
        base["growth_low_um"] = low
    ss = short_stroke_from_entry(entry)                 # a fitted table's short-stroke threshold (bead widths)
    if ss is not None:
        base["short_stroke_bead_widths"] = ss
    ov = dict(values or {})
    base.update(ov)
    return ProcessProfile(nozzle_um=key, user_supplied=tuple(ov), preset_notes=dict(entry.get("notes", {})),
                          preset_label=entry.get("label", str(key)), **base)


def _key(ref: str):
    return int(ref) if ref.isdigit() else ref


def resolve_profile(ref: str, values: Optional[dict] = None) -> tuple[ProcessProfile, dict]:
    """A profile reference → (profile, its preset-table entry).  `ref` = a preset id of the loaded table (the one
    `slice --nozzle` reads: config/nozzles.json or $AJSLICE_NOZZLES), or `<table.json>#<id>` (a fitted table written
    by `calibrate-fit --out`), or `<table.json>` holding exactly one preset.  `values`: the user's critical angle,
    arc diameter and layer height for every ink (`user_values`); each one given replaces the preset's and is recorded
    as the user's (the profile `slice --nozzle <id> --crit …` builds).  None or {}: the preset's own values, as
    before."""
    ov = user_values(values)
    ref = str(ref).strip()
    path, _, pid = ref.partition("#")
    if path.lower().endswith(".json"):
        p = Path(path)
        if not p.is_file():
            raise SegmentError(f"profile {ref!r}: no such preset table file {p}")
        try:
            table = load_presets(str(p))
        except Exception as exc:
            raise SegmentError(f"profile {ref!r}: the preset table {p} could not be read "
                               f"({exc.__class__.__name__}: {exc})") from exc
        if pid:
            k = _key(pid)
            if k not in table:
                raise SegmentError(f"profile {ref!r}: no preset {pid!r} in {p.name} ({sorted(map(str, table))})")
        elif len(table) == 1:
            k = next(iter(table))
        else:
            raise SegmentError(f"profile {ref!r}: {p.name} holds {len(table)} presets — name one with "
                               f"{p.name}#<id> ({sorted(map(str, table))})")
        entry = table[k]
        return _profile_from_entry(k, entry, ov), entry
    if pid:
        raise SegmentError(f"profile {ref!r}: '#<id>' goes after a .json preset table file")
    if PRESET_ERROR:
        raise PresetTableError(PRESET_ERROR)
    k = _key(ref)
    if k not in NOZZLE_PRESETS:
        raise SegmentError(f"profile {ref!r} is not in the preset table ({sorted(map(str, NOZZLE_PRESETS))}); give a "
                           "preset id or <fitted table.json>#<id>")
    return ProcessProfile.from_nozzle(k, **ov), NOZZLE_PRESETS[k]


def layer_height_interval(entry: dict) -> Optional[tuple]:
    """The entry's layer-height interval (lo, hi) µm, or None when it carries none (every 1.0 preset)."""
    v = (entry or {}).get("layer_height_interval_um")
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        return None
    try:
        lo, hi = float(v[0]), float(v[1])
    except (TypeError, ValueError):
        return None
    return (lo, hi) if 0 < lo <= hi else None


def plan_segments(specs: Sequence[SegmentSpec], model_height_um: float,
                  profiles: Optional[Sequence[tuple[ProcessProfile, dict]]] = None,
                  values: Optional[dict] = None) -> tuple[list[Segment], list[str]]:
    """The segments' layer counts and heights, by arithmetic only.  Returns (segments, notes); raises SegmentError for
    what cannot be: a segment that starts at or above the model's top, ends past it, or a list that stops while another
    whole layer of the last ink would still fit under the top (that part of the model would not print).  `values`:
    the user's values for every ink (`resolve_profile`), read only when `profiles` is not given."""
    H = float(model_height_um)
    if not H > 0:
        raise SegmentError(f"the model has no height ({H:g} µm)")
    if profiles is None:
        profiles = [resolve_profile(s.profile_ref, values) for s in specs]
    segs: list[Segment] = []
    notes: list[str] = []
    z = 0.0
    k = 0
    for i, (s, (prof, entry)) in enumerate(zip(specs, profiles)):
        h = float(prof.layer_height_um)
        if not h > 0:
            raise SegmentError(f"segment {i + 1} ({s.profile_ref}): layer height {h:g} µm")
        if z >= H - TOP_TOL_LAYERS * h:
            raise SegmentError(f"segment {i + 1} ({s.profile_ref}: {s.amount_text}) starts at {z:g} µm, at or above "
                               f"the model's top ({H:g} µm): the segments below already reach the top")
        rounding = None
        if s.to_top:
            n = int(math.floor((H - z) / h + TOP_TOL_LAYERS))
            if n < 1:
                raise SegmentError(f"segment {i + 1} ({s.profile_ref}: top): less than one {h:g} µm layer is left "
                                   f"above {z:g} µm (model {H:g} µm)")
        elif s.layers is not None:
            n = int(s.layers)
        else:
            n = int(math.floor(float(s.height_um) / h + 0.5))      # nearest whole layer, half up
            if n < 1:
                raise SegmentError(f"segment {i + 1} ({s.profile_ref}: {s.height_um:g} µm) is less than half of one "
                                   f"{h:g} µm layer of that ink")
            rounding = n * h - float(s.height_um)
            if abs(rounding) > 1e-9:
                notes.append(f"S{i + 1} ({s.profile_ref}): {s.height_um:g} µm asked = {s.height_um / h:.4g} layers of "
                             f"{h:g} µm; rounded to {n} layers = {n * h:g} µm ({rounding:+.4g} µm) (ours)")
            else:
                rounding = 0.0
        end = z + n * h
        if end > H + TOP_TOL_LAYERS * h:
            raise SegmentError(f"segment {i + 1} ({s.profile_ref}: {s.amount_text}) would end at {end:g} µm, past the "
                               f"model's top ({H:g} µm): at most {int(math.floor((H - z) / h + TOP_TOL_LAYERS))} "
                               f"layers of {h:g} µm fit above {z:g} µm")
        segs.append(Segment(index=i + 1, spec=s, profile=prof, layer_height_um=h, n_layers=n, z_start_um=z,
                            z_end_um=end, k_start=k, rounding_um=rounding, interval_um=layer_height_interval(entry)))
        z, k = end, k + n
    last = segs[-1]
    left = H - last.z_end_um
    if left >= last.layer_height_um * (1.0 - TOP_TOL_LAYERS):
        raise SegmentError(f"the segments end at {last.z_end_um:g} µm but the model is {H:g} µm tall: {left:g} µm of it "
                           f"would not print — end the list with <profile>:top or add a segment")
    if left > 1e-9:
        notes.append(f"the top {left:.4g} µm of the model is less than one {last.layer_height_um:g} µm layer of "
                     f"{last.spec.profile_ref} and is not printed (as `slice` does) (ours)")
    return segs, notes


def interface_interval(segs: Sequence[Segment], i: int) -> Optional[tuple]:
    """The interval of the interface height on top of segment i (0-based): [sum n·lo, sum n·hi] over segments 0..i, or
    None when one of them carries no layer-height interval."""
    lo = hi = 0.0
    for s in segs[: i + 1]:
        if s.interval_um is None:
            return None
        lo += s.n_layers * s.interval_um[0]
        hi += s.n_layers * s.interval_um[1]
    return (lo, hi)


# --------------------------------------------------------------------------- #
# slicing: one plan per segment, through the existing pipeline
# --------------------------------------------------------------------------- #
@dataclass
class SegmentResult:
    segment: Segment
    result: Any                    # pipeline.SliceResult
    name: str                      # file stem / command name
    start_xy: Optional[tuple] = None   # the whole-model plan's start corner (lisp.order.plan_start), mm

    @property
    def plan(self) -> BuildPlan:
        return self.result.plan


def prepared_model(mesh, *, target_height_mm: Optional[float] = None, scale: Optional[float] = None,
                   center_xy: bool = True):
    """The model repaired, scaled and centred ONCE (the steps `slice_mesh_obj` runs before slicing): (mesh, note)."""
    from .io.stl import prepare_mesh, repair_if_needed
    try:
        mesh, _ = repair_if_needed(mesh)
    except Exception:                            # best effort, as in the pipeline
        pass
    return prepare_mesh(mesh, target_height_mm=target_height_mm, scale=scale, center_xy=center_xy)


def cut_piece(mesh, z0_mm: float, z1_mm: float):
    """The part of `mesh` between z0 and z1 (mm), capped (watertight where the model is)."""
    import trimesh
    lo, hi = (float(v) for v in mesh.bounds[:, 2])
    piece = mesh
    if z0_mm > lo + 1e-12:
        piece = trimesh.intersections.slice_mesh_plane(piece, [0, 0, 1], [0, 0, z0_mm], cap=True)
    if z1_mm < hi - 1e-12:
        piece = trimesh.intersections.slice_mesh_plane(piece, [0, 0, -1], [0, 0, z1_mm], cap=True)
    return piece


def slice_segments(stl_path, segs: Sequence[Segment], *, name: str, target_height_mm: Optional[float] = None,
                   scale: Optional[float] = None, center_xy: bool = True, settings: Optional[dict] = None,
                   workers: Optional[int] = None, progress=None, prepared=None) -> list[SegmentResult]:
    """One SliceResult per segment.  One segment = `pipeline.slice_stl(stl_path, profile, target_height_mm, scale,
    center_xy, **settings)` (what `ajslice slice` runs).  Several = per segment `pipeline.slice_mesh_obj(piece, profile,
    center_xy=False, **settings)` on the prepared model cut to [start, end]; the plan's scale note names the cut.
    `settings` = `cli._slice_settings` without name / z0 / center_xy (fill, passes, cal box, fillets, thin, growth,
    order, edge).  `prepared` = (mesh, note) from `prepared_model` (made here when None)."""
    from .pipeline import slice_mesh_obj, slice_stl
    kw = dict(settings or {})
    for k in ("name", "z0_mm", "center_xy"):
        kw.pop(k, None)
    out: list[SegmentResult] = []
    if len(segs) == 1:
        s = segs[0]
        nm = f"{name}_{s.label}"
        res = slice_stl(stl_path, s.profile, name=nm, target_height_mm=target_height_mm, scale=scale,
                        progress=progress, workers=workers, z0_mm=None, center_xy=center_xy, **kw)
        res.plan.name = nm
        _check_count(s, res)
        return [SegmentResult(s, res, nm)]
    if prepared is None:
        from .io.stl import load_mesh
        prepared = prepared_model(load_mesh(stl_path), target_height_mm=target_height_mm, scale=scale,
                                  center_xy=center_xy)
    P, note = prepared
    src = Path(stl_path).name
    top_mm = float(P.bounds[1, 2])
    whole: dict = {}                     # (profile, first plane) → the model sliced on that ink's grid (one per ink)
    for s in segs:
        nm = f"{name}_{s.label}"
        h = s.layer_height_um
        m = int(math.floor(s.z_start_um / h + TOP_TOL_LAYERS))           # this ink's layers under the segment
        z_lo = s.z_start_um - m * h                                       # its grid continued down to the plate
        key = (id(s.profile), s.spec.profile_ref, round(z_lo, 9))
        if key not in whole:
            whole[key] = slice_mesh_obj(cut_piece(P, z_lo / 1000.0, top_mm), s.profile, name=nm, center_xy=False,
                                        source_stl=src, progress=progress, workers=workers, **kw)
        H = whole[key]
        if H.plan.n_layers < m + s.n_layers:
            raise RuntimeError(f"segment {s.label}: the model on this ink's grid has {H.plan.n_layers} layers, fewer "
                               f"than the {m} under the segment + its {s.n_layers} — not written; report this")
        res = segment_of(H, m, s.n_layers, (s.z_start_um - z_lo) / 1000.0, nm, upper=s.index > 1)
        _piece_overhang(res, cut_piece(P, s.z_start_um / 1000.0, s.z_end_um / 1000.0), s.z_start_um / 1000.0)
        res.plan.scale_note = (f"{note}; segment {s.label} of {len(segs)}: the model from {s.z_start_um:g} to "
                               f"{s.z_end_um:g} µm; classified with the whole model on this ink's layer grid ("
                               f"{m} layer(s) of it under the segment, first plane at {z_lo + h / 2:g} µm) and cut to "
                               f"its layers {s.k_start}-{s.k_start + s.n_layers - 1} of the stack, k GLOBAL (k = "
                               f"{s.k_start} at {s.z_start_um:g} µm) (ours)")
        _check_count(s, res)
        from .lisp.order import plan_start
        out.append(SegmentResult(s, res, nm, start_xy=plan_start(H.plan)))
    return out


def _piece_overhang(res, piece, z0_mm: float) -> None:
    """The mesh overhang check (`slicer.overhang.mesh_overhang`, the OVERHANG flag of `pipeline`) of the segment's own
    piece of the model, as when the piece was sliced alone (its base on the interface is not an overhang: the
    interface check judges it).  Replaces the whole model's report, flag and header line."""
    from .pipeline import _overhang_flag
    from .slicer.overhang import mesh_overhang
    prof, plan = res.plan.profile, res.plan
    piece = piece.copy()
    piece.apply_translation([0.0, 0.0, -z0_mm])
    plan.flags = [f for f in plan.flags if f.code != "OVERHANG"]
    plan.extra_header = [ln for ln in plan.extra_header if not ln.startswith("overhang: ")]
    try:
        res.overhang = mesh_overhang(piece, prof.critical_angle_deg, profile=prof)
    except Exception as exc:                     # report, never fatal (as the pipeline)
        res.overhang = None
        res.notes.append(f"overhang report failed: {exc}")
        from .progress import Cancelled
        if not isinstance(exc, Cancelled):       # v1.8 (E5): its verdict is not lost silently
            from .pipeline import check_error_flags
            plan.flags.extend(check_error_flags("mesh overhang check", exc))
        return
    plan.extra_header.append("overhang: " + res.overhang.summary())
    f = _overhang_flag(res)
    if f is not None:
        plan.flags.append(f)


def segment_of(H, m: int, n: int, dz_mm: float, name: str, upper: bool = False):
    """Layers m … m + n − 1 of the slice result `H` (the whole model sliced and classified on one ink's grid) as a
    result of their own: k from 0, heights from the segment's start (− `dz_mm`).  Every feature keeps the class the
    whole model gave it (a column or wall that crosses an interface is the same column or wall on both sides, as in one
    plan; Tartnik 1.7a A8 — `slicer.classify` judges a layer with the layers under it: `_drops_jutting`, the column
    tracks).  The flags, the support layers, the near misses and the lean report are those of the kept layers; the
    classify counts and the header's count lines are the whole model's (said in the notes).  `upper`: the segment
    stands on another one: its first layer's SUPPORT findings (judged against this ink's own layer below, which is not
    printed) are left to the interface check, which judges that layer on the real layer under it."""
    import copy
    from dataclasses import replace
    from .slicer.overhang import column_lean_report
    p = H.plan

    def keep(k) -> bool:
        return k is not None and m <= k < m + n

    cols = []
    for c in p.columns:
        idx = [i for i, (k, _, _) in enumerate(c.centers) if keep(k)]
        if not idx:
            continue
        cen = [(c.centers[i][0] - m, c.centers[i][1], c.centers[i][2]) for i in idx]
        lean = [c.lean_deg[i] for i in idx[:-1] if i < len(c.lean_deg)]
        cols.append(replace(c, centers=cen, base_xy=(cen[0][1], cen[0][2]), lean_deg=lean,
                            min_lean_deg=min(lean) if lean else 90.0,
                            extra_drops={k - m: v for k, v in c.extra_drops.items() if keep(k)},
                            radii={k - m: v for k, v in (getattr(c, "radii", None) or {}).items() if keep(k)}))
    ids = {c.id for c in cols} | {pf.id for pf in p.paths if keep(pf.k) and pf.id}

    def keep_flag(f) -> bool:
        if upper and f.k == m and f.code == "SUPPORT":
            return False                                   # the interface check's (see the docstring)
        if f.k is not None:
            return keep(f.k)
        fid = set(getattr(f, "feature_ids", None) or ()) | ({f.feature_id} if f.feature_id else set())
        return not fid or bool(fid & ids)

    def shift(f):
        return f if f.k is None else replace(f, k=f.k - m)

    layers = [replace(L, k=L.k - m, z_mm=L.z_mm - dz_mm) for L in p.layers if keep(L.k)]
    plan = replace(p, name=name, layers=layers, columns=cols, paths=[replace(pf, k=pf.k - m) for pf in p.paths
                                                                      if keep(pf.k)],
                   flags=[shift(f) for f in p.flags if keep_flag(f)], extra_header=list(p.extra_header),
                   design={k - m: v for k, v in (p.design or {}).items() if keep(k)})
    plan.__dict__.pop("_tour_cache", None)
    sup = H.support
    if sup is not None:
        sf = [shift(f) for f in sup.flags if keep_flag(f)]
        sup = replace(sup, flags=sf, layers={k - m: v for k, v in sup.layers.items()
                                             if keep(k) and not (upper and k == m)},
                      n_fail=sum(1 for f in sf if f.severity == Severity.FAIL),
                      n_warn=sum(1 for f in sf if f.severity == Severity.WARN), n_checked=n)
    st = dict(H.slice_stats or {})
    st.update(kept_area_mm2=float(sum(q.area for L in layers for q in L.polygons)),
              dropped_area_mm2=float(sum(L.dropped_area_mm2 for L in layers)),
              closed_subtrace_holes=int(sum(len(L.filled_holes) for L in layers)),
              closed_subtrace_hole_area_mm2=float(sum(q.area for L in layers for q in L.filled_holes)))
    res = copy.copy(H)
    res.plan = plan
    res.support = sup
    res.slice_stats = st
    res.near_miss = [(k - m, d) for k, d in H.near_miss if keep(k)]
    res.strut_width_mm = {cid: w for cid, w in (H.strut_width_mm or {}).items() if cid in ids}
    res.lean_report = column_lean_report(cols, p.profile.critical_angle_deg, p.profile.layer_height_mm,
                                         strut_width_mm=res.strut_width_mm, profile=p.profile)
    res.notes = list(H.notes) + [f"layers {m}-{m + n - 1} of the model sliced on this ink's grid; the classify "
                                 "counts and the header's count lines are of that whole slice"
                                 + ("; the first layer's support is judged by the interface check" if upper else "")]
    res._cache = {}
    return res


def _check_count(s: Segment, res) -> None:
    if res.plan.n_layers != s.n_layers:
        raise RuntimeError(f"segment {s.label}: the slicer made {res.plan.n_layers} layers where the arithmetic gives "
                           f"{s.n_layers} ({s.z_start_um:g}–{s.z_end_um:g} µm at {s.layer_height_um:g} µm) — not "
                           "written; report this")


# --------------------------------------------------------------------------- #
# the interface check (the existing layer-on-layer rule, the upper profile's limits)
# --------------------------------------------------------------------------- #
@dataclass
class Interface:
    lower: str                     # "S1"
    upper: str                     # "S2"
    z_um: float                    # the interface height (ours)
    k_upper_global: int
    findings: list = field(default_factory=list)          # model.Flag (code INTERFACE)
    unsupported_area_um2: float = 0.0     # area of the upper first layer with nothing under it (ours)
    overhang_area_um2: float = 0.0        # area of it farther than the upper step from the layer below (ours)
    upper_area_um2: float = 0.0
    allowed_step_um: float = 0.0
    window_layers: int = 1
    interval_um: Optional[tuple] = None
    note: str = ""

    @property
    def worst(self) -> str:
        sev = {f.severity for f in self.findings}
        return "fail" if Severity.FAIL in sev else ("warn" if Severity.WARN in sev else "ok")

    def as_dict(self) -> dict:
        return {"lower": self.lower, "upper": self.upper, "z_um": _r(self.z_um),
                "z_interval_um": None if self.interval_um is None else [_r(v) for v in self.interval_um],
                "z_interval_text": (f"{self.interval_um[0]:.4g}–{self.interval_um[1]:.4g} µm" if self.interval_um
                                    else "no interval"),
                "k_upper_global": self.k_upper_global, "verdict": self.worst,
                "allowed_step_um": _r(self.allowed_step_um, 4), "window_layers": self.window_layers,
                "upper_first_layer_area_um2": _r(self.upper_area_um2, 2),
                "unsupported_area_um2": _r(self.unsupported_area_um2, 2),
                "overhang_area_um2": _r(self.overhang_area_um2, 2),
                "findings": [{"severity": f.severity.value, "code": f.code, "message": f.message, "k": f.k,
                              "xy_um": None if f.xy_mm is None else [_r(f.xy_mm[0] * 1000.0, 3),
                                                                      _r(f.xy_mm[1] * 1000.0, 3)]}
                             for f in self.findings],
                "note": self.note}


def _layer_parts(plan: BuildPlan, k: int, prof: ProcessProfile, *, drops_as_polys: bool):
    """(polygons, items) of layer k of `plan` in the support check's terms.  With `drops_as_polys` the column drops are
    their PRINTED discs at `prof`'s own droplet and stroke, added to the polygons (a layer below another ink);
    otherwise they are drop items (the upper layer: discs at the upper profile, as the check draws them)."""
    from shapely.geometry import Point
    from .slicer.support import QUAD_SEGS, _centreline, _Item
    L = next((x for x in plan.layers if x.k == k), None)
    polys = list(L.polygons) if L is not None else []
    lw = float(prof.line_width_mm)
    items = [_Item(f.id or f"path@{f.k}", _centreline(f), lw / 2.0, True) for f in plan.paths if f.k == k]
    for c in plan.columns:
        xy = c.center_at(k)
        if xy is None:
            continue
        r = c.radius_at(k)
        if drops_as_polys:
            polys.append(Point(xy).buffer(printed_arc_radius_for(prof, r), quad_segs=QUAD_SEGS))
        else:
            items.append(_Item(c.id, Point(xy), r, True, True))
    return polys, items


def check_interface(lower: SegmentResult, upper: SegmentResult, segs: Sequence[Segment]) -> Interface:
    """The first layer of `upper` on the last layer of `lower` by the existing rule (`slicer.support._support_layer`),
    with the upper profile (step limit, droplet, stroke) and the lower layers' own printed footprints.  The rule's
    triangle (a jut judged over 2 … ANGLE_WINDOW_LAYERS layers) uses j × the upper layer height as its height; it
    is used only when the lower ink's layer is at least as tall as the upper one (it then never credits more height
    than was built); otherwise a one-layer jut past one step is judged alone (no triangle)."""
    from .slicer.support import ANGLE_WINDOW_LAYERS, _support_layer, _support_region, _SupCfg
    pu, pl = upper.segment.profile, lower.segment.profile
    lo_plan, up_plan = lower.plan, upper.plan
    n_lo = lo_plan.n_layers
    polys, items = _layer_parts(up_plan, 0, pu, drops_as_polys=False)
    b_polys, b_items = _layer_parts(lo_plan, n_lo - 1, pl, drops_as_polys=True)
    dz = pu.layer_height_mm
    tanc = math.tan(math.radians(pu.critical_angle_deg))
    cfg = _SupCfg(pu.droplet_mm, tanc, pu)
    window = []
    if pl.layer_height_um >= pu.layer_height_um:
        for j in range(2, min(ANGLE_WINDOW_LAYERS, n_lo) + 1):
            wp, wi = _layer_parts(lo_plan, n_lo - j, pl, drops_as_polys=True)
            window.append((j, wp, wi))
    kg = upper.segment.k_start
    z = upper.segment.z_start_um
    dz_j = pu.lean_dz_mm(dz, None)       # judged as SUPPORT judges the upper ink (its growth range's low end, if any)
    flags, _n, rec = _support_layer(kg, z / 1000.0 + dz / 2.0, polys, items, b_polys, b_items, dz_j, cfg, window)
    i_lo = lower.segment.index - 1
    itf = Interface(lower=lower.segment.label, upper=upper.segment.label, z_um=z, k_upper_global=kg,
                    allowed_step_um=dz_j / tanc * 1000.0, window_layers=max([1] + [j for j, *_ in window]),
                    interval_um=interface_interval(segs, i_lo))
    S = _support_region(polys, items, pu.droplet_mm, pu.arc_stroke_mm)
    B = _support_region(b_polys, b_items, pu.droplet_mm, pu.arc_stroke_mm)
    if S is not None:
        itf.upper_area_um2 = float(S.area) * 1e6
        itf.unsupported_area_um2 = float(S.area if B is None else S.difference(B).area) * 1e6
    if rec is not None:
        itf.overhang_area_um2 = sum(float(sp.area_um2) for sp in rec.spots)
    who = (f"interface {lower.segment.label}→{upper.segment.label} at {z:g} µm ({lower.segment.spec.profile_ref} "
           f"under {upper.segment.spec.profile_ref})")
    for f in flags:
        itf.findings.append(Flag(f.severity, "INTERFACE", f"{who}: {f.message}", k=f.k, xy_mm=f.xy_mm,
                                 feature_id=f.feature_id, feature_ids=f.feature_ids))
    if S is None:
        itf.note = "the upper segment's first layer prints nothing"
    if not window and pl.layer_height_um < pu.layer_height_um:
        itf.note = ((itf.note + "; ") if itf.note else "") + (
            f"no triangle across the interface: the lower ink's {pl.layer_height_um:g} µm layer is thinner than the "
            f"upper ink's {pu.layer_height_um:g} µm, so a jut past one step is judged on this layer alone")
    return itf


def check_interfaces(results: Sequence[SegmentResult]) -> list[Interface]:
    segs = [r.segment for r in results]
    return [check_interface(a, b, segs) for a, b in zip(results, results[1:])]


# --------------------------------------------------------------------------- #
# outputs: one .lsp per segment (the plain writer), the run sheet, multimat_summary.json
# --------------------------------------------------------------------------- #
def global_plan(plan: BuildPlan, k0: int, z0_mm: float) -> BuildPlan:
    """A copy of `plan` with every layer number + `k0` and every height + `z0_mm`, the layers below held as empty
    layers (the writer then draws layers k0 … with the arc start angle and the "; k=" lines of one plan from the
    plate).  `plan` itself is not changed."""
    import copy
    from dataclasses import replace
    from .model import SliceLayer
    q = copy.copy(plan)
    q.__dict__.pop("_tour_cache", None)          # the tour cache is keyed by layer: a fresh one for the copy
    if k0:
        q.layers = ([SliceLayer(k=k, z_mm=0.0) for k in range(k0)]
                    + [replace(L, k=L.k + k0, z_mm=L.z_mm + z0_mm) for L in plan.layers])
        q.paths = [replace(pf, k=pf.k + k0) for pf in plan.paths]
        q.columns = [replace(c, centers=[(k + k0, x, y) for (k, x, y) in c.centers],
                             extra_drops={k + k0: v for k, v in c.extra_drops.items()},
                             radii={k + k0: v for k, v in (getattr(c, "radii", None) or {}).items()})
                     for c in plan.columns]
        q.flags = [f if f.k is None else replace(f, k=f.k + k0) for f in plan.flags]
        q.design = {k + k0: v for k, v in (plan.design or {}).items()}
    return q


def file_plan(r: SegmentResult, n_segments: int = 1, first_file: Optional[str] = None) -> BuildPlan:
    """The plan a segment's FILE is written from: its own plan with every layer number made global over the stack
    (+ the segment's first global layer `k_start`) and its heights absolute (+ its start height), and the layers below
    it held as empty layers, so the writer (`lisp.emit.emit_lisp`, which cuts a large command into parts) draws
    layers k_start … k_start + n − 1 with the arc start angle and the "; k=" lines of one plan of the whole stack.
    The segment's own plan (k from 0, what every check judged) is not changed.  A segment starting at k = 0 is written
    from its own plan, unchanged (so one segment = the `slice` file byte for byte).  Two header lines name the segment,
    its ink, its global layers and its planned Z start.  A segment above the first is written without the calibration
    mark, its header naming `first_file` (file 1) as where XY is found (the mark is printed once,
    on the first layer of the print; `lisp.bands.later_file_plan`)."""
    s, plan = r.segment, r.plan
    k0 = int(s.k_start)
    if k0 == 0 and n_segments <= 1:
        return plan
    q = global_plan(plan, k0, s.z_start_um / 1000.0)
    ref = getattr(plan, "reference_set", None)
    if ref is not None:                          # the file's reference set on its global layers (ajslice.refset)
        q.reference_set = ref.at(ref.slot, (k0, k0 + s.n_layers))
    q.extra_header = list(plan.extra_header) + [
        f"MULTI-MATERIAL segment {s.label} of {n_segments}: ink {s.spec.profile_ref} ({s.profile.preset_label}), "
        f"{s.n_layers} layers x {s.layer_height_um:g} um = global layers {k0}-{k0 + s.n_layers - 1} (k GLOBAL)",
        f"planned Z start +{s.z_start_um:g} um, {Z_DATUM}; planned height {s.height_um:g} um (ours); measure the "
        "built height before this file (run sheet)"]
    if s.index > 1:
        from .lisp.bands import later_file_plan
        q = later_file_plan(q, first_file or f"{r.name.rsplit('_', 1)[0]}_S1.lsp")
    return q


def _time_text(summary: dict) -> str:
    pt = (summary or {}).get("print_time") or {}
    return pt.get("total_text") or pt.get("text") or "n/a"


def _flag_counts(flags) -> tuple[int, int]:
    return (sum(1 for f in flags if f.severity == Severity.FAIL), sum(1 for f in flags if f.severity == Severity.WARN))


def run_sheet(name: str, results: Sequence[SegmentResult], interfaces: Sequence[Interface], files: Sequence[Path],
              summaries: Sequence[dict], notes: Sequence[str] = (), demo_note: str = "") -> str:
    from .lisp.emit import LAB_ROUTE
    H = results[-1].segment.z_end_um
    L = [f"# {name} — multi-material run sheet (by height)", ""]
    if demo_note:
        L += [f"**{demo_note}**", ""]
    L.append(f"generated by ajslice multi | {len(results)} file(s), one per ink segment, run IN ORDER "
             f"{results[0].name} → {results[-1].name} | {sum(r.segment.n_layers for r in results)} layers, "
             f"{H:g} µm printed (ours, from each ink's layer-height value)")
    L.append("")
    L.append(f"**Lab route (each file):** {LAB_ROUTE}")
    L.append("")
    L.append(f"**Between files:** change the ink {INK_CHANGE_NOTE}. All files share XY 0,0: never re-centre, never "
             f"move the substrate. RAISE Z is {Z_DATUM} — not cumulative.")
    L.append("")
    L.append(f"_{NOT_DECIDED}._")
    L.append("")
    L.append("| order | file | ink / profile | layers | start height µm (ours) | end height µm (ours) | RAISE Z before it "
             "µm (ours) | step from the file before µm (ours) | est. time (ours) | predicted features (ours) | checks "
             "inside the segment | global layers | planned height µm (ours) | measured height of the stack before it µm |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for i, (r, f, sm) in enumerate(zip(results, files, summaries)):
        s = r.segment
        fails, warns = _flag_counts(r.plan.flags)
        step = "datum" if i == 0 else f"+{s.z_start_um - results[i - 1].segment.z_start_um:g}"
        L.append(f"| {s.index} | {Path(f).name} | {s.spec.profile_ref} ({s.profile.preset_label}) | {s.n_layers} × "
                 f"{s.layer_height_um:g} µm | {s.z_start_um:g} | {s.z_end_um:g} | +{s.z_start_um:g} | {step} | "
                 f"{_time_text(sm)} | {r.plan.predicted_features()} | FAIL {fails} WARN {warns} | "
                 f"{s.k_start}-{s.k_start + s.n_layers - 1} | {s.height_um:g} | "
                 f"{'— (the plate)' if i == 0 else '____ (measure: planned ' + format(s.z_start_um, 'g') + ')'} |")
    L.append("")
    L.append("Layer numbers are global over the stack: each file's first layer is the next number after the file "
             "below (k = its first global layer), so the arc start angle goes on from the file below. Z raise "
             "(ours) = the sum of the segments below (layers × that ink's layer-height value). The planned heights "
             "are only as good as each ink's layer-height value: MEASURE the built height before each next file "
             "(checklist) and write it beside the plan. "
             + ORDER_RULE)
    L.append("")
    L.append("**Interfaces (ours)** — the first layer of each file on the last layer of the file before, by the "
             "layer-on-layer SUPPORT rule with the upper ink's step limit:")
    L.append("")
    for itf in interfaces:
        iv = (f"{itf.interval_um[0]:.4g}–{itf.interval_um[1]:.4g} µm" if itf.interval_um else "no interval")
        L.append(f"- {itf.lower}→{itf.upper} at {itf.z_um:g} µm (interval: {iv}): {itf.worst.upper()} — allowed step "
                 f"{itf.allowed_step_um:.3g} µm; area of the upper first layer with nothing under it "
                 f"{itf.unsupported_area_um2:.0f} µm² of {itf.upper_area_um2:.0f} µm²")
        for f in itf.findings[:10]:
            L.append(f"  - {f.severity.value.upper()}: {f.message}")
        if len(itf.findings) > 10:
            L.append(f"  - … {len(itf.findings) - 10} more")
        if itf.note:
            L.append(f"  - note: {itf.note}")
    if not interfaces:
        L.append("- none (one segment)")
    L.append("")
    if notes:
        L.append("**Arithmetic notes (ours):**")
        L.append("")
        L += [f"- {n}" for n in notes]
        L.append("")
    L.append("**Process values and provenance, per file:**")
    L.append("")
    for r in results:
        L.append(f"- {r.name} ({r.segment.spec.profile_ref}):")
        L += [f"  - {ln}" for ln in r.segment.profile.provenance_lines(named=True)]
    L.append("")
    L.append("## Step checklist")
    L.append("")
    from .lisp.bands import mark_find_step
    mark = bool(results[0].plan.cal_box_mm) and len(results) > 1
    if mark:
        L.append(f"{MARK_ONCE_SHEET} ({Path(files[0]).name}).")
        L.append("")
    for i, (r, f) in enumerate(zip(results, files)):
        s = r.segment
        L.append(f"### {s.index}) {Path(f).name} — {s.spec.profile_ref}")
        L.append("0) open a NEW, empty drawing for this file [VERIFY in AutoCAD]")
        L.append(f"1) APPLOAD `{Path(f).name}` → type `{Path(f).stem}`, Enter → VMTools extension → .prg")
        L.append(f"2) confirm feature count = predicted {r.plan.predicted_features()} (ours)"
                 + (" + 1 calibration box" if r.plan.cal_box_mm and i == 0 else ""))
        n = 5
        if i:
            L.append(f"3) MEASURE the built height of the stack so far (files 1-{i}) and write it in the table: "
                     f"planned {s.z_start_um:g} µm (ours) = the interface this file starts on; a difference is the "
                     "real height of the ink(s) below against their layer-height values")
            L.append(f"4) change the ink to {s.spec.profile_ref} {INK_CHANGE_NOTE}")
            if mark:                               # Tartnik 1.7a A10: the mark is file 1's only
                L.append(mark_find_step(n, Path(files[0]).name))
                n += 1
        else:
            n = 3
        L.append(f"{n}) set scan speed {s.profile.scan_speed_mm_s:g} mm/s (focus ratio "
                 f"{s.profile.focus_ratio:g})")
        L.append(f"{n + 1}) RAISE nozzle Z by +{s.z_start_um:g} µm — {Z_DATUM}"
                 + ("  (first file: datum — no raise)" if i == 0 else ""))
        L.append(f"{n + 2}) run")
        L.append("")
    L.append(f"_{CALC_NOTE}._")
    return "\n".join(L) + "\n"


def build_summary(name: str, source: str, results: Sequence[SegmentResult], interfaces: Sequence[Interface],
                  files: Sequence[Path], summaries: Sequence[dict], notes: Sequence[str], model_height_um: float,
                  demo_note: str = "") -> dict:
    segs = []
    for r, f, sm in zip(results, files, summaries):
        d = r.segment.as_dict()
        fails, warns = _flag_counts(r.plan.flags)
        d.update({"file": Path(f).name, "command": Path(f).stem, "z_raise_um": d["z_start_um"],
                  "predicted_features": r.plan.predicted_features(), "est_time": _time_text(sm),
                  "est_seconds": ((sm.get("print_time") or {}).get("total_seconds")
                                  or (sm.get("print_time") or {}).get("seconds")),
                  "fail": fails, "warn": warns, "worst": r.plan.worst_flag().value})
        if len(results) > 1:                     # Tartnik 1.7a A10: the mark is drawn by file 1 only
            d["calibration_mark"] = bool(r.plan.cal_box_mm) and r is results[0]
        segs.append(d)
    return {"tool": "ajslice multi", "name": name, "source": source, "method": "by height (method 2)",
            "model_height_um": _r(model_height_um), "segments": segs,
            "interfaces": [i.as_dict() for i in interfaces], "notes": list(notes),
            "files": [Path(f).name for f in files], "z_raise_basis": Z_DATUM,
            "ink_change": f"change the ink {INK_CHANGE_NOTE}",
            "not_decided": NOT_DECIDED, "calculations_note": CALC_NOTE, "demonstration": demo_note or None}


def write_outputs(out: Path, name: str, source: str, results: Sequence[SegmentResult],
                  interfaces: Sequence[Interface], notes: Sequence[str], model_height_um: float,
                  demo_note: str = "") -> list[Path]:
    """One `<name>_S<i>.lsp` per segment by `lisp.emit.emit_lisp` (the plain writer `slice` uses for its file), then
    `<name>_multimat_runsheet.md` and `multimat_summary.json`.  Returns the paths written."""
    from .lisp.emit import emit_lisp
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    summaries = []
    for r in results:
        rep = r.result.summary()
        summaries.append(rep)
        files.append(emit_lisp(file_plan(r, len(results), files[0].name if files else None), out, slice_report=rep,
                               start_xy=r.start_xy if len(results) > 1 else None).path)
    sheet = out / f"{name}_multimat_runsheet.md"
    sheet.write_text(run_sheet(name, results, interfaces, files, summaries, notes, demo_note), encoding="utf-8")
    js = out / "multimat_summary.json"
    d = build_summary(name, source, results, interfaces, files, summaries, notes, model_height_um, demo_note)
    extra = []
    if getattr(results[0].plan, "reference_set", None) is not None:      # one reference set per file (ajslice.refset)
        from . import refset
        fp = [(file_plan(r, len(results), files[0].name), f.name, None) for r, f in zip(results, files)]
        d["reference_set"] = refset.print_block(fp)
        ref_csv = out / results[0].plan.reference_set.sheet
        ref_csv.write_text(refset.sheet_csv(refset.sheet_rows(results[0].plan, name=name, files=fp)), encoding="utf-8")
        extra = [ref_csv]
    d["files"] = [p.name for p in files] + [sheet.name, js.name] + [p.name for p in extra]
    js.write_text(json.dumps(d, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return files + [sheet, js] + extra
