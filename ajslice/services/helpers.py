"""
ajslice.services.helpers — shared non-widget logic behind Tartnik / CLI / optimizer (promoted from ajslice.ui._helpers in 1.7.2).

Plain Python (no ``st.*`` calls) so it can be unit-tested and reused.

The STL route goes through the ONE shared pipeline, ``ajslice.pipeline.slice_stl`` →
``SliceResult.summary()`` (frozen interface, COMMON.md); this module only adapts its
output for display (numpy-only mesh view for ``st.cache_data``, µm tables) and packs the
downloads.  Modules that change often (``lisp.*``, ``slicer.scale``)
are imported lazily and every failure is returned as a message, never raised.

Units: mm inside plans (model rule); every table built here for the UI is in µm.

v0.3: adapters for the progress / estimate / scale-suggestion / layer-status contract
(``ajslice.progress``, implemented by in ``ajslice.pipeline``).  Each one looks the pipeline
function up at call time and falls back to what v0.2 already has (the layer count from the extents, the
minimum-printable-scale tool, the worst flag per layer), saying so in a ``source`` field.

v0.4.2: the minimum printable scale and its curve in the suggestion (:func:`below_min_size`, :func:`fraction_at_scale`),
the plain-language verdict (:func:`verdict_headline`, :data:`CODE_INFO`), DROPPED layer counts, the fillet line, and
``square_fillets`` passed to the pipeline.

v0.5.0 (UI layout pass): the display pieces of the new layout that need no Streamlit — provenance tags
(:func:`prov_tags`, :func:`prov_tags_html`), the short verdict line (:func:`verdict_line`), codes with their plain
meaning (:func:`codes_plain`), the top bar and the status bar (:func:`topbar_html`, :func:`statusbar_html`).
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import io
import json
import math
import os
import re
import tempfile
import threading
import zipfile
from collections import OrderedDict
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from ..assumptions import Assumption, register
from ..model import NOZZLE_PRESETS, BuildPlan, Flag, ProcessProfile, Severity
from ..model import ANGLE_EPS_DEG, deposit_reads_bead_width, profile_asdict, read_old_names, record_dict
from ..progress import (LAYER_CONFIRM, SECONDS_CONFIRM, Cancelled, FailureRange, LayerStatus,
                        ScaleSuggestion, SliceEstimate)
from ..rules.constraints import validate_name

# Fields the sidebar edits, in display order.  `pillar_max_diam_um` and
# `leaning_clearance_um` live in the "advanced" expander.
PROFILE_WIDGET_FIELDS: tuple[str, ...] = (
    "arc_diameter_um", "layer_height_um", "min_trace_um", "critical_angle_deg", "clearance_um",
    "scan_speed_mm_s", "focus_ratio", "pillar_max_diam_um", "leaning_clearance_um", "line_width_um",
    "shutter_cycle_s")                                  # v0.8: the shutter-time baseline (desktop app settings)
# Never silently assumed: the app shows a warning until the
# user changes or confirms them.
CRITICAL_USER_FIELDS: tuple[str, ...] = ("arc_diameter_um", "layer_height_um", "critical_angle_deg")
FIELD_LABELS: dict[str, str] = {
    "arc_diameter_um": "arc diameter", "layer_height_um": "layer height", "min_trace_um": "min trace",
    "critical_angle_deg": "critical angle", "clearance_um": "clearance", "scan_speed_mm_s": "scan speed",
    "focus_ratio": "focus ratio", "pillar_max_diam_um": "pillar max diameter",
    "leaning_clearance_um": "leaning clearance", "line_width_um": "bead width",
    "shutter_cycle_s": "time per feature"}
MESH_TYPES: tuple[str, ...] = ("stl", "obj", "ply", "off")   # what trimesh reads (v1.6: no 3MF reader is shipped)

# Fallback copy of the band checklist (the wording confirmed on 2026-10-23).  Used ONLY when the
# single constant cannot be found in ajslice.lisp — see band_checklist().
FALLBACK_BAND_CHECKLIST = (
    "B1 → Bn in order; origin 0,0 shared, k global, never re-centre. For each band: "
    "APPLOAD <name>_Bi.lsp → type <name>_Bi → VMTools extension → .prg → confirm feature count = "
    "predicted → set scan speed → raise Z by the run-sheet value (from the band-1 datum) → run.")
_CHECKLIST_NAMES = ("BAND_CHECKLIST", "RUN_SHEET_CHECKLIST", "RUNSHEET_CHECKLIST", "BAND_CHECKLIST_TEXT",
                    "CHECKLIST", "OPERATOR_CHECKLIST", "LAB_ROUTE_CHECKLIST")
# Wording since 2026-10-23: band files share layer names and the copy passes select
# by layer across the whole drawing.  Used ONLY when the constant is not found — new_drawing_note().
FALLBACK_NEW_DRAWING_NOTE = ("Load each band file into a NEW, empty drawing — copy passes select by layer across "
                             "the whole drawing [VERIFY in AutoCAD]")
_MARKER_RE = re.compile(r"\[(?:ASSUMED|VERIFY|MISSING)[^\]]*\]")


# --------------------------------------------------------------------------- #
# small value helpers
# --------------------------------------------------------------------------- #
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_float_list(text: str, n: int, default: float, label: str = "value") -> list[float]:
    """'0.25, 0.3' → [0.25, 0.3]; blank → n × default; a single value is broadcast."""
    txt = (text or "").strip()
    if not txt:
        return [float(default)] * n
    try:
        vals = [float(v) for v in txt.replace(";", ",").split(",") if v.strip()]
    except ValueError as exc:
        raise ValueError(f"{label}: could not parse '{text}'") from exc
    if len(vals) == 1:
        vals = vals * n
    if len(vals) != n:
        raise ValueError(f"{label}: expected {n} values, got {len(vals)}")
    return vals


def stl_temp_path(data: bytes, sha: str, suffix: str = ".stl") -> Path:
    """Deterministic temp path for an upload (same bytes → same path)."""
    d = Path(tempfile.gettempdir()) / "ajslice_uploads"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{sha[:16]}{suffix if suffix.startswith('.') else '.' + suffix}"
    if not p.exists() or p.stat().st_size != len(data):
        p.write_bytes(data)
    return p


def safe_name(stem: str, fallback: str = "Sliced_part") -> str:
    """File stem → legal AutoLISP command name (delegates to pipeline.safe_command_name)."""
    try:
        from ..pipeline import safe_command_name
        s = safe_command_name(stem)
    except Exception:                                   # pragma: no cover - pipeline is frozen
        s = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in stem).strip("_") or fallback
        if s[0].isdigit():
            s = "M_" + s
        s = s[:48]
    return fallback if validate_name(s) else s


# --------------------------------------------------------------------------- #
# process profile: preset defaults, user_supplied, provenance markers
# --------------------------------------------------------------------------- #
def nozzle_options() -> list:
    """Preset ids from the table (config/nozzles.json or $AJSLICE_NOZZLES), 300 first if present."""
    keys = list(NOZZLE_PRESETS)
    return sorted(keys, key=lambda k: (k != 300, str(k)))


def nozzle_label(nozzle) -> str:
    """Preset label from the table (+ the id when the label does not already contain it)."""
    label = str(NOZZLE_PRESETS.get(nozzle, {}).get("label", nozzle))
    return label if str(nozzle) in label else f"{label} [{nozzle}]"


def preset_defaults(nozzle) -> dict[str, Optional[float]]:
    """Value of every widget field before the user touches it (table value or dataclass default)."""
    base = ProcessProfile.from_nozzle(nozzle)
    return {f: getattr(base, f, None) for f in PROFILE_WIDGET_FIELDS}


def _differs(v: Optional[float], d: Optional[float]) -> bool:
    if v is None:
        return False                                    # blank widget = keep the default
    if d is None:
        return True
    return abs(float(v) - float(d)) > 1e-9 * max(1.0, abs(float(d)))


def build_profile(nozzle, values: dict[str, Optional[float]], confirmed: Sequence[str] = ()) -> ProcessProfile:
    """Profile = preset table + the values the user CHANGED.

    Changed fields (and any in `confirmed`, i.e. the user ticked "these are my values")
    are recorded in `ProcessProfile.user_supplied`; everything else keeps its preset
    provenance marker.  A blank (None) value keeps the default (used for the
    `pillar_max_diam_um` "auto = 4 × droplet" field).
    """
    defaults = preset_defaults(nozzle)
    changed = {f: float(v) for f, v in values.items() if f in defaults and _differs(v, defaults[f])}
    supplied = tuple(dict.fromkeys([*changed, *[c for c in confirmed if c in defaults]]))
    return ProcessProfile.from_nozzle(nozzle, user_supplied=supplied, **changed)


def marker_tag(note: str) -> str:
    """First `[ASSUMED…]` / `[VERIFY…]` / `[MISSING…]` tag in a preset note ('' if none)."""
    m = _MARKER_RE.search(note or "")
    return m.group(0) if m else ""


def field_provenance(profile: ProcessProfile, f: str) -> tuple[str, str]:
    """(kind, text) for the caption next to a widget.

    kind ∈ {"user", "marker", "preset"}: "marker" means a preset/default value carrying an
    [ASSUMED]/[VERIFY] tag — shown in amber.  The layer height is ALWAYS an estimate.
    """
    if f in ("layer_height_um", "critical_angle_deg") and getattr(profile, "is_measured", None) is not None \
            and profile.is_measured(f):
        # v1.6.0 (UI review UI-02): a measured preset value (300-NMC) is measured here too, confirmed or not
        short = str(profile.preset_notes.get(f, "")).split(" — src:")[0].split(" - src:")[0]
        return "preset", (f"preset — {short[:90]}" + ("…" if len(short) > 90 else "")
                          + (" (you confirmed it)" if f in profile.user_supplied else ""))
    if f in profile.user_supplied:
        if f == "layer_height_um":
            return "user", "your estimate — still labelled [ASSUMED] in every header and run sheet"
        return "user", "your value"
    if f == "growth_margin":                            # not a preset value: none unless you set one
        return "preset", ("default 0 (none) — leans are judged at the low end of a measured growth range, else at the "
                          "layer height")
    if f == "critical_angle_deg":
        return "marker", (f"[ASSUMED] default {profile.critical_angle_deg:g}° from the substrate ("
                          "≤ 1 % of the surface may sit below it) — confirm or change")
    if f == "pillar_max_diam_um" and profile.pillar_max_diam_um is None:
        return "marker", (f"[ASSUMED] auto = 4 × {'bead width' if deposit_reads_bead_width(profile) else 'arc diameter'}"
                          f" = {profile.pillar_max_diam_mm * 1000:g} µm "
                          "(compact contours above this become outline + fill)")
    if f == "line_width_um":                            # v0.4: show the preset's own note
        if getattr(profile, "line_width_um", None) is None:
            lw = getattr(profile, "line_width_mm", None)
            return "marker", ("[ASSUMED] auto = 55/30 × arc diameter" + (f" = {lw * 1000:.3g} µm" if lw else "")
                              + " (no preset value) — width of one printed trace")
        note = profile.preset_notes.get(f, "")
        if note:                                        # the whole note: what the value means and where it came from
            return ("marker" if marker_tag(note) else "preset"), f"preset {profile.line_width_um:g} µm — {note}"
        return "preset", "preset value"
    note = profile.preset_notes.get(f, "")
    tag = marker_tag(note)
    if f == "layer_height_um":
        return "marker", f"preset — {tag or '[ASSUMED]'} estimate; always labelled [ASSUMED] in outputs"
    if tag:
        return "marker", f"preset — {tag}"
    if note:
        short = note.split(" — src:")[0].split(" - src:")[0]
        return "preset", f"preset — {short[:90]}" + ("…" if len(short) > 90 else "")
    return "preset", "preset value"


def unconfirmed_critical(profile: ProcessProfile) -> list[str]:
    """Critical user inputs that still come from the preset/default (for the verdict warning)."""
    out = []
    for f in CRITICAL_USER_FIELDS:
        if f not in profile.user_supplied:
            unit = "°" if f.endswith("_deg") else " µm"
            out.append(f"{FIELD_LABELS[f]} {getattr(profile, f):g}{unit}")
    return out


def profile_key(p: ProcessProfile) -> str:
    """Stable, hashable cache key for a profile (JSON of every field)."""
    d = profile_asdict(p)
    d["user_supplied"] = list(d["user_supplied"])
    return json.dumps(d, sort_keys=True, default=str)


def profile_from_key(key: str) -> ProcessProfile:
    d = read_old_names(json.loads(key), "A stored profile")     # a key written with an earlier name: read as its field
    d["user_supplied"] = tuple(d.get("user_supplied", ()))
    known = {f.name for f in fields(ProcessProfile)}
    return ProcessProfile(**{k: v for k, v in d.items() if k in known})


# --------------------------------------------------------------------------- #
# mesh view (picklable, light) + overhang mask
# --------------------------------------------------------------------------- #
@dataclass
class MeshView:
    """What the plotly mesh figure needs — numpy only, so it survives st.cache_data."""
    vertices: np.ndarray
    faces: np.ndarray
    face_mask: Optional[np.ndarray] = None
    overhang_fraction: Optional[float] = None
    report: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _mask_from_normals(vertices: np.ndarray, faces: np.ndarray, critical_deg: float) -> np.ndarray:
    """Fallback only (pipeline gave no OverhangReport): down-facing faces with acos(n·−Z) < critical."""
    tri = vertices[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1)
    nz = np.divide(n[:, 2], ln, out=np.zeros_like(ln), where=ln > 0)
    incl = np.degrees(np.arccos(np.clip(-nz, -1.0, 1.0)))
    return (-nz > 1e-9) & (incl < critical_deg)


def _coerce_mask(obj: Any, n_faces: int) -> Optional[np.ndarray]:
    """Find a boolean per-face array inside whatever slicer.overhang returned
    (OverhangReport.face_mask in v0.2; tolerant of arrays / tuples / dicts)."""
    if obj is None:
        return None
    if isinstance(obj, np.ndarray):
        if obj.ndim == 1 and obj.shape == (n_faces,) and (obj.dtype == bool or np.issubdtype(obj.dtype, np.number)):
            return obj.astype(bool)
        return None
    if isinstance(obj, (list, tuple)):
        for item in obj:
            m = _coerce_mask(item, n_faces)
            if m is not None:
                return m
        return None
    keys = ("face_mask", "mask", "below", "overhang_faces", "faces_below", "below_critical")
    if isinstance(obj, dict):
        for key in keys:
            if key in obj:
                m = _coerce_mask(obj[key], n_faces)
                if m is not None:
                    return m
        return None
    for attr in keys:
        if hasattr(obj, attr):
            m = _coerce_mask(getattr(obj, attr), n_faces)
            if m is not None:
                return m
    return None


# --------------------------------------------------------------------------- #
# STL → pipeline → what the app shows
# --------------------------------------------------------------------------- #
@dataclass
class AppSlice:
    """Result of one slice as the app keeps it (no trimesh object inside)."""
    plan: Optional[BuildPlan]
    summary: dict = field(default_factory=dict)
    mesh: Optional[MeshView] = None
    lean_report: list = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    # v0.3: per-layer status of the FULL slice (SliceResult.layer_status / failure_ranges, or the fallback)
    layer_status: list = field(default_factory=list)
    failure_ranges: list = field(default_factory=list)
    status_source: str = ""
    status_note: Optional[str] = None
    # v0.4: the SliceResult itself, for SliceResult.explain_layer(k) / section(k) (ajslice/explain.py contract)
    result: Any = None


def run_pipeline(path: Path, profile: ProcessProfile, *, target_height_mm: Optional[float], passes: int,
                 cal_box_mm: Optional[float], name: Optional[str] = None,
                 source_name: Optional[str] = None, scale: Optional[float] = None,
                 progress=None, cancel=None, workers: Optional[int] = None,
                 square_fillets: Optional[bool] = None, fill: Optional[str] = None,
                 z_scale: Optional[float] = None, thin: Optional[str] = None,
                 order: Optional[str] = None, growth: Optional[str] = None,
                 edge: Optional[str] = None, pose: Any = None, alternate_starts: bool = False,
                 lead_in: bool = False, reference_set: bool = False) -> AppSlice:
    """`ajslice.pipeline.slice_stl` → AppSlice.  Problems land in `.errors`; the only exception that
    leaves is ``progress.Cancelled`` (the user pressed Cancel — nothing is written, nothing returned).

    v0.3: `scale` (alternative to `target_height_mm`), and the contract keywords `progress`, `cancel`,
    `workers`, passed only when the pipeline takes them (``supports_progress()``).
    v0.4.2: `square_fillets` (sidebar "Square off 3D edge fillets") — passed only when the pipeline takes it
    (None = the pipeline's default).  `alternate_starts` / `lead_in` (off by default): set on the result's plan, they
    decide where each path starts in the print order (`lisp.order`), not the slice.
    `reference_set`: the reference pillar and wall (`refset.attach`) put on the plan after the checks and before the
    summary, as the command line's export does — so the counts, the time and the flags shown include it."""
    out = AppSlice(None)
    try:
        from ..pipeline import slice_stl as pipeline_slice_stl
    except Exception as exc:                            # pragma: no cover - frozen module
        out.errors.append(f"ajslice.pipeline not importable ({exc.__class__.__name__}: {exc})")
        return out
    kw: dict[str, Any] = dict(name=name, target_height_mm=target_height_mm, passes=int(passes),
                              cal_box_mm=cal_box_mm)
    if scale is not None:
        kw["scale"] = float(scale)
    if supports_progress():
        kw.update(progress=progress, cancel=cancel, workers=workers)
    if square_fillets is not None and supports_square_fillets():
        kw["square_fillets"] = bool(square_fillets)
    if fill is not None:                               # v0.5.1: "none" = outlines only (vase mode); None = pipeline default
        kw["fill"] = str(fill)
    # v0.6: passed only when not the pipeline's default (an older pipeline / a contract stub has no such keyword)
    if z_scale is not None:                            # size-to-fit with the height scaled separately
        kw["z_scale"] = float(z_scale)
    if thin is not None and str(thin) != "widen":      # "widen" is the default; "drop" = v0.5
        kw["thin"] = str(thin)
    # v0.7: passed only when not the pipeline's default ("nearest" order, "auto" growth)
    if order is not None and str(order) != "nearest":
        kw["order"] = str(order)
    if growth is not None and str(growth) != "auto":
        kw["growth"] = str(growth)
    # v0.8: where a fill section's outline bead sits — "auto" (default, by design), "inset", "contour"
    if edge is not None and str(edge) != "auto":
        kw["edge"] = str(edge)
    if pose is not None:                               # v1.6 (D8): the app's *Turn it* (None = as loaded)
        kw["pose"] = pose
    try:
        res = pipeline_slice_stl(Path(path), profile, **kw)
    except Cancelled:
        raise
    except ValueError as exc:                           # unreadable / empty mesh, bad height (pipeline v0.2 fix)
        out.errors.append(f"cannot slice {source_name or Path(path).name}: {exc}")
        return out
    except Exception as exc:
        out.errors.append(f"slice failed: {exc.__class__.__name__}" + (f": {exc}" if str(exc) else ""))
        return out
    if source_name:                                     # uploads live under a hashed temp name
        res.plan.source_stl = source_name
    if alternate_starts:                                # the print order's starts (off: the plan as sliced)
        res.plan.alternate_starts = True
    if lead_in:
        res.plan.lead_in = True
    if reference_set:                                   # after the checks (they never judge it), before the summary
        from ..refset import attach as attach_reference_set
        try:
            attach_reference_set(res.plan)
        except Exception as exc:                        # the slice stands without it; said, never silent
            out.errors.append(f"reference set not added: {exc.__class__.__name__}: {exc}")
    try:
        out.summary = res.summary()
    except Exception as exc:
        out.errors.append(f"SliceResult.summary() failed: {exc.__class__.__name__}: {exc}")
        out.summary = minimal_summary(res.plan)
    out.plan = res.plan
    out.result = res
    out.lean_report = list(res.lean_report or [])
    out.notes = list(res.notes or [])
    mesh = res.mesh
    try:
        v = np.asarray(mesh.vertices, dtype=float)
        f = np.asarray(mesh.faces, dtype=np.int64)
        mask = _coerce_mask(res.overhang, len(f))
        mnotes = []
        if mask is None:
            mask = _mask_from_normals(v, f, profile.critical_angle_deg)
            mnotes.append("overhang colouring from face normals (the pipeline returned no face mask)")
        oh = out.summary.get("overhang") or {}
        out.mesh = MeshView(v, f, mask, oh.get("fraction_below"), dict(res.mesh_report or {}), mnotes)
    except Exception as exc:
        out.notes.append(f"mesh view unavailable: {exc}")
    stat = layer_status_for(res)
    out.layer_status, out.failure_ranges = stat["statuses"], stat["ranges"]
    out.status_source, out.status_note = stat["source"], stat["note"]
    return out


def lean_report_for(plan: BuildPlan) -> list[dict]:
    """Per-column lean rows for a plan without a SliceResult (parametric mode)."""
    p = plan.profile
    try:
        from ..slicer.overhang import column_lean_report
        return list(column_lean_report(plan.columns, p.critical_angle_deg, p.layer_height_mm, profile=p))
    except Exception:
        rows = []
        for c in plan.columns:
            leans = list(c.lean_deg) or [math.degrees(math.atan2(p.lean_dz_mm((k1 - k0) * p.layer_height_mm, "pillar"),
                                                                 math.hypot(x1 - x0, y1 - y0)))
                                         for (k0, x0, y0), (k1, x1, y1) in zip(c.centers, c.centers[1:])]
            (k0, x0, y0) = c.centers[0]
            rows.append(dict(id=c.id, k_start=k0, k_end=c.k_end, n_arcs=c.n_drops,
                             base_xy_mm=(x0, y0), min_lean_deg=min(leans) if leans else 90.0,
                             ok=not p.below_critical(min(leans) if leans else 90.0)))
        return rows


def minimal_summary(plan: BuildPlan) -> dict:
    """Same top-level keys as SliceResult.summary(), built without the pipeline (fallback)."""
    from ..rules.constraints import summarize
    p = plan.profile
    return dict(name=plan.name, source_stl=plan.source_stl, scale_note=plan.scale_note,
                profile=record_dict({k: getattr(p, k) for k in (
                    "nozzle_um", "arc_diameter_um", "layer_height_um", "min_trace_um", "critical_angle_deg",
                    "clearance_um", "leaning_clearance_um", "scan_speed_mm_s", "focus_ratio",
                    "surface_fail_fraction")}),
                provenance=p.provenance_lines(), layers=plan.n_layers, columns=len(plan.columns),
                paths=len(plan.paths), predicted_features=plan.predicted_features(),
                predicted_features_with_cal_box=plan.predicted_features(include_cal_box=True),
                dropped_subtrace=sum(L.dropped_subtrace for L in plan.layers), overhang=None,
                lean={"basis": (f"per-layer lean {p.lean_growth_text('pillar')}" if p.lean_growth_text("pillar") else
                                f"per-layer lean from the user's layer-height estimate {p.layer_height_um:g} µm "
                                "[ASSUMED]"), "n_columns": len(plan.columns), "n_below_critical": None, "worst": []},
                flag_counts=summarize(plan.flags), worst_flags=[], repairs=[], notes=[])


def plan_summary_for(plan: BuildPlan) -> tuple[dict, list[dict]]:
    """(summary, lean_report) for a parametric plan, via the same SliceResult.summary() schema."""
    lean = lean_report_for(plan)
    try:
        from ..pipeline import SliceResult
        return SliceResult(plan=plan, mesh=None, lean_report=lean, scale_note=plan.scale_note).summary(), lean
    except Exception:
        return minimal_summary(plan), lean


def mesh_extents_mm(path: Path) -> Optional[list[float]]:
    """Extents of the file as loaded (file units read as mm) — shown before slicing."""
    try:
        from ..io.stl import load_mesh
        return [float(v) for v in load_mesh(Path(path)).extents]
    except Exception:
        return None


def min_scale(path: Path, profile: ProcessProfile, survive_fraction: float = 0.95) -> dict:
    """`ajslice.slicer.scale.min_printable_scale` on the file as loaded (lazy, guarded)."""
    try:
        from ..slicer.scale import min_printable_scale  # type: ignore[import-not-found]
    except Exception as exc:
        return dict(available=False, error=f"ajslice.slicer.scale not available ({exc.__class__.__name__}) — "
                                           "arrives with the v0.2 slicer merge")
    try:
        from ..io.stl import load_mesh
        rep = min_printable_scale(load_mesh(Path(path)), profile, survive_fraction=survive_fraction)
    except Exception as exc:
        return dict(available=True, error=f"min_printable_scale failed: {exc.__class__.__name__}: {exc}")
    return dict(available=True, error=None, scale=getattr(rep, "scale", None),
                height_um=(rep.height_mm * 1000.0) if getattr(rep, "height_mm", None) else None,
                survive_fraction=getattr(rep, "survive_fraction", survive_fraction),
                curve=[list(map(float, c)) for c in (getattr(rep, "curve", None) or [])],
                notes=list(getattr(rep, "notes", None) or []))


# --------------------------------------------------------------------------- #
# verdict / warnings / lean — display tables (µm)
# --------------------------------------------------------------------------- #
def overhang_verdict(summary: dict) -> Optional[dict]:
    """Severity of the mesh overhang vs the 1 % rule.

    FAIL when the area fraction below critical > fail_fraction, WARN when > 0 but ≤ it,
    OK when 0 — the same thresholds as the pipeline's OVERHANG flag (COMMON.md)."""
    oh = summary.get("overhang")
    if not oh:
        return None
    frac = float(oh.get("fraction_below", 0.0))
    lim = float(oh.get("fail_fraction", 0.01))
    crit = float(oh.get("critical_deg", summary.get("profile", {}).get("critical_angle_deg", float("nan"))))
    sev = "fail" if frac > lim else ("warn" if frac > 0 else "ok")
    word = {"fail": "exceeds", "warn": "within", "ok": "within"}[sev]
    text = (f"{frac:.2%} of the surface area is below {crit:g}° from the substrate — {word} the "
            f"{lim:.0%} limit")
    worst = oh.get("worst_angle_deg")                   # the SMALLEST inclination: 0° = flat, facing down
    if worst is not None and frac > 0:
        text += f"; flattest unsupported face: {float(worst):.1f}° from the substrate"
    return dict(severity=sev, fraction=frac, limit=lim, critical_deg=crit, text=text)


def dedupe_lines(lines: Sequence[Any], exclude: Sequence[Any] = ()) -> list[str]:
    """Non-empty lines in first-seen order, each once (the pipeline's notes reach the app twice:
    ``SliceResult.notes`` and ``summary()["notes"]``), minus anything in `exclude`."""
    skip = {str(x) for x in exclude if x}
    out: list[str] = []
    for ln in lines:
        s = str(ln).strip() if ln is not None else ""
        if s and s not in skip and s not in out:
            out.append(s)
    return out


def _count(v: Any) -> Optional[int]:
    """An int, a {'count'|'n': int} dict or a list → its count; None when absent."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, float) and math.isfinite(v):
        return int(v)
    if isinstance(v, dict):
        for key in ("count", "n", "total"):
            if key in v:
                return _count(v[key])
        return None
    if isinstance(v, (list, tuple)):
        return len(v)
    return None


def subtrace_info(summary: dict) -> dict[str, Any]:
    """What the verdict shows about the minimum-trace rule (fact 8).

    ``dropped`` = contours narrower than the min trace, dropped and counted (``dropped_subtrace``);
    ``area_fraction`` = their share of the sliced contour area (``subtrace_area_fraction``, None
    when the pipeline did not report it); ``closed_holes`` = holes narrower than the min trace that
    are printed over instead of becoming their own polyline (``closed_subtrace_holes``, added by the
    slicer in the v0.2 fix round — None while absent, read defensively)."""
    frac = summary.get("subtrace_area_fraction")
    try:
        frac = None if frac is None else float(frac)
    except (TypeError, ValueError):
        frac = None
    return dict(dropped=_count(summary.get("dropped_subtrace")) or 0, area_fraction=frac,
                closed_holes=_count(summary.get("closed_subtrace_holes")))


def default_category(plan: BuildPlan) -> str:
    """Library category offered by default: sliced STL → sliced; pillar plan → pillars; wavy / wall
    paths → walls; anything else (pads) → pads."""
    if plan.source_stl:
        return "sliced"
    if plan.columns:
        return "pillars"
    if any(getattr(p, "kind", "") == "wall" for p in plan.paths):
        return "walls"
    return "pads"


def compact_note(summary: dict, profile: Optional[ProcessProfile] = None) -> Optional[str]:
    """Note about compact contours larger than the pillar limit (summary key added by the slicer
    in v0.2; read defensively), plus any pipeline note that mentions --pillar-max."""
    # The pipeline's own note is the most specific (Ø range, suggested --pillar-max): when there is one it
    # is shown alone (once), with the app's widget named; otherwise the count gets a generic sentence.
    pipe = dedupe_lines(n for n in (summary.get("notes", []) or [])
                        if "pillar-max" in str(n) or "pillar_max" in str(n) or "pillar max" in str(n))
    if pipe:
        return " ".join(p if p.endswith((".", "!", "?")) else p + "." for p in pipe) + \
            " In the app: sidebar → Advanced → Pillar max diameter."
    parts: list[str] = []
    v = summary.get("compact_over_pillar_max")
    if isinstance(v, dict):
        n = v.get("count", v.get("n"))
        msg = v.get("note") or v.get("message")
        if n:
            parts.append(f"{n} compact contour(s) exceed the pillar max diameter" + (f": {msg}" if msg else "."))
        elif msg:
            parts.append(str(msg))
    elif isinstance(v, (int, float)) and not isinstance(v, bool) and v:
        lim = f" ({profile.pillar_max_diam_mm * 1000:g} µm)" if profile is not None else ""
        parts.append(f"{int(v)} compact contour(s) exceed the pillar max diameter{lim} and were sliced as "
                     "outline + fill — raise 'Pillar max diameter' (advanced) if they are meant as pillars.")
    elif isinstance(v, str) and v:
        parts.append(v)
    return " ".join(parts) or None


# Keys of SliceResult.summary() frozen in COMMON.md; anything else (added by the slicer in v0.2,
# e.g. compact_over_pillar_max, strut widths, support checks) is shown generically by the app.
FROZEN_SUMMARY_KEYS: tuple[str, ...] = (
    "name", "source_stl", "scale_note", "profile", "provenance", "layers", "columns", "paths",
    "predicted_features", "predicted_features_with_cal_box", "dropped_subtrace", "overhang", "lean",
    "flag_counts", "worst_flags", "repairs", "notes")


def extra_summary(summary: dict) -> dict:
    """Summary keys beyond the frozen schema (rendered as-is so new slicer reports are never hidden)."""
    return {k: v for k, v in summary.items() if k not in FROZEN_SUMMARY_KEYS and k not in ("files", "bands")}


def subtrace_ratio(plan: BuildPlan) -> Optional[float]:
    """Dropped sub-trace contours / all contours seen (None when the plan has no slice layers)."""
    if not plan.layers:
        return None
    dropped = sum(L.dropped_subtrace for L in plan.layers)
    kept = sum(len(L.polygons) for L in plan.layers)
    return dropped / (dropped + kept) if (dropped + kept) else 0.0


_SEV_ORDER = {Severity.FAIL: 0, Severity.WARN: 1, Severity.INFO: 2}


def _sev(f: Flag) -> Severity:
    return f.severity if isinstance(f.severity, Severity) else Severity(str(f.severity).lower())


def flag_ids(f: Flag) -> list[str]:
    ids = list(getattr(f, "feature_ids", ()) or ())
    if not ids and f.feature_id:
        ids = [f.feature_id]
    return ids


def flags_table(flags: Sequence[Flag], severities: Optional[set[str]] = None,
                codes: Optional[set[str]] = None) -> list[dict[str, Any]]:
    """Every flag, any code (ANGLE, OVERHANG, CONVERGE, …), FAIL → WARN → INFO; xy in µm."""
    rows = []
    for f in sorted(flags, key=lambda f: (_SEV_ORDER[_sev(f)], f.code, f.k if f.k is not None else -1)):
        s = _sev(f).value
        if severities is not None and s not in severities:
            continue
        if codes is not None and f.code not in codes:
            continue
        msg = f.message
        if f.k is not None:                             # v0.4.2: "k=12: …" → "…" (the table has its own k column)
            msg = re.sub(rf"^k={int(f.k)}:\s*", "", str(msg), count=1)
        rows.append(dict(severity=s.upper(), code=f.code, k=f.k,
                         x_um=round(f.xy_mm[0] * 1000.0, 1) if f.xy_mm is not None else None,
                         y_um=round(f.xy_mm[1] * 1000.0, 1) if f.xy_mm is not None else None,
                         features=", ".join(flag_ids(f)), message=msg))
    return rows


def flag_code_counts(flags: Sequence[Flag]) -> list[dict[str, Any]]:
    """[{severity, code, count}] sorted FAIL → WARN → INFO, then by count."""
    counts: dict[tuple[Severity, str], int] = {}
    for f in flags:
        key = (_sev(f), f.code)
        counts[key] = counts.get(key, 0) + 1
    return [dict(severity=s.value, code=c, count=n)
            for (s, c), n in sorted(counts.items(), key=lambda kv: (_SEV_ORDER[kv[0][0]], -kv[1], kv[0][1]))]


def _num(v: Any, nd: int = 2) -> Any:
    if isinstance(v, (float, np.floating)):
        return (round(float(v), nd) + 0.0) if math.isfinite(float(v)) else None     # +0.0: no '-0.0'
    if isinstance(v, np.integer):
        return int(v)
    return v


def lean_table(rows: Sequence[dict], critical_deg: Optional[float] = None) -> list[dict[str, Any]]:
    """Per-column lean rows → display rows in µm (generic: any `*_mm` key becomes `*_um`,
    any `*_xy_mm` pair becomes `*_x_um` / `*_y_um`), sorted by min lean (worst first)."""
    out = []
    for r in rows:
        d: dict[str, Any] = {}
        for k, v in r.items():
            if k.endswith("_xy_mm") and isinstance(v, (list, tuple)) and len(v) == 2:
                stem = k[: -len("_xy_mm")]
                d[f"{stem}_x_um"] = _num(float(v[0]) * 1000.0, 1)
                d[f"{stem}_y_um"] = _num(float(v[1]) * 1000.0, 1)
            elif k.endswith("_xy_um") and isinstance(v, (list, tuple)) and len(v) == 2:
                stem = k[: -len("_xy_um")]
                d[f"{stem}_x_um"] = _num(float(v[0]), 1)
                d[f"{stem}_y_um"] = _num(float(v[1]), 1)
            elif k.endswith("_mm") and isinstance(v, (int, float, np.number)) and not isinstance(v, bool):
                d[k[: -len("_mm")] + "_um"] = _num(float(v) * 1000.0, 1)
            elif isinstance(v, (list, tuple, dict)):
                d[k] = json.dumps(v, default=str)
            else:
                d[k] = _num(v)
        if critical_deg is not None and "min_lean_deg" in r:
            d["below_critical"] = bool(float(r["min_lean_deg"]) < critical_deg - ANGLE_EPS_DEG)
        out.append(d)
    out.sort(key=lambda d: d.get("min_lean_deg") if isinstance(d.get("min_lean_deg"), (int, float)) else 90.0)
    return out


def plan_metrics(plan: BuildPlan) -> dict[str, Any]:
    p = plan.profile
    return dict(layers=plan.n_layers, columns=len(plan.columns), paths=len(plan.paths),
                predicted_features=plan.predicted_features(), worst=plan.worst_flag().value.upper(),
                height_um=plan.n_layers * p.layer_height_um,
                n_fail=sum(1 for f in plan.flags if _sev(f) == Severity.FAIL),
                n_warn=sum(1 for f in plan.flags if _sev(f) == Severity.WARN))


# --------------------------------------------------------------------------- #
# serialisation
# --------------------------------------------------------------------------- #
def _flag_dict(f: Flag) -> dict[str, Any]:
    return dict(severity=_sev(f).value, code=f.code, message=f.message, k=f.k,
                xy_mm=list(f.xy_mm) if f.xy_mm is not None else None, feature_id=f.feature_id,
                feature_ids=list(getattr(f, "feature_ids", ()) or ()))


def plan_to_json(plan: BuildPlan, include_geometry: bool = True) -> str:
    """Full plan as JSON (columns, paths, flags; slice polygons summarised)."""
    from ..library.repo import plan_summary
    prof = record_dict(profile_asdict(plan.profile))
    prof["user_supplied"] = list(prof["user_supplied"])
    doc: dict[str, Any] = dict(schema="ajslice.plan/1", summary=plan_summary(plan), profile=prof,
                               provenance=plan.profile.provenance_lines(), passes=plan.passes,
                               cal_box_mm=plan.cal_box_mm, source_stl=plan.source_stl, scale_note=plan.scale_note,
                               extra_header=list(plan.extra_header),
                               order=getattr(plan, "order", "rows"), growth=getattr(plan, "growth", None),
                               **({"alternate_starts": True} if getattr(plan, "alternate_starts", False) else {}),
                               **({"lead_in": True} if getattr(plan, "lead_in", False) else {}),
                               layers=[dict(k=L.k, z_mm=L.z_mm, n_polygons=len(L.polygons),
                                            dropped_subtrace=L.dropped_subtrace) for L in plan.layers])
    if include_geometry:
        doc["columns"] = [dict(id=c.id, radius_mm=c.radius_mm, base_xy=list(c.base_xy), layer_name=c.layer_name,
                               min_lean_deg=c.min_lean_deg, flags=list(c.flags),
                               centers=[[k, round(x, 6), round(y, 6)] for (k, x, y) in c.centers],
                               extra_drops={str(k): int(v) for k, v in sorted(c.extra_drops.items())},
                               # v1.6: a drop size per layer, only on a column that has one
                               **({"radii": {str(k): float(v) for k, v in sorted(c.radii.items())}}
                                  if getattr(c, "radii", None) else {}))
                          for c in plan.columns]
        doc["paths"] = [dict(id=p.id, k=p.k, kind=p.kind, closed=p.closed, layer_name=p.layer_name,
                             repeat=int(getattr(p, "repeat", 0) or 0),
                             vertices=[[round(x, 6), round(y, 6)] for (x, y) in p.vertices],
                             bulges=[round(b, 6) for b in p.bulges]) for p in plan.paths]
    doc["flags"] = [_flag_dict(f) for f in plan.flags]
    return json.dumps(doc, indent=1, default=str)


def summary_json(summary: dict, files: Sequence[str], bands: Optional[list[dict]] = None) -> bytes:
    """`<name>_summary.json` as the CLI writes it: SliceResult.summary() + "files" (+ "bands")."""
    doc = dict(summary)
    doc["files"] = list(files)
    if bands is not None:
        doc["bands"] = bands
    return json.dumps(doc, indent=2, default=str, ensure_ascii=False).encode("utf-8")


def cli_summary(plan: BuildPlan, summary: dict, files: Sequence[str] = (), bands=None, band_results=None,
                estimate: Optional[dict] = None) -> dict:
    """`<name>_summary.json` exactly as the CLI builds it — `cli.build_summary`: the summary + "files" + the lab
    route, the CALIB_BOX line, the "(ours)" note, the drawn arc radii and their rule; with bands (`lisp.bands` specs
    + their emit results) the band rows, checklist, new-drawing note and run-sheet name; + "estimate" (the pre-slice
    estimate) when given.  v0.8 fix round: the app, the band zip and the library write the CLI's file,
    not a subset of it."""
    from ..cli import build_summary
    d = build_summary(plan, None, bands or None, band_results, [str(f) for f in files], base=dict(summary or {}))
    if estimate:
        d["estimate"] = estimate
    return d


def cli_summary_json(plan: BuildPlan, summary: dict, files: Sequence[str] = (), bands=None, band_results=None,
                     estimate: Optional[dict] = None) -> bytes:
    """:func:`cli_summary` as the bytes the CLI writes (indent 2, UTF-8)."""
    return json.dumps(cli_summary(plan, summary, files, bands, band_results, estimate), indent=2, default=str,
                      ensure_ascii=False).encode("utf-8")


# --------------------------------------------------------------------------- #
# band checklist (one wording, owned by ajslice.lisp)
# --------------------------------------------------------------------------- #
def band_checklist(name: Optional[str] = None, n_bands: Optional[int] = None) -> tuple[str, str]:
    """(checklist text, where it came from).

    Looks for the single checklist constant in ``ajslice.lisp.bands`` /
    ``ajslice.lisp.emit`` / ``ajslice.lisp`` (any of a few likely names, any str that
    mentions APPLOAD and VMTools); falls back to the confirmed wording.  ``<name>`` (and a
    ``{name}`` field) are filled with the plan name when given; "B1 → Bn" becomes
    "B1 → B<n_bands>" when the band count is given (as the run sheet prints it).
    """
    text, src = FALLBACK_BAND_CHECKLIST, ("ajslice.services.helpers fallback copy of the confirmed wording "
                                          "(the shared constant was not found)")
    for modname in ("bands", "emit", ""):
        try:
            import importlib
            mod = importlib.import_module("ajslice.lisp" + (f".{modname}" if modname else ""))
        except Exception:
            continue
        hit = None
        for attr in _CHECKLIST_NAMES:
            v = getattr(mod, attr, None)
            if isinstance(v, str) and "APPLOAD" in v and "VMTools" in v:
                hit = attr
                break
        if hit:
            text, src = getattr(mod, hit), f"{mod.__name__}.{hit}"
            break
    if n_bands is not None:
        text = text.replace("B1 → Bn", f"B1 → B{int(n_bands)}", 1)
    if name:
        text = text.replace("<name>", name)
        if "{name}" in text:
            try:
                text = text.format(name=name)
            except (KeyError, IndexError, ValueError):
                text = text.replace("{name}", name)
    return text, src


def new_drawing_note() -> tuple[str, str]:
    """(note, where it came from): "load each band file into a NEW, empty drawing".

    Adds this line to every band header and the run sheet in the v0.2 fix round (B6); its
    constant name is not frozen, so any upper-case ``str`` constant in ``ajslice.lisp.emit`` /
    ``.bands`` / ``ajslice.lisp`` that contains "new, empty drawing" is used.  Fallback: the
    brief's wording (``FALLBACK_NEW_DRAWING_NOTE``)."""
    import importlib
    for modname in ("ajslice.lisp.emit", "ajslice.lisp.bands", "ajslice.lisp"):
        try:
            mod = importlib.import_module(modname)
        except Exception:
            continue
        for attr in sorted(vars(mod)):
            v = getattr(mod, attr, None)
            if attr.isupper() and isinstance(v, str) and "new, empty drawing" in v.lower():
                return v, f"{modname}.{attr}"
    return FALLBACK_NEW_DRAWING_NOTE, "ajslice.services.helpers fallback (fix-round brief B6 wording)"


# --------------------------------------------------------------------------- #
# exports (all in memory; emitters write to a TemporaryDirectory)
# --------------------------------------------------------------------------- #
@dataclass
class ExportBundle:
    lsp: Optional[bytes] = None
    lsp_name: str = ""
    dxf: Optional[bytes] = None
    dxf_name: str = ""
    plan_json: bytes = b""
    plan_json_name: str = ""
    summary_json: bytes = b""
    summary_json_name: str = ""
    errors: list[str] = field(default_factory=list)
    predicted_features: Optional[int] = None


def build_exports(plan: BuildPlan, summary: dict) -> ExportBundle:
    """Whole-plan .lsp, optional .dxf (archive only), plan.json and summary.json."""
    b = ExportBundle(plan_json=plan_to_json(plan).encode("utf-8"), plan_json_name=f"{plan.name}_plan.json",
                     summary_json_name=f"{plan.name}_summary.json")
    with tempfile.TemporaryDirectory(prefix="ajslice_export_") as td:
        try:
            from ..lisp.emit import emit_lisp
            res = emit_lisp(plan, td, slice_report=summary or None)
            p = Path(getattr(res, "path", res))
            b.lsp, b.lsp_name = p.read_bytes(), p.name
            b.predicted_features = getattr(res, "predicted_features", None)
        except Exception as exc:
            b.errors.append(f"emit_lisp: {exc.__class__.__name__}: {exc}")
        try:
            from ..lisp.dxf import emit_dxf
            p = Path(emit_dxf(plan, td))
            b.dxf, b.dxf_name = p.read_bytes(), p.name
        except Exception as exc:
            b.errors.append(f"DXF archive export unavailable ({exc.__class__.__name__}: {exc})")
    files = [n for n in (b.lsp_name, b.dxf_name, b.plan_json_name, b.summary_json_name) if n]
    b.summary_json = cli_summary_json(plan, summary, files)
    return b


@dataclass
class BandBundle:
    zip_bytes: Optional[bytes] = None
    zip_name: str = ""
    rows: list[dict] = field(default_factory=list)
    runsheet: str = ""
    errors: list[str] = field(default_factory=list)


def _band_dict(b, predicted: Optional[int]) -> dict:
    d = record_dict(asdict(b))
    d["label"] = getattr(b, "label", f"B{b.index}")
    d["predicted_features"] = predicted
    return d


def build_bands(plan: BuildPlan, summary: dict, n_bands: int, speeds_text: str = "", droplets_text: str = "",
                z_raise: bool = True, with_dxf: bool = False) -> BandBundle:
    """Zip (in memory) of <name>_B1..Bn.lsp + run sheet + summary.json (+ per-band DXF archive)."""
    out = BandBundle(zip_name=f"{plan.name}_bands.zip")
    try:
        from ..lisp.bands import emit_bands, make_bands
    except Exception as exc:
        out.errors.append(f"ajslice.lisp.bands not available ({exc.__class__.__name__}: {exc})")
        return out
    try:
        speeds = parse_float_list(speeds_text, n_bands, plan.profile.scan_speed_mm_s, "speeds")
        droplets = parse_float_list(droplets_text, n_bands, plan.profile.arc_diameter_um, "droplets")
        bands = make_bands(plan, n_bands=n_bands, speeds=speeds, droplets_um=droplets, z_raise=z_raise)
    except Exception as exc:
        out.errors.append(f"make_bands: {exc}")
        return out
    ref_csv = None
    if getattr(plan, "reference_set", None) is not None:     # one reference set per band file, as the command line
        import copy                                          # places it (a copy: the plan on screen keeps its own)
        from ..refset import attach, sheet_csv, sheet_rows
        plan = copy.copy(plan)
        attach(plan, bands=bands)
        ref_csv = (f"{plan.name}_reference.csv", sheet_csv(sheet_rows(plan, bands)))
    buf = io.BytesIO()
    with tempfile.TemporaryDirectory(prefix="ajslice_bands_") as td, \
            zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        try:
            result = emit_bands(plan, td, bands, slice_report=summary or None)
        except Exception as exc:
            out.errors.append(f"emit_bands: {exc.__class__.__name__}: {exc}")
            return out
        results = list(result)
        names: list[str] = []
        band_dicts = []
        for b, r in zip(bands, results):
            p = Path(getattr(r, "path", r))
            zf.write(p, p.name)
            names.append(p.name)
            pred = getattr(r, "predicted_features", None)
            if pred is None:
                pred = plan.predicted_features(b.k_start, b.k_end)
            band_dicts.append(_band_dict(b, pred))
            out.rows.append(dict(band=b.index, file=p.name, k=f"{b.k_start}–{b.k_end - 1}",
                                 arc_diameter_um=b.arc_diameter_um, speed_mm_s=b.scan_speed_mm_s,
                                 z_raise_um=b.z_raise_um, predicted_features=pred))
        rs = getattr(result, "runsheet_path", None)
        if rs and Path(rs).is_file():
            zf.write(rs, Path(rs).name)
            names.append(Path(rs).name)
            out.runsheet = Path(rs).read_text(encoding="utf-8")
        else:
            out.runsheet = str(getattr(result, "runsheet", "") or "")
        if with_dxf:
            try:
                from ..lisp.dxf import emit_dxf
                for b in bands:
                    p = Path(emit_dxf(plan, td, name=f"{plan.name}_B{b.index}", band=b))
                    zf.write(p, p.name)
                    names.append(p.name)
            except Exception as exc:
                out.errors.append(f"per-band DXF archive skipped ({exc.__class__.__name__}: {exc})")
        pj = f"{plan.name}_plan.json"
        sj = f"{plan.name}_summary.json"
        zf.writestr(pj, plan_to_json(plan))
        if ref_csv is not None:                              # the bands' reference sheet beside them
            zf.writestr(ref_csv[0], ref_csv[1])
        zf.writestr(sj, cli_summary_json(plan, summary, names + [pj] + ([ref_csv[0]] if ref_csv else []) + [sj],
                                         bands, results))
    out.zip_bytes = buf.getvalue()
    return out


def save_to_library(plan: BuildPlan, summary: dict, root: Path, category: str, name: str, notes: str,
                    preview_png: Optional[bytes]) -> tuple[Optional[Path], list[str]]:
    """Emit whole .lsp (+ DXF archive) + plan.json + summary.json into a temp dir and add
    them as the next frozen version root/<category>/<name>/vNN/."""
    from ..library.repo import StructureLibrary
    errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="ajslice_lib_") as td:
        files: list[Path] = []
        try:
            from ..lisp.emit import emit_lisp
            files.append(Path(getattr(emit_lisp(plan, td, name=name), "path")))
        except Exception as exc:
            errors.append(f"emit_lisp: {exc.__class__.__name__}: {exc}")
        try:
            from ..lisp.dxf import emit_dxf
            files.append(Path(emit_dxf(plan, td, name=name)))
        except Exception as exc:
            errors.append(f"DXF archive skipped ({exc.__class__.__name__})")
        pj = Path(td) / f"{name}_plan.json"
        pj.write_text(plan_to_json(plan), encoding="utf-8")
        files.append(pj)
        sj = Path(td) / f"{name}_summary.json"
        sj.write_bytes(cli_summary_json(plan, summary, [f.name for f in files] + [sj.name]))
        files.append(sj)
        try:
            vdir = StructureLibrary(root).add(plan, files, category, name, notes=notes, preview_png=preview_png,
                                              summary=summary)
        except Exception as exc:
            return None, errors + [f"library add failed: {exc}"]
    return vdir, errors


def angle_list_to_dx(angles: list[float], layer_height_mm: float) -> list[float]:
    """Lean angles (deg from substrate) → per-layer drift in mm."""
    return [0.0 if a >= 89.999 else layer_height_mm / math.tan(math.radians(a)) for a in angles]


# --------------------------------------------------------------------------- #
# v0.3 — the progress / estimate / scale / layer-status contract (ajslice.progress)
# --------------------------------------------------------------------------- #
# Implements estimate_slice, suggest_scale, the progress / cancel / workers keywords and
# SliceResult.layer_status() / failure_ranges() in ajslice.pipeline.  Every call below looks the function
# up at call time (so a merged pipeline is used as soon as it is there, and tests can stub it) and falls
# back to a plain computation from what v0.2 already has, labelled with its source.
def pipeline_fn(name: str):
    """`ajslice.pipeline.<name>` or None (looked up at call time)."""
    try:
        from .. import pipeline as _pipe
    except Exception:                                   # pragma: no cover - frozen module
        return None
    return getattr(_pipe, name, None)


def _accepts(fn, kw: str) -> bool:
    try:
        return kw in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def supports_progress() -> bool:
    """True when the pipeline takes the v0.3 keywords (progress=, cancel=, workers=)."""
    s_stl, s_obj = pipeline_fn("slice_stl"), pipeline_fn("slice_mesh_obj")
    if s_stl is not None and _accepts(s_stl, "progress"):
        return True
    if s_stl is None or s_obj is None:
        return False
    try:
        var_kw = any(p.kind == p.VAR_KEYWORD for p in inspect.signature(s_stl).parameters.values())
    except (TypeError, ValueError):
        var_kw = False
    return var_kw and _accepts(s_obj, "progress")


def supports_square_fillets() -> bool:
    """True when the pipeline takes v0.4.2's ``square_fillets=`` (slice_mesh_obj; slice_stl passes it on)."""
    s_obj = pipeline_fn("slice_mesh_obj")
    return s_obj is not None and _accepts(s_obj, "square_fillets")


def auto_workers() -> int:
    """What ``workers=None`` means in the contract: min(4, cpu_count − 1), at least 1."""
    return max(1, min(4, (os.cpu_count() or 1) - 1))


def n_layers_for(height_mm: Optional[float], layer_height_mm: float) -> Optional[int]:
    """Layers the slicer makes for a build height (slicer.slice.layer_heights: ⌊H/dz + 1e-6⌋)."""
    if height_mm is None or not layer_height_mm or layer_height_mm <= 0:
        return None
    try:
        from ..slicer.slice import layer_heights
        return int(len(layer_heights(0.0, float(height_mm), float(layer_height_mm))))
    except Exception:                                   # pragma: no cover - slicer is P's, guarded
        return int(math.floor(float(height_mm) / float(layer_height_mm) + 1e-6))


def size_from(z_extent_mm: float, target_height_mm: Optional[float], scale: Optional[float]
              ) -> tuple[float, float]:
    """(scale, build height mm) for a target height OR a scale OR neither (= as loaded)."""
    z = float(z_extent_mm)
    if target_height_mm is not None:
        return (float(target_height_mm) / z if z > 0 else 1.0), float(target_height_mm)
    s = 1.0 if scale is None else float(scale)
    return s, s * z


def needs_confirmation(est: Any) -> bool:
    """The ask-first rule: > LAYER_CONFIRM layers or an estimate > SECONDS_CONFIRM s.
    Applied to whatever the estimate says, so a missing flag in an estimate never skips the question."""
    if est is None:
        return False
    g = (lambda k, d=None: est.get(k, d)) if isinstance(est, dict) else (lambda k, d=None: getattr(est, k, d))
    n = g("n_layers") or 0
    secs = g("est_seconds")
    return bool(g("needs_confirmation", False) or n > LAYER_CONFIRM
                or (secs is not None and float(secs) > SECONDS_CONFIRM))


def estimate_for(mesh, profile: ProcessProfile, *, target_height_mm: Optional[float] = None,
                 scale: Optional[float] = None, workers: Optional[int] = None,
                 sample: int = 20, z_scale: Optional[float] = None, thin: Optional[str] = None,
                 progress=None) -> dict:
    """`pipeline.estimate_slice` → a plain dict (``asdict(SliceEstimate)`` + ``source`` + ``error``).

    Fallback when the function is missing or fails: the layer count from the mesh extents and the size
    (ours, exact for the slicer's layer rule), no timing (``est_seconds`` None)."""
    fn = pipeline_fn("estimate_slice")
    note = None
    if fn is not None:
        try:
            extra = {}                                  # v0.6 keywords only when not the default (see run_pipeline)
            if z_scale is not None:
                extra["z_scale"] = float(z_scale)
            if thin is not None and str(thin) != "widen":
                extra["thin"] = str(thin)
            if progress is not None:                    # v1.3: only when the pipeline takes it
                import inspect
                try:
                    if "progress" in inspect.signature(fn).parameters:
                        extra["progress"] = progress
                except (TypeError, ValueError):
                    pass
            est = fn(mesh, profile, target_height_mm=target_height_mm, scale=scale, sample_layers=int(sample),
                     workers=workers, **extra)
            d = asdict(est) if is_dataclass(est) else dict(vars(est))
            d.update(source="ajslice.pipeline.estimate_slice", error=None)
            d["needs_confirmation"] = needs_confirmation(d)
            return d
        except ValueError as exc:                       # bad input (height / scale <= 0): say so, no slice
            return dict(n_layers=0, height_mm=0.0, scale=0.0, est_seconds=None, sample_layers=0,
                        seconds_per_layer=None, workers=1, needs_confirmation=False, notes=[],
                        source="ajslice.pipeline.estimate_slice", error=str(exc))
        except Exception as exc:
            note = f"estimate_slice failed ({exc.__class__.__name__}: {exc}) — layer count only"
    try:
        z = float(mesh.extents[2])
        s, h = size_from(z, target_height_mm, scale)
        if z_scale is not None:
            h = z * float(z_scale)
    except Exception as exc:
        return dict(n_layers=0, height_mm=0.0, scale=0.0, est_seconds=None, sample_layers=0,
                    seconds_per_layer=None, workers=1, needs_confirmation=False, notes=[],
                    source="fallback", error=f"cannot size the mesh: {exc}")
    n = n_layers_for(h, profile.layer_height_mm) or 0
    d = asdict(SliceEstimate(n_layers=n, height_mm=h, scale=s, est_seconds=None, sample_layers=0,
                             workers=1 if workers is None else int(workers),
                             needs_confirmation=n > LAYER_CONFIRM,
                             notes=[note or "layer count from the mesh extents and the size (ours); no time "
                                            "estimate — ajslice.pipeline.estimate_slice is not in this build"]))
    d.update(source="fallback: mesh extents (no timing)", error=None)
    return d


def _min_scale_fields(rep: Any, profile: ProcessProfile) -> dict:
    """The minimum printable scale of a ``slicer.scale.ScaleReport`` (v0.4.2, U1 / U2): ``min_scale`` (the
    reported scale = threshold × 1.005), ``min_threshold`` (the exact step s*), ``min_height_mm``, ``curve`` =
    [(scale, surviving area fraction), …] (non-decreasing; the area at least the min trace thick) and the min trace
    it was computed for.  All None / [] when there is no report (a stub, an old pipeline)."""
    if rep is None:
        return dict(min_scale=None, min_threshold=None, min_height_mm=None, curve=[],
                    curve_min_trace_um=float(profile.min_trace_um))
    curve = []
    for c in (getattr(rep, "curve", None) or []):
        try:
            curve.append((float(c[0]), float(c[1])))
        except (TypeError, ValueError, IndexError):
            continue
    s = getattr(rep, "scale", None)
    thr = getattr(rep, "threshold_scale", None)
    h = getattr(rep, "height_mm", None)
    return dict(min_scale=None if s is None else float(s), min_threshold=None if thr is None else float(thr),
                min_height_mm=None if h is None else float(h), curve=sorted(curve),
                curve_min_trace_um=float(getattr(rep, "min_trace_um", 0.0) or profile.min_trace_um))


def suggest_for(mesh, profile: ProcessProfile, survive_fraction: float = 0.95) -> dict:
    """`pipeline.suggest_scale` (the default suggestion IS the minimum-printable-scale
    tool) → plain dict (scale, height_mm, n_layers, method, survive_fraction, notes, source, error).
    Fallback: ``slicer.scale.min_printable_scale`` directly, the same tool the pipeline wraps.
    v0.4.2: + the minimum printable scale and its curve (:func:`_min_scale_fields`) — the suggestion can be larger
    (the layer floor — one layer since v1.3, was 50) or ×1 (a model that already prints), the minimum is what the size
    warning compares with.
    Remembered in this process (`PREVIEW_MEMO_MAX` results, `clear_preview_memo`; `pipeline.suggest_scale` is a pure
    function of mesh, profile and survive fraction): keyed by the mesh's content, every profile value, the survive
    fraction and the code it calls; only a clean answer of the pipeline's own `suggest_scale` is stored."""
    key = _sug_memo_key(mesh, profile, survive_fraction)
    hit = _memo_get(_SUG_MEMO, key)
    if hit is not None:
        return copy.deepcopy(hit)
    d = _suggest_for(mesh, profile, survive_fraction)
    if (key is not None and d.get("error") is None and d.get("source") == "ajslice.pipeline.suggest_scale"
            and _sug_memo_key(mesh, profile, survive_fraction) == key):
        _memo_put(_SUG_MEMO, key, copy.deepcopy(d))
    return d


def _sug_memo_key(mesh, profile, survive_fraction) -> Optional[tuple]:
    """Everything `pipeline.suggest_scale` reads: the mesh's content, every profile value (`profile_key`), the survive
    fraction, the functions it calls and the pipeline's constants of the rule. None (computed every time) for a
    replaced (patched) `suggest_scale` or a profile that cannot be keyed."""
    fn = pipeline_fn("suggest_scale")
    if fn is None or getattr(fn, "__module__", None) != "ajslice.pipeline" or getattr(fn, "__name__", "") != \
            "suggest_scale":
        return None
    try:
        from .. import pipeline as _pipe
        from ..io import stl as _stl
        from ..slicer import scale as _scale, slice as _slice
        code = (fn, _scale.min_printable_scale, _stl.repair_if_needed, _slice.layer_heights, _pipe.estimate_print_time,
                _pipe.z_tol_layers, _pipe.MIN_SUGGEST_LAYERS, _pipe.MAX_SUGGEST_PRINT_H, _pipe.LAYER_CONFIRM)
        pk = profile_key(profile)
        sf = float(survive_fraction)
    except Exception:
        return None
    dig = _mesh_digest(mesh)
    if dig is None:
        return None
    return (dig, pk, sf, code)


def _suggest_for(mesh, profile: ProcessProfile, survive_fraction: float) -> dict:
    keys = ("scale", "height_mm", "n_layers", "method", "survive_fraction", "notes")
    fn = pipeline_fn("suggest_scale")
    note = None
    if fn is not None:
        try:
            sg = fn(mesh, profile, survive_fraction=float(survive_fraction))
            d = {k: getattr(sg, k, None) for k in keys}
            d["notes"] = list(d["notes"] or [])
            d.update(_min_scale_fields(getattr(sg, "report", None), profile))
            d.update(source="ajslice.pipeline.suggest_scale", error=None)
            return d
        except Exception as exc:
            note = f"suggest_scale failed ({exc.__class__.__name__}: {exc}); min_printable_scale used directly"
    try:
        from ..slicer.scale import min_printable_scale
        rep = min_printable_scale(mesh, profile, survive_fraction=float(survive_fraction))
    except Exception as exc:
        return dict(scale=None, height_mm=None, n_layers=None, method="", survive_fraction=survive_fraction,
                    notes=[], source="fallback", error=f"no scale suggestion: {exc.__class__.__name__}: {exc}",
                    **_min_scale_fields(None, profile))
    method = ScaleSuggestion(None, None, None).method
    if abs(float(survive_fraction) - 0.95) > 1e-9:
        method = method.replace(">= 95 %", f">= {float(survive_fraction):.0%}".replace("%", " %"))
    h = getattr(rep, "height_mm", None)
    return dict(scale=getattr(rep, "scale", None), height_mm=h, n_layers=n_layers_for(h, profile.layer_height_mm),
                method=method, survive_fraction=float(survive_fraction),
                notes=([note] if note else []) + list(getattr(rep, "notes", None) or []),
                source="fallback: ajslice.slicer.scale.min_printable_scale", error=None,
                **_min_scale_fields(rep, profile))


def fraction_at_scale(curve: Sequence, scale: float) -> Optional[dict]:
    """The surviving area fraction at `scale` from a min-printable-scale curve [(s, f), …] (f non-decreasing in s).

    Returns {lo, hi, approx, exact}: the curve points around `scale` bound the fraction (lo = f at the point below,
    hi = f at the point above — the curve is monotone, so the true value lies in [lo, hi]); `approx` = linear
    interpolation in log(scale) between them (ours); `exact` = `scale` is one of the curve's points.  Below the
    first point the fraction is between 0 and that point's value (the curve starts where every opening is empty, so
    usually 0 – 0); above the last point it is at least the last value.  None for an empty curve or scale ≤ 0."""
    pts = sorted((float(s), float(f)) for s, f in (curve or []) if s and float(s) > 0)
    if not pts or not scale or scale <= 0:
        return None
    s = float(scale)
    for ps, pf in pts:
        if abs(ps - s) <= 1e-9 * max(ps, s):
            return dict(lo=pf, hi=pf, approx=pf, exact=True)
    if s < pts[0][0]:
        return dict(lo=0.0, hi=pts[0][1], approx=pts[0][1] if pts[0][1] == 0.0 else None, exact=False)
    if s > pts[-1][0]:
        return dict(lo=pts[-1][1], hi=1.0, approx=pts[-1][1] if pts[-1][1] >= 1.0 else None, exact=False)
    for (s0, f0), (s1, f1) in zip(pts, pts[1:]):
        if s0 < s < s1:
            t = math.log(s / s0) / math.log(s1 / s0)
            return dict(lo=f0, hi=f1, approx=f0 + t * (f1 - f0), exact=False)
    return None                                         # pragma: no cover - the loop covers [first, last]


#: the bracket from the curve is quoted as one "≈ X %" when its two ends are at most this far apart (ours, display)
FRACTION_BRACKET_TOL = 0.05


def fmt_fraction(fr: Optional[dict]) -> Optional[str]:
    """'≈ 58 %' when the curve pins the fraction down (bracket ≤ FRACTION_BRACKET_TOL wide), else the honest range
    'between 0 % and 59 %' (the curve is coarse there: a log interpolation across a step would invent a number)."""
    if fr is None:
        return None
    lo, hi = float(fr["lo"]), float(fr["hi"])
    if fr.get("exact") or hi - lo <= FRACTION_BRACKET_TOL:
        v = fr["approx"] if fr.get("approx") is not None else 0.5 * (lo + hi)
        return f"≈ {100.0 * v:.0f} %"
    return f"between {100.0 * lo:.0f} % and {100.0 * hi:.0f} %"


def below_min_size(sug: dict, scale: Optional[float]) -> Optional[dict]:
    """v0.4.2 (U2): the size-box warning when the chosen `scale` (the estimate's, of the file as loaded) is below the
    minimum printable scale — i.e. below the exact step s* where ≥ the surviving fraction of the wall area is at least
    the min trace thick (falls back to the reported scale when s* is unknown).  Returns {min_scale, min_height_um,
    fraction, text} or None (at or above the minimum, or no minimum known)."""
    if not sug or scale is None or scale <= 0:
        return None
    m = sug.get("min_scale")
    thr = sug.get("min_threshold") or m
    if not m or not thr or float(scale) >= float(thr) * (1.0 - 1e-9):
        return None
    mt = float(sug.get("curve_min_trace_um") or 0.0)
    h_um = float(sug["min_height_mm"]) * 1000.0 if sug.get("min_height_mm") else None
    size = f"×{float(m):.4g}" + (f" → {h_um:,.1f} µm" if h_um else "")
    fr = fraction_at_scale(sug.get("curve") or [], float(scale))
    part = fmt_fraction(fr)
    text = (f"Below the minimum printable size ({size}): "
            + (f"{part} of the wall area is at least the {mt:g} µm min trace thick; thinner walls are not printed."
               if part else f"walls thinner than the {mt:g} µm min trace are not printed."))
    return dict(min_scale=float(m), min_height_um=h_um, fraction=fr, text=text)


# --------------------------------------------------------------------------- #
# v0.4.2 — plain-language verdict (less text, simple interpretations, legibility)
# --------------------------------------------------------------------------- #
#: code → (short name, one-line meaning) — the codes stay in the details; this is what they mean in plain words (ours)
CODE_INFO: dict[str, tuple[str, str]] = {
    "SUPPORT": ("unsupported", "a flat overhang (a corner jutting straight out, a bridge, a ceiling) or an angled build "
                               "below the critical angle over the last 5 layers"),
    "OVERHANG": ("faces below the critical angle", "the STL's surface faces down at less than the critical angle"),
    "ANGLE": ("column lean", "a pillar column leans below the critical angle"),
    "DROPPED": ("too thin to print", "narrower than the min trace: dropped, NOT printed"),
    "SUBTRACE": ("contours too thin", "contours narrower than the min trace were dropped (whole model)"),
    "CLEARANCE": ("features too close", "two features closer than the clearance: overspray may fuse them"),
    "OVERLAP": ("too little overlap", "a pillar's layers overlap too little from one layer to the next"),
    "CONVERGE": ("columns converge", "leaning columns on a collision course"),
    "OPEN_MESH": ("open mesh", "the STL is not watertight and could not be repaired: regions are missing"),
    "SKELETON": ("no wall centreline", "no centreline found for a wall: its outline is printed instead"),
    "SHUTTER": ("arc settings", "arc sweep / start rotation differ from the group standard (350°, 90°)"),
    "FILLET": ("edge fillet squared off", "a 3D edge fillet of the STL is printed as a sharp edge on this layer"),
    "DRIFT": ("column drift", "a column's tip drifts sideways (information)"),
    "STRUT_WIDTH": ("strut widths", "strut widths (information)"),
    "LAYER": ("layer counts", "per-layer feature counts (information)"),
    "CLASSIFY": ("classification", "how the contours were classified (information)"),
    # v0.7 (the NMC coupon, 2026-10-28)
    "STEP": ("lean step too large", "a column moves sideways more per drop than the measured limit (it would split into "
                                    "a fan)"),
    "GROWTH": ("growth matched", "walls / fills / pillars get extra or fewer passes to keep up with the layer height "
                                 "(information)"),
    # v1.1 (S2); v1.6: the meaning without the decision's name and date (it shows in the app)
    "STRUT_DROP": ("strut covered in part by one drop", "a strut printed as one drop per layer whose drop covers less "
                                                        "than 75 % [ASSUMED] of its section: slow the print speed "
                                                        "well down at these layers"),
    # v1.6: every code with an underscore has a plain short name — the app never shows it as is
    "FILL_GAP": ("holes in the fill", "the filled area keeps small holes between the printed lines"),
    "ONE_LINE": ("one line wide", "a wall narrower than one line prints one line wide, centred, so the print is wider "
                                  "than the model there (information)"),
    "REFSET": ("reference set too close", "the reference pillar and wall printed beside the part sit closer to it "
                                          "than the clearance they need"),
    # 1.9: a WARN only, one per run of layers
    "SHORT": ("short line, prints as a cone", "a line one trace wide and shorter than 3 bead widths [ASSUMED], printed "
                                              "on many layers in a row: it builds up as a cone, not a wall (est.)"),
}


def code_short(code: str) -> str:
    return CODE_INFO.get(str(code), (str(code), ""))[0]


def code_legend(codes: Sequence[str]) -> list[str]:
    """'CODE — meaning' for each distinct code in `codes` (first-seen order; unknown codes: the code alone)."""
    out = []
    for c in dict.fromkeys(str(c) for c in codes if c):
        meaning = CODE_INFO.get(c, ("", ""))[1]
        out.append(f"{c} — {meaning}" if meaning else c)
    return out


def _k_runs(ks: Sequence[int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for k in sorted(set(int(k) for k in ks)):
        if out and k == out[-1][1] + 1:
            out[-1] = (out[-1][0], k)
        else:
            out.append((k, k))
    return out


def _runs_text(runs: Sequence[tuple[int, int]], show: int = 3) -> str:
    parts = [f"{a:,}" if a == b else f"{a:,}–{b:,}" for a, b in runs[:show]]
    more = len(runs) - show
    return "k " + ", ".join(parts) + (f" and {more:,} more range{'s' if more != 1 else ''}" if more > 0 else "")


def code_layers(statuses: Sequence, severity: str, flags: Sequence[Flag] = ()) -> dict[str, list[int]]:
    """{code: [k, …]} of the layers whose status is `severity` ('fail' / 'warn'), codes by number of layers.

    With `flags`, a layer's codes are those of its flags OF THAT SEVERITY (what makes it red / amber) — a FAIL layer
    also lists WARN codes in its status (e.g. OVERHANG, amber at most per layer since v0.4.1) that are not why it
    fails; the mesh OVERHANG flag is model-level and left out. A layer without such a flag keeps its status codes."""
    at: dict[int, list[str]] = {}
    for f in flags or ():
        if f.k is not None and _sev_str(f.severity) == severity and f.code not in ("OVERHANG", "LAYER", "CLASSIFY"):
            lst = at.setdefault(int(f.k), [])
            if f.code not in lst:
                lst.append(f.code)
    by: dict[str, list[int]] = {}
    for s in statuses or ():
        if _sev_str(getattr(s, "severity", "ok")) != severity:
            continue
        for c in (at.get(int(s.k)) or getattr(s, "codes", ()) or ()):
            by.setdefault(str(c), []).append(int(s.k))
    return dict(sorted(by.items(), key=lambda kv: -len(kv[1])))


def dropped_layer_counts(plan: BuildPlan) -> dict[str, int]:
    """Layers with a DROPPED flag (v0.4.2, parent): FAIL = nothing on the layer is printed, WARN = ≥ 5 % of its
    design area is narrower than the min trace."""
    out = {"fail": set(), "warn": set()}
    for f in plan.flags:
        if f.code == "DROPPED" and f.k is not None:
            s = _sev_str(f.severity)
            if s in out:
                out[s].add(int(f.k))
    return {k: len(v) for k, v in out.items()}


def verdict_headline(plan: BuildPlan, statuses: Sequence, summary: Optional[dict] = None) -> dict:
    """ONE plain status line for the verdict (v0.4.2): {kind: 'empty'|'fail'|'warn'|'ok', title, detail}.

    empty  — the plan has no feature (``predicted_features() == 0``): "Nothing to print at this size";
    fail   — layers with FAIL: "N of M layers fail" + what fails where, in plain words (code in brackets);
    warn   — WARN layers only: "N of M layers to check";
    then whole-model flags (no layer status): a FAIL → kind 'fail', a WARN → 'warn'; else 'ok' "Prints as is".
    The text never starts with "FAIL " (the warnings-panel summary is the only such line, blind b11)."""
    n = int(plan.n_layers)
    mt = plan.profile.min_trace_um
    if plan.predicted_features() == 0:
        sub = subtrace_info(summary or {})
        dropped_all = bool(n) and all(not L.polygons for L in plan.layers) and (
            sub["dropped"] > 0 or any(getattr(L, "dropped_subtrace", 0) for L in plan.layers))
        detail = (f"every contour is narrower than the {mt:g} µm min trace, so no layer has anything to print."
                  if dropped_all else "the plan has no columns or paths (see the notes below).")
        return dict(kind="empty", title="Nothing to print at this size", detail=detail)
    cnt = status_counts(statuses or [])
    for sev, verb in (("fail", "fail"), ("warn", "to check")):
        if cnt.get(sev):
            by = code_layers(statuses, sev, plan.flags)
            bits = [f"{code_short(c)} ({c}) at {_runs_text(_k_runs(ks))}" for c, ks in list(by.items())[:3]]
            if len(by) > 3:
                bits.append(f"{len(by) - 3} more code(s) in the warnings below")
            return dict(kind=sev, title=f"{cnt[sev]:,} of {n:,} layers {verb}", detail="; ".join(bits) + ".")
    model = [f for f in plan.flags if _sev_str(f.severity) in ("warn", "fail")]
    for sev in ("fail", "warn"):
        codes = list(dict.fromkeys(f.code for f in model if _sev_str(f.severity) == sev))
        if codes:
            what = "; ".join(f"{code_short(c)} ({c})" for c in codes[:3])
            title = "Every layer prints, but a whole-model check fails" if sev == "fail" else \
                "Prints — check the warnings"
            return dict(kind=sev, title=title, detail=what + ".")
    return dict(kind="ok", title="Prints as is", detail="no layer has a WARN or FAIL flag.")


FILLET_LIST_MAX = 3      # v0.5.1: up to this many fillets are listed one by one, more are summarised


def fillet_line(summary: dict) -> Optional[str]:
    """One short line when 3D edge fillets were squared off (``summary()["fillets"]``, v0.4.2), else None."""
    fl = summary.get("fillets") if isinstance(summary, dict) else None
    if not fl:
        return None
    bits = []
    for f in fl:
        try:
            ks = [int(k) for k in (f.get("layers") or [])]
            where = f" on {_runs_text(_k_runs(ks), show=2)}" if ks else ""
            bits.append(f"{f.get('kind', '?')} edge ≈{float(f.get('height_um', 0.0)):.1f} µm tall{where}")
        except (AttributeError, TypeError, ValueError):
            continue
    if not bits:
        return None
    if len(bits) <= FILLET_LIST_MAX:
        return (f"{len(bits)} 3D edge fillet(s) squared off ({'; '.join(bits)}) — printed as sharp edges "
                "(sidebar: Square off 3D edge fillets).")
    # v0.5.1 (the FlyinProp, 198 fillets): one summary instead of a list — counts by kind, height range, layers
    kinds: dict[str, int] = {}
    hs, ks = [], set()
    for f in fl:
        try:
            kinds[str(f.get("kind", "?"))] = kinds.get(str(f.get("kind", "?")), 0) + 1
            hs.append(float(f.get("height_um", 0.0)))
            ks.update(int(k) for k in (f.get("layers") or []))
        except (AttributeError, TypeError, ValueError):
            continue
    by_kind = ", ".join(f"{n:,} {k}" for k, n in sorted(kinds.items()))
    tall = f"≈{min(hs):.1f}–{max(hs):.1f} µm tall" if hs else ""
    where = f" on {_runs_text(_k_runs(sorted(ks)), show=3)}" if ks else ""
    return (f"{len(bits):,} 3D edge fillet(s) squared off ({by_kind}; {tall}{where}) — printed as sharp edges; "
            "each one in summary.json → fillets (sidebar: Square off 3D edge fillets).")


_RANK = {"ok": 0, "info": 0, "warn": 1, "fail": 2}


def _sev_str(v: Any) -> str:
    return str(getattr(v, "value", v)).lower()


def statuses_from_flags(plan: BuildPlan) -> list[LayerStatus]:
    """Fallback for ``SliceResult.layer_status()``: worst flag per layer from the flags that carry a
    layer index k (whole-plan flags without k are not placed).  WARN / FAIL codes per layer."""
    n = plan.n_layers
    worst = ["ok"] * n
    codes: list[list[str]] = [[] for _ in range(n)]
    counts = [0] * n
    for f in plan.flags:
        k = f.k
        if k is None or not (0 <= int(k) < n):
            continue
        k = int(k)
        s = _sev_str(f.severity)
        counts[k] += 1
        if _RANK.get(s, 0) > _RANK[worst[k]] or (s == "info" and worst[k] == "ok"):
            worst[k] = s
        if s in ("warn", "fail") and f.code not in codes[k]:
            codes[k].append(f.code)
    dz = plan.profile.layer_height_mm
    out = []
    for k in range(n):
        z = plan.layers[k].z_mm if k < len(plan.layers) else k * dz
        out.append(LayerStatus(k=k, z_mm=float(z), severity=worst[k], codes=tuple(codes[k]), n_flags=counts[k]))
    return out


def ranges_from_statuses(statuses: Sequence, min_severity: str = "warn") -> list[FailureRange]:
    """Consecutive layers at or above `min_severity` merged into FailureRanges (worst severity, codes in
    first-seen order) — the contract's rule, for the fallback."""
    lim = _RANK[min_severity]
    out: list[FailureRange] = []
    cur = None
    for s in sorted(statuses, key=lambda s: s.k):
        r = _RANK.get(_sev_str(s.severity), 0)
        if r >= lim and r > 0:
            if cur is not None and s.k == cur["k1"] + 1:
                cur["k1"], cur["z1"] = s.k, s.z_mm
                if r > _RANK[cur["sev"]]:
                    cur["sev"] = _sev_str(s.severity)
                cur["codes"] += [c for c in s.codes if c not in cur["codes"]]
            else:
                if cur is not None:
                    out.append(cur)
                cur = dict(k0=s.k, k1=s.k, z0=s.z_mm, z1=s.z_mm, sev=_sev_str(s.severity), codes=list(s.codes))
        elif cur is not None:
            out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    return [FailureRange(k0=c["k0"], k1=c["k1"], z0_mm=c["z0"], z1_mm=c["z1"], severity=c["sev"],
                         codes=tuple(c["codes"]), n_layers=c["k1"] - c["k0"] + 1) for c in out]


def layer_status_for(res: Any) -> dict:
    """{statuses, ranges, source, note} from ``SliceResult.layer_status()`` and
    ``.failure_ranges(min_severity="warn")`` (FULL slice).  Fallback (method missing or failing):
    worst flag per layer from ``plan.flags`` — said in `source`, a failure also in `note`."""
    plan = getattr(res, "plan", None)
    note = None
    why = "this pipeline build has no SliceResult.layer_status()"
    if hasattr(res, "layer_status") and hasattr(res, "failure_ranges"):
        try:
            statuses = list(res.layer_status())
            ranges = list(res.failure_ranges(min_severity="warn"))
            if statuses or plan is None or plan.n_layers == 0:
                return dict(statuses=statuses, ranges=ranges, source="SliceResult.layer_status()", note=None)
            why = "parametric plan: no slice layers"
        except Exception as exc:
            note = f"SliceResult.layer_status() failed ({exc.__class__.__name__}: {exc}); fallback used"
    if plan is None:
        return dict(statuses=[], ranges=[], source="none", note=note)
    statuses = statuses_from_flags(plan)
    return dict(statuses=statuses, ranges=ranges_from_statuses(statuses, "warn"),
                source=f"fallback: worst flag per layer from plan.flags ({why})", note=note)


def plan_status_for(plan: BuildPlan) -> dict:
    """layer_status_for() of a parametric plan (SliceResult without a mesh)."""
    try:
        from ..pipeline import SliceResult
        return layer_status_for(SliceResult(plan=plan, mesh=None, scale_note=plan.scale_note))
    except Exception:
        statuses = statuses_from_flags(plan)
        return dict(statuses=statuses, ranges=ranges_from_statuses(statuses), source="fallback: plan.flags",
                    note=None)


def status_counts(statuses: Sequence) -> dict[str, int]:
    """Layers per severity ('ok' includes 'info')."""
    out = {"ok": 0, "warn": 0, "fail": 0}
    for s in statuses:
        v = _sev_str(getattr(s, "severity", "ok"))
        out["ok" if v in ("ok", "info") else v] = out.get("ok" if v in ("ok", "info") else v, 0) + 1
    return out


def neighbour_failures(ranges: Sequence, k: int) -> tuple[Optional[int], Optional[int]]:
    """(first layer of the previous failure range, of the next one) relative to layer k."""
    starts = sorted({int(r.k0) for r in ranges})
    prev = max((s for s in starts if s < k), default=None)
    nxt = min((s for s in starts if s > k), default=None)
    return prev, nxt


def range_label(r: Any) -> str:
    """'k 120–184 (65 layers) · z 241.0–370.0 µm · fail · ANGLE, SUPPORT' — never starts with the severity."""
    n = getattr(r, "n_layers", 0) or (r.k1 - r.k0 + 1)
    k = f"k {r.k0:,}" if r.k0 == r.k1 else f"k {r.k0:,}–{r.k1:,}"
    z = (f"z {r.z0_mm * 1000:.1f} µm" if r.k0 == r.k1 else f"z {r.z0_mm * 1000:.1f}–{r.z1_mm * 1000:.1f} µm")
    codes = ", ".join(r.codes) if r.codes else "—"
    return f"{k} ({n:,} layer{'s' if n != 1 else ''}) · {z} · {_sev_str(r.severity)} · {codes}"


# --------------------------------------------------------------------------- #
# v0.3 — upload preview (the mesh as loaded, before anything is sliced)
# --------------------------------------------------------------------------- #
@dataclass
class MeshPreview:
    """What the upload preview shows (numpy only — survives st.cache_data)."""
    name: str
    extents_mm: list
    n_faces: int
    n_vertices: int
    watertight: bool
    n_components: Optional[int]
    vertices: np.ndarray
    faces: np.ndarray
    notes: list = field(default_factory=list)


def mesh_preview_info(mesh, name: str) -> MeshPreview:
    """Extents (file units = mm), faces, watertight, components of the mesh as loaded."""
    notes = []
    try:
        from ..io.stl import mesh_report
        rep = mesh_report(mesh)
        ncomp, wt = rep.get("n_components"), bool(rep.get("watertight"))
    except Exception as exc:                            # pragma: no cover - io.stl is P's, guarded
        ncomp, wt = None, bool(getattr(mesh, "is_watertight", False))
        notes.append(f"mesh_report unavailable ({exc.__class__.__name__})")
    return MeshPreview(name=name, extents_mm=[float(v) for v in mesh.extents], n_faces=int(len(mesh.faces)),
                       n_vertices=int(len(mesh.vertices)), watertight=wt, n_components=ncomp,
                       vertices=np.asarray(mesh.vertices, dtype=np.float32),
                       faces=np.asarray(mesh.faces, dtype=np.int32), notes=notes)


#: how many results the process remembers for each of `overhang_preview` and `suggest_for` (one per model, critical
#: angle / profile and survive fraction), the least recently used dropped first — a cost cap, not a verdict: a model
#: opened again, in a second window or by the next test, is not computed again [ASSUMED] (ours)
PREVIEW_MEMO_MAX = 8
register(Assumption(
    "PREVIEW_MEMO_MAX", __name__, lambda: PREVIEW_MEMO_MAX, "results",
    "how many overhang previews and size suggestions the program remembers between windows and reopened models "
    "(each; the least recently used is dropped first)", "ours, a cost cap; confirmed by the maintainer, 2026-11-16", "", "inner"))

_MEMO_LOCK = threading.Lock()
_OV_MEMO: "OrderedDict[tuple, dict]" = OrderedDict()
_SUG_MEMO: "OrderedDict[tuple, dict]" = OrderedDict()


def clear_preview_memo() -> None:
    """Forget every remembered overhang preview and size suggestion (the next request computes). For a test that
    must see a fresh computation, or after code that the keys do not cover was changed in this process."""
    with _MEMO_LOCK:
        _OV_MEMO.clear()
        _SUG_MEMO.clear()


def preview_memo_sizes() -> dict:
    """{"overhang": n, "suggest": n} — how many results are remembered now (each at most PREVIEW_MEMO_MAX)."""
    with _MEMO_LOCK:
        return {"overhang": len(_OV_MEMO), "suggest": len(_SUG_MEMO)}


def _mesh_digest(mesh) -> Optional[str]:
    """Content hash of what a preview reads from the mesh (vertices, faces and the face normals, each with its dtype
    and shape), taken at call time — a mesh changed in place gets another digest. None when it cannot be read."""
    try:
        h = hashlib.blake2b(digest_size=20)
        for a in (mesh.vertices, mesh.faces, mesh.face_normals):
            a = np.ascontiguousarray(np.asarray(a))
            h.update(f"{a.dtype.str}{a.shape}|".encode())
            h.update(a.tobytes())
        return h.hexdigest()
    except Exception:
        return None


def _memo_get(memo: OrderedDict, key: Optional[tuple]):
    if key is None:
        return None
    with _MEMO_LOCK:
        hit = memo.get(key)
        if hit is not None:
            memo.move_to_end(key)
        return hit


def _memo_put(memo: OrderedDict, key: tuple, value) -> None:
    with _MEMO_LOCK:
        memo[key] = value
        memo.move_to_end(key)
        while len(memo) > PREVIEW_MEMO_MAX:
            memo.popitem(last=False)


def _ov_copy(ov: dict) -> dict:
    out = dict(ov)
    out["mask"] = np.array(ov["mask"], dtype=bool, copy=True)
    return out


def _ov_memo_key(mesh, critical_deg: float, profile) -> Optional[tuple]:
    """Everything `overhang_preview` reads: the mesh's content, the critical angle, the profile's
    `surface_fail_fraction` (the only profile value `mesh_overhang` reads), and the code that computes
    (`mesh_overhang`, the functions it calls and its `ANGLE_EPS_DEG`). None = not remembered (computed every time):
    a replaced (patched) `mesh_overhang`, a mesh or profile that cannot be read."""
    try:
        from ..slicer import overhang as _ovm
        fn, code = _ovm.mesh_overhang, (_ovm.face_inclination_deg, _ovm._locate, float(_ovm.ANGLE_EPS_DEG))
    except Exception:
        return None
    if getattr(fn, "__module__", None) != _ovm.__name__ or getattr(fn, "__name__", "") != "mesh_overhang":
        return None                                     # a replaced mesh_overhang is called every time
    if profile is None:
        sff = None
    elif hasattr(profile, "surface_fail_fraction"):
        sff = float(profile.surface_fail_fraction)
    else:
        return None
    dig = _mesh_digest(mesh)
    if dig is None:
        return None
    return (dig, float(critical_deg), sff, fn, code)


def overhang_preview(mesh, critical_deg: float, profile: Optional[ProcessProfile] = None) -> dict:
    """Faces below the critical angle on the mesh AS LOADED (scale does not change an angle or an
    area fraction): ``slicer.overhang.mesh_overhang`` (substrate faces excluded, the pipeline's own
    rule), fallback the face normals.

    Remembered in this process (`PREVIEW_MEMO_MAX` results, `clear_preview_memo`): the same mesh content, angle and
    surface share give a copy of the stored result; a fallback (mesh_overhang failed), an error or a mesh changed
    while it was computed stores nothing."""
    key = _ov_memo_key(mesh, critical_deg, profile)
    hit = _memo_get(_OV_MEMO, key)
    if hit is not None:
        return _ov_copy(hit)
    ov, clean = _overhang_preview(mesh, critical_deg, profile)
    if key is not None and clean and _ov_memo_key(mesh, critical_deg, profile) == key:
        _memo_put(_OV_MEMO, key, _ov_copy(ov))
    return ov


def _overhang_preview(mesh, critical_deg: float, profile: Optional[ProcessProfile]) -> tuple[dict, bool]:
    """(the preview, True when mesh_overhang computed it — False for the face-normals fallback)."""
    try:
        from ..slicer.overhang import mesh_overhang
        rep = mesh_overhang(mesh, float(critical_deg), profile=profile)
        return dict(mask=np.asarray(rep.face_mask, dtype=bool), fraction=float(rep.fraction_below),
                    n_below=int(rep.n_faces_below), worst_deg=float(rep.worst_angle_deg),
                    fail_fraction=float(rep.fail_fraction),
                    source="slicer.overhang.mesh_overhang (substrate faces excluded)"), True
    except Exception as exc:
        v = np.asarray(mesh.vertices, dtype=float)
        f = np.asarray(mesh.faces, dtype=np.int64)
        mask = _mask_from_normals(v, f, float(critical_deg))
        tri = v[f]
        areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        tot = float(areas.sum())
        return dict(mask=mask, fraction=float(areas[mask].sum() / tot) if tot > 0 else 0.0,
                    n_below=int(mask.sum()), worst_deg=None, fail_fraction=0.01,
                    source=f"face normals (mesh_overhang unavailable: {exc.__class__.__name__})"), False


# --------------------------------------------------------------------------- #
# v0.4 — print time (summary()["print_time"]) and the suggestion rules of
# --------------------------------------------------------------------------- #
def fmt_hours(sec: Optional[float]) -> Optional[str]:
    """'~40 s' / '~12 min' / '~3.4 h' — the pipeline's own formatter when there is one."""
    if sec is None:
        return None
    fn = pipeline_fn("_fmt_h")
    try:
        return "~" + (fn(float(sec)) if fn else f"{float(sec) / 3600.0:.1f} h")
    except Exception:                                   # pragma: no cover - display only
        return f"~{float(sec) / 3600.0:.1f} h"


def print_time_info(summary: dict) -> Optional[dict]:
    """{value, help, line} for the verdict from ``summary()["print_time"]`` (estimated deposition time = path length /
    scan speed, shutter cycles ignored [ASSUMED], ours); None when the summary has no time."""
    pt = summary.get("print_time") if isinstance(summary, dict) else None
    if not isinstance(pt, dict) or pt.get("seconds") is None:
        return None
    v = fmt_hours(pt["seconds"])
    L, a, pl = (float(pt.get(k) or 0.0) for k in ("path_length_mm", "arc_length_mm", "polyline_length_mm"))
    basis = str(pt.get("basis") or "path length / scan speed; shutter cycles ignored [ASSUMED] (ours)")
    help_ = (f"Estimated deposition time: {L:,.1f} mm of path ({a:,.1f} mm of pillar arcs + {pl:,.1f} mm of polylines) "
             f"× {pt.get('passes', 1)} pass(es) at {float(pt.get('scan_speed_mm_s') or 0):g} mm/s. Basis: {basis}.")
    line = (f"Est. deposition time (ours): {pt.get('text') or v} — path length / scan speed; shutter cycles, travel "
            "and Z moves ignored.")
    if pt.get("travel_mm") is not None:          # v0.7: travel at the rapid speed (12 mm/s)
        tr = float(pt.get("travel_mm") or 0.0)
        help_ += (f" v0.7: + travel {tr:,.1f} mm between features at {float(pt.get('rapid_speed_mm_s') or 0):g} mm/s "
                  f"({pt.get('order')} order) = {fmt_hours(float(pt.get('travel_seconds') or 0.0))}; "
                  f"{int(pt.get('shutter_cycles') or 0):,} shutter cycles"
                  + (f" = {fmt_hours(float(pt.get('shutter_seconds') or 0.0))}." if pt.get("shutter_seconds")
                     else " (time per cycle unknown — not counted)."))
        line = (f"Est. print time (ours): {pt.get('total_text') or v} — deposition + travel at the rapid speed"
                + (f" + shutter cycles × {float(pt.get('shutter_cycle_s')):g} s [ASSUMED baseline]"
                   if pt.get("shutter_seconds") and pt.get("shutter_cycle_s") else "")
                + "; Z moves ignored.")
    return dict(value=v, help=help_, line=line)


def suggestion_rule_notes(sug: dict) -> list[str]:
    """The suggestion's notes that say the 12 h rule (×1 would take more than MAX_SUGGEST_PRINT_H hours of
    deposition, so the minimum printable scale is suggested) or the layer floor decided it (the
    suggest_scale; one layer since v1.3, was 50) — shown under the suggestion, not only in the
    expander."""
    from ..sizing import min_layers_words
    n_min = pipeline_fn("MIN_SUGGEST_LAYERS") or 1
    h_max = pipeline_fn("MAX_SUGGEST_PRINT_H") or 12.0
    keys = (f"raised to {min_layers_words(int(n_min))}", f"above {float(h_max):g} h as loaded")
    return [str(n) for n in (sug.get("notes") or []) if any(k in str(n) for k in keys)]


def suggestion_time_note(sug: dict) -> Optional[str]:
    """"print time at the suggestion: ~… (… mm of path …)" note, if any."""
    return next((str(n) for n in (sug.get("notes") or []) if str(n).startswith("print time at the suggestion")), None)


# --------------------------------------------------------------------------- #
# v0.4 — "why does layer k fail?" (ajslice/explain.py contract, implemented by)
# --------------------------------------------------------------------------- #
# Implements SliceResult.explain_layer(k) -> LayerExplain and SliceResult.section(k) in parallel. The app
# looks them up at call time (a merged pipeline is used as soon as it is there; tests patch contract stubs onto
# SliceResult) and falls back to the flags' own messages and the raw slice polygons, saying so in `source`.
EXPLAIN_SOURCE = "SliceResult.explain_layer(k)"


def _union(polys: Sequence[Any]) -> Any:
    polys = [p for p in polys or [] if p is not None and not getattr(p, "is_empty", True)]
    if not polys:
        return None
    try:
        import shapely
        return shapely.union_all(polys)
    except Exception:                                   # pragma: no cover - shapely >= 2.1 is required
        from shapely.ops import unary_union
        return unary_union(polys)


def layer_flags(plan: BuildPlan, k: int, severities: tuple[str, ...] = ("warn", "fail")) -> list[Flag]:
    """The plan's flags on layer k at the given severities, FAIL first (plan order otherwise)."""
    out = [f for f in plan.flags if f.k == k and _sev_str(f.severity) in severities]
    return sorted(out, key=lambda f: -_RANK.get(_sev_str(f.severity), 0))


def deposits_for(plan: BuildPlan, k: int) -> dict[str, list[np.ndarray]]:
    """Deposit centrelines (mm) of layers k and k-1 — drawn when an explanation has no cross-sections."""
    from ..preview.buildup import ring_points
    from ..preview.frames import path_polyline
    p = plan.profile

    def one(j: int) -> list[np.ndarray]:
        if j < 0:
            return []
        out = [path_polyline(pf) for pf in plan.paths if pf.k == j]
        for c in plan.columns:
            xy = c.center_at(j)
            if xy is not None:
                out.append(ring_points(xy[0], xy[1], c.radius_at(j), (j * p.arc_rotation_deg) % 360.0,
                                       p.arc_sweep_deg))                       # v1.6: its size on layer j
        return [a for a in out if len(a) >= 2]
    return {"k": one(k), "below": one(k - 1)}


def fallback_explain(plan: BuildPlan, k: int, status: Any = None) -> Any:
    """A LayerExplain built WITHOUT the explain_layer: the raw slice polygons of layers k and k-1 (no
    overhang spots — finding them is explain_layer's job) and the flags' own messages, one per line."""
    from ..explain import LayerExplain
    p = plan.profile
    allowed = p.lean_dz_mm(p.layer_height_um, None) / math.tan(math.radians(p.critical_angle_deg))   # SUPPORT's step
    flags = layer_flags(plan, k)
    sev = _sev_str(getattr(status, "severity", None)) if status is not None else (
        max((_sev_str(f.severity) for f in flags), key=lambda s: _RANK.get(s, 0), default="ok"))
    codes = tuple(getattr(status, "codes", ()) or ()) if status is not None else tuple(dict.fromkeys(f.code for f in flags))
    lay = plan.layers
    sec = _union(lay[k].polygons) if 0 <= k < len(lay) else None
    below = _union(lay[k - 1].polygons) if 1 <= k <= len(lay) else None
    other = dedupe_lines(f"{f.code}: {f.message}" for f in flags)
    if sev in ("warn", "fail"):
        why = ("A generated plan has no slice cross-sections" if not lay else
               "This pipeline build cannot explain the layer from its cross-sections (no SliceResult.explain_layer)")
        text = f"Layer {k:,}: {sev.upper()} — {', '.join(codes) or 'flags below'}. {why}; the flags' own messages follow."
    else:
        text = f"Layer {k:,} has no WARN / FAIL flag."
    z = float(lay[k].z_mm) if 0 <= k < len(lay) else k * p.layer_height_mm
    return LayerExplain(k=k, z_mm=z, severity=sev, codes=codes, text=text, section=sec, below=below, spots=[],
                        allowed_step_um=allowed, layer_height_um=float(p.layer_height_um), other=other)


def explain_for(result: Any, plan: BuildPlan, k: int, status: Any = None) -> dict:
    """{ex, source, note, agrees}: ``result.explain_layer(k)`` (a SliceResult; for a parametric plan one is
    built around the plan), else :func:`fallback_explain`.  `agrees` = the explanation's severity equals the
    layer status shown in the strip (the contract says they must; None when there is no status)."""
    note = None
    generated = result is None and not plan.layers     # a generated plan (pad / wall / pillars / coupon), no result
    if result is None:
        try:
            from ..pipeline import SliceResult
            result = SliceResult(plan=plan, mesh=None, scale_note=plan.scale_note)
        except Exception:                               # pragma: no cover - frozen module
            result = None
    fn = getattr(result, "explain_layer", None) if result is not None else None
    ex, source = None, None
    if generated:                                       # no slice cross-sections to explain from: the flags say it
        ex = fallback_explain(plan, int(k), status)
        source = "a generated structure: the flags' own messages (generated plans have no slice cross-sections)"
    elif callable(fn):
        try:
            ex = fn(int(k))
            source = EXPLAIN_SOURCE
        except Exception as exc:
            note = f"SliceResult.explain_layer({k}) failed ({exc.__class__.__name__}: {exc}); fallback shown"
    else:
        note = "this pipeline build has no SliceResult.explain_layer() (v0.4); fallback shown"
    if ex is None:
        ex = fallback_explain(plan, int(k), status)
        source = "fallback: the flags' own messages and the raw slice polygons (no overhang spots)"
    agrees = None
    if status is not None:
        agrees = _sev_str(getattr(ex, "severity", "ok")) == _sev_str(getattr(status, "severity", "ok"))
    return dict(ex=ex, source=source, note=note, agrees=agrees)


def no_fail_start(line: Any) -> str:
    """A page line must not START with "FAIL " except the warnings-panel summary (the blind app test reads the
    first such line). `other` lines read "FAIL OVERHANG: …" → "OVERHANG (FAIL): …" (WARN / INFO alike);
    any other text that would start with "FAIL " gets "flag: " in front."""
    s = str(line)
    m = re.match(r"(FAIL|WARN|INFO) ([A-Z][A-Z0-9_]*): (.*)", s, re.S)
    if m:
        return f"{m.group(2)} ({m.group(1)}): {m.group(3)}"
    return ("flag: " + s) if s.startswith("FAIL ") else s


__all__ = [
    "PROFILE_WIDGET_FIELDS", "CRITICAL_USER_FIELDS", "FIELD_LABELS", "MESH_TYPES", "FALLBACK_BAND_CHECKLIST",
    "sha256_bytes", "parse_float_list", "stl_temp_path", "safe_name",
    "nozzle_options", "nozzle_label", "preset_defaults", "build_profile", "marker_tag", "field_provenance",
    "unconfirmed_critical", "profile_key", "profile_from_key",
    "MeshView", "AppSlice", "run_pipeline", "lean_report_for", "minimal_summary", "plan_summary_for",
    "mesh_extents_mm", "min_scale",
    "overhang_verdict", "dedupe_lines", "subtrace_info", "default_category", "compact_note",
    "FROZEN_SUMMARY_KEYS", "extra_summary", "subtrace_ratio", "flag_ids", "flags_table", "flag_code_counts",
    "lean_table", "plan_metrics", "plan_to_json", "summary_json", "cli_summary", "cli_summary_json", "band_checklist", "new_drawing_note",
    "FALLBACK_NEW_DRAWING_NOTE",
    "ExportBundle", "build_exports", "BandBundle", "build_bands", "save_to_library", "angle_list_to_dx",
    # v0.3
    "pipeline_fn", "supports_progress", "auto_workers", "n_layers_for", "size_from", "needs_confirmation",
    "estimate_for", "suggest_for", "statuses_from_flags", "ranges_from_statuses", "layer_status_for",
    "plan_status_for", "status_counts", "neighbour_failures", "range_label", "MeshPreview", "mesh_preview_info",
    "overhang_preview",
    # v0.4
    "EXPLAIN_SOURCE", "layer_flags", "deposits_for", "fallback_explain", "explain_for", "no_fail_start",
    "fmt_hours", "print_time_info", "suggestion_rule_notes", "suggestion_time_note",
    # v0.4.2
    "supports_square_fillets", "fraction_at_scale", "FRACTION_BRACKET_TOL", "fmt_fraction", "below_min_size",
    "CODE_INFO", "code_short", "code_legend", "code_layers", "dropped_layer_counts", "verdict_headline",
    "fillet_line",
    # v0.5.0
    "STEP_NAMES", "prov_tags", "prov_tags_html", "codes_plain", "verdict_line", "topbar_html", "statusbar_html",
]

# --------------------------------------------------------------------------- #
# v0.5.0 — display pieces of the layout (docs/UI_DESIGN_BRIEF.md v2 §3, §6)
# --------------------------------------------------------------------------- #
_PROV_MARK_RE = re.compile(r"\[(ASSUMED|VERIFY|MISSING)")
STEP_NAMES: tuple[str, ...] = ("Model", "Size", "Slice", "Review", "Export")


def prov_tags(kind: str, text: str) -> list[tuple[str, str]]:
    """Provenance as small tags (brief §6): [(label, css class)] — `preset` for a preset value, `ours` for a value the
    app computes (auto), `default` for a built-in default, and every marker the value still carries (`ASSUMED`,
    `VERIFY`, `MISSING`, class "mark").  A value the user typed shows only its markers (the layer height stays
    [ASSUMED] in every output)."""
    tags: list[tuple[str, str]] = []
    if kind != "user":
        if text.startswith("preset"):
            tags.append(("preset", ""))
        elif "auto =" in text:
            tags.append(("ours", ""))
        elif "default" in text[:30]:
            tags.append(("default", ""))
    tags += [(m, "mark") for m in dict.fromkeys(_PROV_MARK_RE.findall(text or ""))]
    return tags


def prov_tags_html(profile: ProcessProfile, f: str) -> str:
    """The tags of field `f` as HTML, the whole source line in the tooltip ('' when there is nothing to show)."""
    import html as _html
    kind, text = field_provenance(profile, f)
    tags = prov_tags(kind, text)
    if not tags:
        return ""
    note = str(profile.preset_notes.get(f, "") or "")
    head, sep, tail = text.partition(" — ")
    if not note or note in text:
        src = text
    elif sep and tail and note.startswith(tail.rstrip("…")):        # the caption text cut the note short
        src = f"{head} — {note}"
    else:
        src = f"{text} — {note}"
    title = _html.escape(src, quote=True)
    spans = "".join(f'<span class="aj-tag {cls}" title="{title}">{_html.escape(lbl)}</span>' for lbl, cls in tags)
    return f'<span class="aj-tags">{spans}</span>'


def codes_plain(codes: Sequence[str]) -> str:
    """'SUPPORT · unsupported, OVERHANG · faces below the critical angle' — each code with its plain meaning."""
    return ", ".join(f"{c} · {code_short(c)}" if code_short(c) != c else str(c) for c in codes)


def verdict_line(head: dict, min_trace_um: float) -> tuple[str, list[str]]:
    """(the verdict banner — the outcome first, about 12 words; every reason, for the Why? disclosure) from
    :func:`verdict_headline`.  Only the first reason is spelled out (its first k range); the other reasons are named
    by their codes ("· also DROPPED, CLEARANCE")."""
    detail = str(head.get("detail") or "")
    bits = [b.strip() for b in detail.rstrip(". ").split("; ") if b.strip()]
    if head.get("kind") == "empty":
        short = (f"contours thinner than the {min_trace_um:g} µm min trace" if "narrower than" in detail
                 else "no columns or paths")
        return f"**{head['title']}** — {short}.", bits
    if head.get("kind") in ("fail", "warn") and bits and " at k " in bits[0]:
        num = r"\d{1,3}(?:,\d{3})*"
        m = re.match(rf"(.*? at k {num}(?:–{num})?)(.+)?$", bits[0])
        first = (m.group(1) + " …") if m and m.group(2) else bits[0]
        also = [c.group(1) for c in (re.search(r"\(([A-Z_]+)\)", b) for b in bits[1:]) if c]
        line = f"**{head['title']}** — {first}" + (f" · also {', '.join(also)}" if also else "")
        return line + ("" if line.endswith("…") else "."), bits
    return (f"**{head['title']}** — {detail}" if detail else f"**{head['title']}**"), bits


def topbar_html(steps: Optional[dict], title: Optional[str], ctx: Sequence[str]) -> str:
    """The top bar: wordmark · the workflow stepper (`steps`: {step: "done" | "cur" | "ready"}, else not yet) — or
    the mode's `title` — · the file and the nozzle (`ctx`, the first one bold)."""
    import html as _html
    if steps:
        parts = []
        for i, name in enumerate(STEP_NAMES):
            state = steps.get(name, "todo")
            dot = "✓" if state == "done" else str(i + 1)
            aria = ' aria-current="step"' if state == "cur" else ""
            parts.append(f'<span class="aj-step {state}"{aria}><span class="aj-dot">{dot}</span>{name}</span>')
        mid = '<nav class="aj-steps" aria-label="workflow">' + '<span class="aj-sep">›</span>'.join(parts) + "</nav>"
    else:
        mid = f'<span class="aj-steps"><span class="aj-step cur">{_html.escape(title or "")}</span></span>'
    right = " · ".join(f"<b>{_html.escape(c)}</b>" if i == 0 else _html.escape(c)
                       for i, c in enumerate([c for c in ctx if c]))
    return f'<div class="aj-topbar"><span class="aj-word">ajslice</span>{mid}<span class="aj-ctx">{right}</span></div>'


def statusbar_html(counts: Optional[dict], features: Optional[int], deposition: Optional[str], name: Optional[str],
                   state: str) -> str:
    """The status bar: ✕ fail · ▲ warn · ✓ ok layers, features, deposition time (ours), the model, the job state.
    Icon + number + word for every status (brief §5.1); no text in it starts with "FAIL " (blind b11)."""
    import html as _html
    items = []
    if counts:
        items.append(f'<span class="aj-sb-item"><span class="aj-fail">✕</span><b>{counts["fail"]:,}</b> fail</span>'
                     f'<span class="aj-sb-item"><span class="aj-warn">▲</span><b>{counts["warn"]:,}</b> warn</span>'
                     f'<span class="aj-sb-item"><span class="aj-ok">✓</span><b>{counts["ok"]:,}</b> ok</span>')
    if features is not None:
        items.append(f'<span class="aj-sb-item"><b>{int(features):,}</b> features</span>')
    if deposition:
        items.append(f'<span class="aj-sb-item"><b>{_html.escape(deposition)}</b> deposition (ours)</span>')
    items.append(f'<span class="aj-sb-item">{_html.escape(name)}</span>' if name else
                 '<span class="aj-sb-item">no model</span>')
    items.append(f'<span class="aj-job">{_html.escape(state)}</span>')
    return f'<div class="aj-statusbar" role="status">{"".join(items)}</div>'


# --------------------------------------------------------------------------- #
# v0.6: size-to-fit + widened thin features
# --------------------------------------------------------------------------- #
def fit_for(extents_mm, max_width_um, max_depth_um, max_height_um, separate_height: bool,
            layer_height_um: float):
    """(sizing.FitResult, None) for the app's fit-in-a-box inputs, or (None, message) when no limit is given or the
    fit fails."""
    from ..sizing import FitBox, fit_box
    box = FitBox(max_height_um=max_height_um, max_width_um=max_width_um, max_depth_um=max_depth_um)
    if not box.given():
        return None, "Give at least one limit (max width, depth or height) — or choose another size under Size options."
    try:
        return fit_box(extents_mm, box, float(layer_height_um), separate_height=bool(separate_height)), None
    except ValueError as exc:
        return None, f"Cannot fit: {exc}"


def widen_lines(summary: dict, profile) -> list[str]:
    """Verdict lines (markdown) for widened thin features and the pattern's gaps (summary()["widened"])."""
    wd = (summary or {}).get("widened") or {}
    out: list[str] = []
    lw = profile.line_width_mm * 1000.0
    if wd.get("features"):
        rng = ""
        if wd.get("min_width_um") is not None:
            lo, hi = wd["min_width_um"], wd["max_width_um"]
            rng = f" (≈{lo:.0f} µm)" if hi - lo < 1.0 else f" (≈{lo:.0f}–{hi:.0f} µm)"
        out.append(f":gray[●] **{wd['features']:,} thin feature(s)** on {wd['layers']:,} layer(s){rng} print as one "
                   f"{lw:g} µm trace along their centreline — widened, same layout.")
    if wd.get("thin_walls"):                     # v1.1: thin walls of wider sections
        lo, hi = wd.get("thin_wall_min_width_um"), wd.get("thin_wall_max_width_um")
        rng = "" if lo is None or hi is None else (f" (≈{lo:.0f} µm wide)" if hi - lo < 1.0 else
                                                   f" (≈{lo:.0f}–{hi:.0f} µm wide)")
        n, nl = int(wd["thin_walls"]), int(wd.get("thin_wall_layers") or 0)
        if (summary or {}).get("thin_features", "widen") == "widen":
            out.append(f":gray[●] **{n:,} thin wall(s) of wider sections** on {nl:,} layer(s){rng} print as one "
                       f"{lw:g} µm trace along their middle — no fill or drop reached them; widened, same layout.")
        else:
            out.append(f":orange[▲ **{n:,} thin wall(s) of wider sections skipped**] on {nl:,} layer(s){rng} — "
                       f"narrower than the {lw:g} µm line and not printed (widening is off).")
    if wd.get("thin_walls_lost"):
        out.append(f":orange[▲ **{int(wd['thin_walls_lost']):,} thin wall(s) of wider sections not printed**] "
                   f"({float(wd.get('thin_walls_lost_area_mm2') or 0.0) * 1e6:,.0f} µm²) — no centreline to trace "
                   "(SUBTRACE WARN on their layers).")
    if wd.get("gaps_checked") or wd.get("merged_features"):
        closed, narrow = int(wd.get("gaps_closed") or 0), int(wd.get("gaps_narrowed") or 0)
        nm = int(wd.get("merged_features") or 0)
        if closed or narrow or nm:
            kf = wd.get("keep_gaps_factor")
            mtxt = f", {nm:,} thin features merged (too close for one trace each)" if nm else ""
            out.append(f":orange[▲ **Pattern not kept: {closed:,} gap(s) closed, {narrow:,} narrowed{mtxt}**] — "
                       f"of {int(wd.get('gaps_checked') or 0):,} gaps checked (below the {profile.min_trace_um:g} µm min "
                       f"trace / {profile.clearance_um:g} µm clearance)"
                       + (f"; ×{kf:.3g} this size keeps 95 % of it (est., ours)" if kf else "") + ".")
        else:
            out.append(f":green[✓] Pattern gaps: all {wd['gaps_checked']:,} checked stay open.")
    return out

