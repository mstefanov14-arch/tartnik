"""
ajslice.lisp.emit — AutoLISP emitter.

Encodes the VMTools/AutoLISP fabrication rules::

  R1  one AutoCAD ENTITY == one PRG FEATURE (full shutter cycle). Continuous
      paths -> ONE LWPOLYLINE with bulge vertices; pillar layers -> one Arc each.
  R2  bulge = tan(included_angle/4); +-1 = semicircle.
  R3  no giant (command "._pline" ...) calls; entmake everything; filename ==
      command name; no leading digit; el-make-layer helper; passes via
      ssget + copy; parens balanced.
  R4  pillar arc: 350 deg sweep (10 deg shutter gap), start angle = k*90 deg, k GLOBAL;
      arc centre = absolute XY (never re-centred); layer-first order, row-major
      boustrophedon within a layer.
  R5  10 mm calibration square (single closed LWPOLYLINE) + LABEL text.
  R6  predicted feature count stated in the header (geometry only).

The lab route text, the CALIB_BOX line, the Z-raise datum wording and the band
checklist are module constants so the CLI and run sheets print identical wording.
The emitted ``.lsp`` is pure ASCII (matching the reference ``.lsp`` files in
``fixtures/reference_lsp``); ``to_ascii`` transliterates arrows/dashes/µ/° for the file.
"""
from __future__ import annotations

import math
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..model import BandSpec, BuildPlan, ProcessProfile, Severity, record_names
from ..rules.constraints import (OVERLAP_MIN, lean_angle_deg, lean_z_lookup, overlap_ratio, step_below_critical,
                                 validate_name)

LAYER_COLORS = {"PILLAR": 1, "PATH": 2, "FILL": 5, "OUTLINE": 4, "CALIB_BOX": 3, "LABEL": 6, "REF": 30}

# --------------------------------------------------------------------------- #
# Shared operator wording (ONE place; reused by run sheet, CLI, app, console)
# --------------------------------------------------------------------------- #
#: The lab route. There is no other route to the machine.
LAB_ROUTE = "AutoCAD → APPLOAD → type the command → VMTools extension → .prg"
#: Source of the confirmed first conventions (layer height, Z-raise datum, band checklist).
CHECKPOINT1_SRC = "the maintainer confirmed these defaults on 2026-10-23"
#: Feature-count convention, checkpoint 1 (confirmed as used); the machine behaviour is not verified.
#: v1.6 (M7: the calibration box prints, but the text does not; was "+1 if the CALIB_BOX layer is
#: kept — freeze CALIB_BOX before the VMTools run")
CAL_BOX_LINE = "+1 for the calibration box: it prints (its text does not)"
CAL_BOX_MARKERS = "(the box prints, the text does not; only the user checks the box, by eye)"
NO_CAL_BOX_LINE = "no CALIB_BOX in this file — the predicted count is the whole file"
#: Z-raise datum wording, checkpoint 1 [VERIFY].
Z_RAISE_DATUM = "absolute from the band-1 datum [VERIFY]"
#: Band checklist (wording confirmed as used, 2026-10-23).
#: `<name>`/`Bn` are placeholders — `format_band_checklist(name, n)` fills them in.
BAND_CHECKLIST = ("B1 → Bn in order; origin 0,0 shared, k global, never re-centre. For each band: "
                  "APPLOAD <name>_Bi.lsp → type <name>_Bi → VMTools extension → .prg → confirm feature "
                  "count = predicted → set scan speed → raise Z by the run-sheet value (from the band-1 "
                  "datum) → run.")
BAND_CHECKLIST_MARKER = "(wording confirmed 2026-10-23)"
#: One band file per drawing (blind test 2026-10-23, "could not test"): the copy passes select by layer with
#: ssget "_X" over the WHOLE drawing, and every band uses the same layer names.  Printed next to the
#: checklist (the confirmed sentence itself is unchanged).  AutoCAD behaviour not tested here → [VERIFY].
NEW_DRAWING_LINE = ("Load each band file into a NEW, empty drawing — copy passes select by layer across the whole "
                    "drawing [VERIFY in AutoCAD]")
NEW_DRAWING_LINE_NO_COPY = ("Load each band file into a NEW, empty drawing — no copy pass in this file; entities left "
                            "in the drawing from another band file would still be converted by VMTools "
                            "[VERIFY in AutoCAD]")
#: The strut / pillar arc-radius rule (SPEC v0.2 decision (a)).
ARC_R_RULE = "D/2 clamped to [droplet/2, 3 × droplet/2]"
#: the same rule in the names the user meets (the .lsp header, the run sheet); `ARC_R_RULE` stays in the summary JSON
ARC_R_RULE_NAMED = "D/2 clamped to [arc diameter / 2, 3 × arc diameter / 2]"


def new_drawing_line(passes: int) -> str:
    """NEW_DRAWING_LINE, or its 'no copy pass in this file' form when passes == 1."""
    return NEW_DRAWING_LINE if max(1, int(passes)) > 1 else NEW_DRAWING_LINE_NO_COPY


def format_band_checklist(name: Optional[str] = None, n_bands: Optional[int] = None) -> str:
    """BAND_CHECKLIST with `<name>` and `Bn` filled in (either may be left generic)."""
    s = BAND_CHECKLIST
    if n_bands is not None:
        s = s.replace("B1 → Bn", f"B1 → B{int(n_bands)}", 1)
    if name:
        s = s.replace("<name>", name)
    return s


_ASCII = {"→": "->", "—": "-", "–": "-", "µ": "u", "μ": "u", "°": " deg", "≤": "<=", "≥": ">=", "×": "x",
          "·": "*", "±": "+/-", "Σ": "sum ", "≈": "~", "’": "'", "‘": "'", "“": "'", "”": "'",
          "²": "2", "³": "3", "…": "..."}


def to_ascii(s: str) -> str:
    """Transliterate the glyphs our wording uses, then NFKD-strip accents (é → e);
    anything still non-ASCII → '?'.  The .lsp stays plain ASCII like the reference files."""
    import unicodedata
    for k, v in _ASCII.items():
        s = s.replace(k, v)
    if not s.isascii():
        s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
    return s.encode("ascii", "replace").decode("ascii")


# --------------------------------------------------------------------------- #
# small formatting helpers
# --------------------------------------------------------------------------- #
def _f(x: float, nd: int = 5) -> str:
    return f"{x:.{nd}f}"


def _arc_entmake(cx: float, cy: float, r: float, a0: float, a1: float) -> str:
    return (f'  (entmake (list (cons 0 "Arc") (cons 10 (list {_f(cx)} {_f(cy)} 0)) '
            f'(cons 40 {_f(r)}) (cons 50 {_f(a0)}) (cons 51 {_f(a1)})))')


def _lwpoly_entmake(verts, bulges, closed: bool) -> list[str]:
    L = ['  (entmake (append',
         '    (list (cons 0 "LWPOLYLINE") (cons 100 "AcDbEntity") (cons 100 "AcDbPolyline")',
         f'          (cons 90 {len(verts)}) (cons 70 {1 if closed else 0}))',
         '    (list']
    for i, (x, y) in enumerate(verts):
        b = bulges[i] if i < len(bulges) else 0.0
        L.append(f'      (cons 10 (list {_f(x)} {_f(y)})) (cons 42 {_f(b, 6)})')
    L.append('    )')
    L.append('  ))')
    return L


def _set_layer(name: str) -> str:
    return f'  (command "._-layer" "_s" "{name}" "")'


def _text(x: float, y: float, h: float, s: str) -> str:
    s = to_ascii(s).replace('"', "'").replace("\\", "/")
    return (f'  (entmake (list (cons 0 "Text") (cons 10 (list {_f(x,3)} {_f(y,3)} 0)) '
            f'(cons 40 {_f(h,3)}) (cons 1 "{s}")))')


def _wrap(prefix: str, text: str, width: int = 100, indent: str = ";     ") -> list[str]:
    """Wrap `text` into comment lines: first line starts with `prefix`, the rest with `indent`."""
    return textwrap.wrap(text, width=width, initial_indent=prefix, subsequent_indent=indent,
                         break_on_hyphens=False, break_long_words=False) or [prefix]


# --------------------------------------------------------------------------- #
# print-order helpers
# --------------------------------------------------------------------------- #
def boustrophedon_order(items: list[tuple[float, float, object]], row_bin_mm: float) -> list[object]:
    """items = (x, y, payload). Rows = y bins; even rows L→R, odd rows R→L."""
    if not items:
        return []
    rows: dict[int, list] = {}
    for x, y, pl in items:
        rows.setdefault(int(math.floor(y / row_bin_mm + 1e-9)), []).append((x, y, pl))
    out = []
    for ri, key in enumerate(sorted(rows)):
        row = sorted(rows[key], key=lambda t: t[0], reverse=(ri % 2 == 1))
        out.extend(pl for _, _, pl in row)
    return out


# --------------------------------------------------------------------------- #
# header / label text (shared with dxf.py)
# --------------------------------------------------------------------------- #
def label_lines(plan: BuildPlan, name: str, band: Optional[BandSpec], predicted: int) -> list[str]:
    """The two LABEL-layer Text strings (identical in the .lsp and the optional DXF)."""
    p = plan.profile
    k0 = band.k_start if band else 0
    k1 = band.k_end if band else plan.n_layers
    arc_diameter_um = band.arc_diameter_um if band else p.arc_diameter_um
    speed = band.scan_speed_mm_s if band else p.scan_speed_mm_s
    lab = f"{name}" + (f" | band {band.index} L{k0}-{k1-1}" if band else "") + \
          f" | droplet {arc_diameter_um:.0f}um | speed {speed}mm/s"
    if band:
        lab += f" | Z +{band.z_raise_um:.0f}um"
    return [lab, f"features {predicted} | crit {p.critical_angle_deg:.0f}deg | ORIGIN PRESERVED"]


def _value_source(p: ProcessProfile, field: str) -> str:
    if field in p.user_supplied:
        return "user-supplied"
    note = p.preset_notes.get(field)
    if note:
        return f"preset: {note}"
    return "[ASSUMED: default, not user-supplied]"


def _value_tag(p: ProcessProfile, field: str) -> str:
    """Short source tag for a PROCESS value; the full marker is in the PROVENANCE block."""
    if field in p.user_supplied:
        return "user-supplied"
    if field == "pillar_max_diam_um":
        from ..model import deposit_reads_bead_width
        if deposit_reads_bead_width(p):
            return "= 4 x bead width at one layer, deposit from bead width [ASSUMED] - see PROVENANCE"
        return "= 4 x arc diameter, default [ASSUMED] - see PROVENANCE"
    if field == "line_width_um" and not getattr(p, "line_width_um", None):
        return "= 55/30 x arc diameter, default [ASSUMED]"
    if p.preset_notes.get(field):
        return "preset - see PROVENANCE"
    return "default [ASSUMED]"


def bead_width_text(p: ProcessProfile) -> str:
    """The bead width as the header and the run sheet give it: 'bead width 55 µm', with the table by layer count when
    the preset has one ('bead width 56.3 µm; by layers 1: 56.3, 10: 104, 25: 133, 50: 162 µm')."""
    s = f"bead width {float(p.line_width_mm) * 1000.0:g} µm"
    tab = p.width_table() if hasattr(p, "width_table") else []
    if tab:
        s += "; by layers " + ", ".join(f"{n}: {w:g}" for n, w in tab) + " µm"
    return s


def _deposit_on(p: ProcessProfile) -> bool:
    from ..model import deposit_reads_bead_width
    return deposit_reads_bead_width(p)


def _checks_on(p: ProcessProfile) -> bool:
    from ..model import checks_by_layers
    return checks_by_layers(p)


def _measured(p: ProcessProfile, field: str) -> bool:
    # v1.6.0 (UI review UI-02): a measured preset value stays measured when the user confirms or types it again
    if hasattr(p, "is_measured"):
        return bool(p.is_measured(field))
    return field not in p.user_supplied and str(p.preset_notes.get(field, "")).startswith("measured")


def layer_height_line(p: ProcessProfile) -> str:
    """PROCESS line for the layer height: [ASSUMED] unless it comes from a measured preset (v0.7)."""
    src = "user-supplied" if "layer_height_um" in p.user_supplied else "preset"
    tag = "measured (preset, see PROVENANCE)" if _measured(p, "layer_height_um") else f"[ASSUMED] estimate ({src})"
    line = f";   layer height {p.layer_height_um:.2f} µm {tag} — drives lean angles and the band Z-raise"
    rates = [(k, getattr(p, f)) for k, f in (("pillars", "pillar_drop_um"), ("walls", "path_layer_um"),
                                             ("fills", "fill_layer_um")) if getattr(p, f, None)]
    if rates:
        line += "; per pass: " + ", ".join(f"{k} {v:g} µm" for k, v in rates)
    if getattr(p, "max_lean_step_um", None):
        line += f"; lean step ≤ {p.max_lean_step_um:g} µm per drop"
    return line


def order_line(order: str) -> str:
    if order == "chain":
        return ("order: layer-first; within a layer nearest feature next, each layer starting where the last one "
                "ended (least travel; the last feature of a layer is printed again first on the next)")
    if order == "nearest":
        return ("order: layer-first; within a layer nearest feature next from the corner nearest the plan's lower "
                "left (same start every layer; paths from their nearer end), never longer than the row order")
    return "order: layer-first; within a layer pillars (row-major boustrophedon) then paths"


def starts_lines(plan: BuildPlan, travel: Optional[dict] = None) -> list[str]:
    """The header's words for alternate starts and the lead-in (`lisp.order`; nothing when both are off).  `travel`
    (the file's travel dict) gives the lead-ins' count and length."""
    from .order import LEAD_IN_DEPOSITS, LEAD_IN_MAX_SHARE, drawn_passes
    out = []
    if getattr(plan, "alternate_starts", False):
        out.append("starts: alternate [VERIFY by a print] — on even layers (k = 0, 2, …) every path starts where "
                   "this order starts it, on odd layers an open path from its other end and a closed path from the "
                   "vertex half its length round; the same entities and vertices; pillar Arcs unchanged")
        if drawn_passes(plan):
            out.append(f"copy passes: the {max(1, int(plan.passes))} passes are drawn out one after another (no "
                       "AutoCAD copy) and every layer of every pass is counted, so each pass starts from the other "
                       "end; the same features")
    if getattr(plan, "lead_in", False):
        from ..model import deposit_um
        d = deposit_um(plan.profile)
        n = int((travel or {}).get("lead_ins") or 0)
        mm = float((travel or {}).get("lead_in_mm") or 0.0)
        out.append(f"lead-in [VERIFY by a print]: {n:,} closed path(s) start {LEAD_IN_DEPOSITS * d:g} µm "
                   f"({LEAD_IN_DEPOSITS:g} × the {d:g} µm deposit size) before their seam, on their own path; that "
                   f"stretch prints twice ({mm:,.3f} mm in this file); open paths, and closed paths shorter than "
                   f"{1.0 / LEAD_IN_MAX_SHARE:g} lead-ins, have none")
    return out


def time_line(plan: BuildPlan, band: Optional[BandSpec], travel: dict, predicted: int) -> str:
    """Deposition + travel time of this file (v0.7; ours): path length / scan speed, travel / rapid speed, and the
    shutter cycles counted (their time only when the profile knows it)."""
    from ..pipeline import deposit_length_mm, _fmt_h
    p = plan.profile
    L = deposit_length_mm(plan, band=band)["total_mm"] + float(travel.get("lead_in_mm") or 0.0)
    v = band.scan_speed_mm_s if band else p.scan_speed_mm_s
    vr = float(travel.get("rapid_speed_mm_s") or 0)
    tr = float(travel.get("travel_mm") or 0)
    t_dep = L / v if v > 0 else 0.0
    t_tr = tr / vr if vr > 0 else 0.0
    sc = getattr(p, "shutter_cycle_s", None)
    t_sh = predicted * sc if sc else 0.0
    sh = (f"{predicted:,} shutter cycles x {sc:g} s [ASSUMED baseline] = {_fmt_h(t_sh)}" if sc else
          f"{predicted:,} shutter cycles (time per cycle unknown - not counted)")
    return (f"TIME (ours): deposition {L:,.1f} mm at {v:g} mm/s = {_fmt_h(t_dep)}; travel {tr:,.1f} mm at {vr:g} mm/s "
            f"= {_fmt_h(t_tr)}; {sh}; total ~{_fmt_h(t_dep + t_tr + t_sh)}")


# --------------------------------------------------------------------------- #
# what the file draws (shared by the header, the run sheet and the CLI summary)
# --------------------------------------------------------------------------- #
def _k_range(plan: BuildPlan, band: Optional[BandSpec]) -> tuple[int, int]:
    return (band.k_start, band.k_end) if band else (0, plan.n_layers)


def arc_radius_mm(plan: BuildPlan, col, band: Optional[BandSpec] = None, k: Optional[int] = None) -> float:
    """The radius `emit_lisp` draws for column `col` (mm): `Column.radius_mm` (droplet/2 when unset) — v1.6:
    on layer `k` the column's radius there (`Column.radius_at`) — scaled by band droplet / droplet in a band file
    (fact 6: only ArcR tapers, never XY)."""
    p = plan.profile
    arc_diameter_um = band.arc_diameter_um if band else p.arc_diameter_um
    r_scale = (band.arc_diameter_um / p.arc_diameter_um) if (band and p.arc_diameter_um > 0) else 1.0
    r = col.radius_mm if k is None else col.radius_at(k)
    return (r * r_scale) if r > 0 else arc_diameter_um / 2000.0


def columns_in(plan: BuildPlan, band: Optional[BandSpec] = None) -> list:
    """Columns that draw at least one Arc in the file (whole plan or band)."""
    k0, k1 = _k_range(plan, band)
    return [c for c in plan.columns if any(k0 <= k < k1 for (k, _, _) in c.centers)]


def drawn_arc_radii(plan: BuildPlan, band: Optional[BandSpec] = None) -> Optional[tuple[float, float]]:
    """(min, max) ArcR in mm over the columns this file draws, or None when it draws no Arc."""
    k0, k1 = _k_range(plan, band)
    rs = []
    for c in columns_in(plan, band):                   # v1.6: a column with per-layer radii: each drawn one
        if getattr(c, "radii", None):
            rs += [arc_radius_mm(plan, c, band, k) for (k, _, _) in c.centers if k0 <= k < k1]
        else:
            rs.append(arc_radius_mm(plan, c, band))
    return (min(rs), max(rs)) if rs else None


def format_arc_r(rng: Optional[tuple[float, float]], nd: int = 4) -> str:
    """'0.0300' | '0.0150–0.0300' | 'n/a' (mm, printed like the header)."""
    if rng is None:
        return "n/a"
    lo, hi = (round(rng[0], nd), round(rng[1], nd))
    return f"{lo:.{nd}f}" if lo == hi else f"{lo:.{nd}f}–{hi:.{nd}f}"


def arc_r_rule(plan: BuildPlan, band: Optional[BandSpec] = None) -> str:
    """How the drawn ArcR was chosen, with the band taper factor."""
    p = plan.profile
    if plan.layers:
        lo, hi = p.arc_diameter_um / 2000.0, 1.5 * p.arc_diameter_um / 1000.0
        s = f"rule: {ARC_R_RULE_NAMED} = [{lo:.4f}, {hi:.4f}] mm"
    else:
        s = (f"parametric: radius as generated (default arc diameter / 2 = {p.arc_diameter_um / 2000.0:.4f} mm, "
             "or --radii)")
    if band and p.arc_diameter_um > 0 and abs(band.arc_diameter_um - p.arc_diameter_um) > 1e-12:
        s += (f"; x band arc diameter {band.arc_diameter_um:g}/{p.arc_diameter_um:g} = "
              f"{band.arc_diameter_um / p.arc_diameter_um:.3f} "
              "in this band")
    return s


def _column_steps(plan: BuildPlan, band: Optional[BandSpec] = None
                  ) -> list[tuple[str, int, float, float, float, bool]]:
    """(column id, k, lean deg, step mm, drawn diameter mm, below critical) for every layer-to-layer
    step that lands in the file — the same lean and test as `rules.check_columns` (real slice dz,
    else the layer-height estimate; with a fitted growth range, at the growth the checks judge it at)."""
    p = plan.profile
    k0, k1 = _k_range(plan, band)
    dz = lean_z_lookup(plan, "pillar")
    out = []
    for c in columns_in(plan, band):
        for (ka, xa, ya), (kb, xb, yb) in zip(c.centers, c.centers[1:]):
            if k0 <= kb < k1:
                d = dz(ka, kb)
                out.append((c.id, kb, lean_angle_deg(xb - xa, yb - ya, d),
                            math.hypot(xb - xa, yb - ya) / max(1, kb - ka), 2.0 * arc_radius_mm(plan, c, band, kb),
                            step_below_critical(p, xb - xa, yb - ya, d)))
    return out


def _flag_counts_line(plan: BuildPlan) -> str:
    by: dict[str, dict[str, int]] = {"fail": {}, "warn": {}}
    for f in plan.flags:
        sev = f.severity.value
        if sev in by:
            by[sev][f.code] = by[sev].get(f.code, 0) + 1
    parts = []
    for sev in ("fail", "warn"):
        n = sum(by[sev].values())
        codes = ", ".join(f"{c} {v}" for c, v in sorted(by[sev].items()))
        parts.append(f"{sev.upper()} {n}" + (f" ({codes})" if codes else ""))
    return " | ".join(parts)


def _as_count(v) -> int:
    if v is None:
        return 0
    if isinstance(v, (list, tuple, set, dict)):
        return len(v)
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def slice_report_lines(plan: BuildPlan, band: Optional[BandSpec] = None,
                       slice_report: Optional[dict] = None) -> list[str]:
    """What the slicer dropped / closed / found (ours) — for the header and the run sheet.

    The dropped sub-trace count comes from the plan's layers; the area fraction, the closed sub-trace
    holes and the open-contour count from `slice_report` (= `SliceResult.summary()`) when given."""
    p = plan.profile
    rep = slice_report or {}
    out: list[str] = []
    n_drop = sum(L.dropped_subtrace for L in plan.layers)
    if n_drop:
        k0, k1 = _k_range(plan, band)
        n_here = sum(L.dropped_subtrace for L in plan.layers if k0 <= L.k < k1)
        frac = rep.get("subtrace_area_fraction")
        out.append(f"sub-trace: {n_drop} contour(s) narrower than the {p.min_trace_um:g} µm min trace were DROPPED "
                   "(not printed)" + (f", {frac:.1%} of the sliced contour area" if isinstance(frac, (int, float))
                                      else "")
                   + (f"; {n_here} of them in this file's layers" if band else ""))
    n_holes = _as_count(rep.get("closed_subtrace_holes"))
    if n_holes:
        out.append(f"sub-trace holes: {n_holes} hole(s) narrower than the {p.min_trace_um:g} µm min trace were "
                   "printed over (closed), not drawn")
    n_open = _as_count(rep.get("open_contours"))
    if n_open:
        out.append(f"open contours: {n_open} slice contour(s) could not close (mesh not watertight there) — those "
                   "regions are missing from this file")
    out += list(plan.extra_header)
    return out


def check_lines(plan: BuildPlan, band: Optional[BandSpec] = None, where: str = "in this file") -> list[str]:
    """Rule results (ours): flag counts (whole part), lean vs the critical angle and layer-to-layer
    overlap of the columns drawn `where` (the file, or the band's layers)."""
    p = plan.profile
    out = [f"flags (whole part): {_flag_counts_line(plan)}"]
    steps = _column_steps(plan, band)
    n_cols = len(columns_in(plan, band))
    if n_cols:
        if steps:
            low = sorted({st[0] for st in steps if st[5]})
            min_lean = min(st[2] for st in steps)
            min_ov = min(overlap_ratio(st[3], st[4]) for st in steps)
            # 1.8: a step below the angle is an ANGLE FAIL, a warning (the band of RULES P-4)
            # or passes (its printed drop narrows) — the header names what the checks said
            ang_fail = {f.feature_id for f in plan.flags if f.code == "ANGLE" and f.severity == Severity.FAIL}
            n_fail = sum(1 for cid in low if cid in ang_fail)
            verdict = ("" if not low else " (ANGLE FAIL)" if n_fail == len(low) else
                       f" (ANGLE FAIL on {n_fail}; the rest a warning or within the step by their printed drop)")
            out.append(f"lean: {n_cols} pillar column(s) {where}; min lean {min_lean:.1f}° from the substrate; "
                       f"{len(low)} column(s) below the {p.critical_angle_deg:g}° critical angle"
                       + verdict + (f" — {p.lean_growth_text('pillar')}" if p.lean_growth_text("pillar") else
                                    f" — from the {p.layer_height_um:g} µm layer-height estimate [ASSUMED]"))
            out.append(f"overlap: min layer-to-layer overlap {min_ov:.0%} (linear (d - step)/d with the drawn "
                       f"ArcR; WARN below {OVERLAP_MIN:.0%} [ASSUMED])")
        else:
            out.append(f"lean: {n_cols} single-layer pillar column(s) {where} — no layer-to-layer step")
    else:
        out.append(f"lean: no pillar columns {where}")
    return out


def header_lines(plan: BuildPlan, name: str, *, band: Optional[BandSpec] = None,
                 n_bands: Optional[int] = None, title: Optional[str] = None,
                 n_arcs: int = 0, n_poly: int = 0, n_cols: int = 0, passes: int = 1,
                 predicted: int = 0, slice_report: Optional[dict] = None,
                 travel: Optional[dict] = None, functions: Optional["CommandSplit"] = None,
                 copy_passes: Optional[int] = None) -> list[str]:
    """Comment block for the top of the .lsp (UTF-8 here; emit_lisp makes it ASCII).

    `slice_report` (optional) = `SliceResult.summary()` of a sliced plan: adds the sub-trace area
    fraction, closed sub-trace holes and open contours to the SLICE REPORT block.  `functions` (a command cut by
    `split_command`) adds how many functions the file holds and any step kept whole above the limit.  `copy_passes`
    = the passes the file copies in AutoCAD (`passes` when None; 1 when they are drawn out, `lisp.order`)."""
    from .. import __version__
    p = plan.profile
    k0 = band.k_start if band else 0
    k1 = band.k_end if band else plan.n_layers
    arc_diameter_um = band.arc_diameter_um if band else p.arc_diameter_um
    speed = band.scan_speed_mm_s if band else p.scan_speed_mm_s
    radii = drawn_arc_radii(plan, band)
    n_draw = len(columns_in(plan, band))
    bar = "; " + "=" * 77
    of_n = f" of {n_bands}" if n_bands else ""
    cp = passes if copy_passes is None else copy_passes
    if radii is None:
        arc_line = f";   ArcR n/a — no pillar Arcs in this file ({arc_r_rule(plan, band)})"
    else:
        arc_line = (f";   ArcR {format_arc_r(radii)} mm drawn in this file (min-max over its {n_draw} pillar "
                    f"column(s)); {arc_r_rule(plan, band)}")
    H = [bar, f"; {name}.lsp",
         f"; {title or plan.name}" + (f" — BAND {band.index}{of_n}  (layers {k0}-{k1-1})" if band else ""),
         f"; generated by ajslice {__version__}  |  source: {plan.source_stl or 'parametric'}",
         bar, ";",
         f"; LAB ROUTE: {LAB_ROUTE}",
         f";   this file: APPLOAD {name}.lsp → type {name}, Enter → run the VMTools extension in AutoCAD → .prg",
         ";",
         "; PROCESS:",
         f";   nozzle {p.nozzle_um} ({p.preset_label or 'no preset label'}) | arc diameter {arc_diameter_um:.1f} µm "
         f"(the circle the toolpath draws) | min trace {p.min_trace_um:g} µm ({_value_tag(p, 'min_trace_um')})",
         f";   {bead_width_text(p)} (one trace as printed, {_value_tag(p, 'line_width_um')})"
         + ("; the deposit sizes (thin wall, pillar cutoff) read it" if _deposit_on(p) else ""),
         arc_line,
         layer_height_line(p),
         f";   critical angle {p.critical_angle_deg:g}° from the substrate (90° = vertical), "
         f"{_value_source(p, 'critical_angle_deg')}; ≤ {p.surface_fail_fraction:.0%} of surface below it "
         "still printable (the maintainer's convention)",
         f";   clearance {p.clearance_um:g} µm | leaning clearance {p.leaning_clearance_um:g} µm | "
         f"pillar max diam {p.pillar_max_diam_mm * 1000:g} µm ({_value_tag(p, 'pillar_max_diam_um')})"
         + ("; the checks grow the clearance by the bead width at each layer's stack height" if _checks_on(p) else ""),
         f";   >>> SET VMTOOLS SCAN SPEED: {speed} mm/s <<<   focus ratio {p.focus_ratio}",
         f";   user-supplied values: {', '.join(record_names(p.user_supplied)) if p.user_supplied else 'none'}",
         "; PROVENANCE (values taken from the preset table carry its marker):"]
    H += [f";   {ln}" for ln in p.provenance_lines(named=True)]
    if band:
        H += [";", f"; BAND {band.index}{of_n}  (layers {k0}-{k1-1}):",
              f";   >>> RAISE NOZZLE Z: +{band.z_raise_um:.0f} um <<<  {Z_RAISE_DATUM} "
              f"(= k_start {k0} × layer height {p.layer_height_um:g} µm [ASSUMED]; holds standoff; schedule (ours))",
              ";   *** ABSOLUTE ORIGIN PRESERVED *** all bands share 0,0; k is GLOBAL; never re-centre.",
              f";   arc diameter this band {arc_diameter_um:g} µm (arc radius scales with it; drawn values in PROCESS); "
              "per-column dx unchanged across bands"]
        if band.note:
            H.append(f";   {band.note}")
        base = name[: -len(band.label) - 1] if name.endswith("_" + band.label) else name
        H += _wrap(";   BAND CHECKLIST: ", format_band_checklist(base, n_bands))
        H.append(f";     {BAND_CHECKLIST_MARKER}")
        H += _wrap(";   NEW DRAWING: ", new_drawing_line(cp))
        H.append(f";   run sheet: {base}_runsheet.md")
    elif cp > 1:
        H += [";"] + _wrap("; NEW DRAWING: ", "Load this file into a NEW, empty drawing — copy passes select by "
                                              "layer across the whole drawing [VERIFY in AutoCAD]")
    H += [";", "; ARCHITECTURE (1 AutoCAD entity = 1 PRG feature):",
          f";   pillar layers = ONE Arc each ({p.arc_sweep_deg:g}° sweep = shutter gap), "
          f"start = k*{p.arc_rotation_deg:g}°, k GLOBAL",
          ";   continuous paths = ONE LWPOLYLINE each (bulge vertices)",
          ";   " + order_line(getattr(plan, "order", "rows"))]
    for ln in starts_lines(plan, travel):
        H += _wrap(";   ", ln, width=110, indent=";     ")
    H += [f";   {n_cols} pillar column(s), {n_poly} path(s) in this file, {passes} pass(es)",
          f";   PREDICTED PRG FEATURES: ({n_arcs} arcs + {n_poly} polylines) x {passes} = {predicted}"
          "  (geometry only) (ours)"]
    if plan.cal_box_mm:
        H += [f";   {CAL_BOX_LINE}", f";     {CAL_BOX_MARKERS}"]
    else:
        H.append(f";   {NO_CAL_BOX_LINE}")
    if getattr(plan, "reference_set", None) is not None:       # the reference set: named, counted above
        from ..refset import header_lines as ref_lines
        for ln in ref_lines(plan, name, band):
            H += _wrap(";   ", ln, width=110, indent=";     ")
    if travel is not None:
        H += _wrap(";   ", time_line(plan, band, travel, predicted), width=110, indent=";     ")
    if getattr(plan, "growth", None) and plan.growth.get("applied"):
        from ..slicer.growth import growth_line
        H += _wrap(";   ", growth_line(plan.growth), width=110, indent=";     ")
    if functions is not None:
        H += functions_lines(functions)
    if plan.scale_note:
        H.append(f";   {plan.scale_note}")
    rep = slice_report_lines(plan, band, slice_report)
    if rep:
        H += [";", "; SLICE REPORT (ours - computed by ajslice from the mesh and the inputs above):"]
        for ln in rep:
            H += _wrap(";   ", ln, width=110, indent=";     ")
    H += [";", f"; CHECKS (ours - fabrication rules applied to this plan; lean / SUPPORT use the "
               f"{p.layer_height_um:g} µm layer-height estimate [ASSUMED]):"]
    for ln in check_lines(plan, band):
        H += _wrap(";   ", ln, width=110, indent=";     ")
    H += [";", f"; HOW TO RUN: AutoCAD → APPLOAD this file → type {name}, Enter → VMTools extension → .prg."
               "   UNITS: millimetres.", bar, ""]
    return H


_PRED_RE = re.compile(r"PREDICTED PRG FEATURES: \((\d+) arcs \+ (\d+) polylines\) x (\d+) = (\d+)")


def header_predicted_features(text: str) -> int:
    """The predicted feature count printed in an emitted .lsp header (geometry only)."""
    m = _PRED_RE.search(text)
    if not m:
        raise ValueError("no 'PREDICTED PRG FEATURES' line in this .lsp header")
    return int(m.group(4))


# --------------------------------------------------------------------------- #
# large commands: cut into parts the command calls in order
# --------------------------------------------------------------------------- #
#: The most calls (opening parentheses of code) one function of the .lsp may hold. [ASSUMED] = the size that loaded:
#: AutoCAD refused one command function of 84,468 calls at load ("; error: bad argument value: does not fit in word:
#: 65536"); the same file cut into functions of at most 6,000 calls loaded and drew (2026-11-14), and
#: so did two 1.6.0 sweeps of about 89,000 calls cut the same way (2026-11-20). A 28,435-call function loaded too; the
#: limit itself lies somewhere between and is not measured.
MAX_CALLS_PER_FUNCTION = 6000

_NOT_CODE = re.compile(r'"(?:\\.|[^"\\\n])*"|;[^\n]*')


def count_calls(text: str) -> int:
    """Opening parentheses of code in `text` (inside strings and `;` comments they are not calls)."""
    return _NOT_CODE.sub("", text).count("(")


@dataclass
class CommandSplit:
    """How a command over `MAX_CALLS_PER_FUNCTION` is written: `parts[i]` = the indices of the body units in part
    i + 1 (in order); `part_calls[i]` its calls (the `defun` included); `oversize` = (part number, what the step
    draws, its calls) for a single step larger than the limit, which stays whole in a part of its own."""
    name: str
    parts: list
    part_calls: list
    oversize: list
    command_calls: int
    unsplit_calls: int
    limit: int

    def part_name(self, i: int) -> str:
        return f"{self.name}-part-{i:03d}"

    @property
    def n_functions(self) -> int:
        return len(self.parts)


def split_command(units: list, name: str, tail_calls: int = 3,
                  limit: Optional[int] = None) -> Optional[CommandSplit]:
    """The one place that decides whether the command `c:<name>` is cut, and where.

    `units` = the command's body as (lines, what it draws) in order: one top-level form each, or one comment or blank
    line. None when the whole command (its `defun`, the units and `tail_calls` for the closing princ lines) holds at
    most `limit` calls: the file is written as one function, as before. Otherwise the units are packed in order into
    parts of at most `limit` calls each (a part's `defun` counts 2); comment and blank lines go with the form after
    them; a single form larger than the limit is never cut (one entity is one feature) and sits alone in its part."""
    limit = int(limit or MAX_CALLS_PER_FUNCTION)
    calls = [count_calls("\n".join(lines)) for lines, _ in units]
    unsplit = sum(calls) + tail_calls + 2
    if unsplit <= limit:
        return None
    chunks, cur = [], []
    for i, c in enumerate(calls):
        cur.append(i)
        if c:
            chunks.append(cur)
            cur = []
    if cur:
        if chunks:
            chunks[-1] = chunks[-1] + cur
        else:
            chunks.append(cur)
    budget = limit - 2
    parts, part_calls, oversize = [], [], []
    cur, n = [], 0
    for ch in chunks:
        c = sum(calls[i] for i in ch)
        if cur and n + c > budget:
            parts.append(cur)
            part_calls.append(n + 2)
            cur, n = [], 0
        cur = cur + ch
        n += c
        if c > budget:
            big = max(ch, key=lambda i: calls[i])
            oversize.append((len(parts) + 1, units[big][1] or "one drawing step", calls[big]))
    if cur:
        parts.append(cur)
        part_calls.append(n + 2)
    command = len(parts) + tail_calls + 2
    if command > limit:
        raise ValueError(f"{name}: {len(parts):,} parts are too many for one command of at most {limit:,} calls")
    return CommandSplit(name, parts, part_calls, oversize, command, unsplit, limit)


def _command_lines(units: list, tail: list[str], name: str, split: Optional[CommandSplit]) -> list[str]:
    """The command's lines: one `(defun c:<name> …)`, or its parts then the command that calls them in order."""
    if split is None:
        out = [f"(defun c:{name} ( / )"]
        for lines, _ in units:
            out += lines
        return out + tail + [")"]
    out: list[str] = []
    for i, idx in enumerate(split.parts, 1):
        out.append(f"(defun {split.part_name(i)} ( / )")
        for j in idx:
            out += units[j][0]
        out += [")", ""]
    out.append(f"(defun c:{name} ( / )")
    out += [f"  ({split.part_name(i)})" for i in range(1, split.n_functions + 1)]
    return out + tail + [")"]


def functions_lines(split: CommandSplit) -> list[str]:
    """The header's words for a cut command (ASCII-safe after `to_ascii`)."""
    n = split.n_functions
    out = _wrap(";   ", f"FUNCTIONS: the command {split.name} is written as {n} parts it calls in order "
                       f"({split.part_name(1)} to {split.part_name(n)}), each at most {split.limit:,} calls "
                       f"(opening parentheses of code) [ASSUMED: AutoCAD refused one function of 84,468 calls at "
                       f"load, 'does not fit in word: 65536'; cut into functions of at most 6,000 calls the same "
                       f"drawing loaded]; the largest part holds {max(split.part_calls):,} calls, the command "
                       f"{split.command_calls:,}; one function would hold {split.unsplit_calls:,}. Same entities, "
                       f"order and layers as one function; type {split.name} as before.", width=110,
                indent=";     ")
    if split.oversize:
        shown = "; ".join(f"{split.part_name(p)}: {what} ({c:,} calls)" for p, what, c in split.oversize[:5])
        more = f"; and {len(split.oversize) - 5:,} more" if len(split.oversize) > 5 else ""
        out += _wrap(";   ", f"LARGER THAN {split.limit:,} CALLS, kept whole (one entity is one feature and is not "
                              f"cut): {len(split.oversize):,} step(s) - {shown}{more}", width=110, indent=";     ")
    return out


# --------------------------------------------------------------------------- #
# emitter
# --------------------------------------------------------------------------- #
@dataclass
class EmitResult:
    path: Path
    text: str
    n_arcs: int
    n_polylines: int
    n_entities_per_pass: int
    passes: int
    predicted_features: int
    k_start: int
    k_end: int
    band: Optional[BandSpec] = None


def emit_lisp(plan: BuildPlan, out_dir: Path | str, *, name: Optional[str] = None,
              band: Optional[BandSpec] = None, title: Optional[str] = None,
              n_bands: Optional[int] = None, slice_report: Optional[dict] = None,
              start_xy: Optional[tuple] = None) -> EmitResult:
    """Write one .lsp file.  If `band` is given only layers k_start..k_end are
    emitted, with global k kept for rotation and absolute XY (origin preserved).
    `n_bands` only labels the header ("BAND 2 of 4").  `slice_report` (optional,
    `SliceResult.summary()`) adds the slicer's drop / hole counts to the header."""
    p: ProcessProfile = plan.profile
    name = name or plan.name
    probs = validate_name(name)
    if probs:
        raise ValueError("; ".join(probs))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.lsp"

    k0 = band.k_start if band else 0
    k1 = band.k_end if band else plan.n_layers
    # Band taper scales every column radius by the same factor (`arc_radius_mm`), so grids with
    # deliberately different diameters (VERTICAL_DIAM_ARRAY) keep their ratios.
    # XY is never touched: per-column dx stays constant across bands (fact 6).
    speed = band.scan_speed_mm_s if band else p.scan_speed_mm_s
    sweep = math.radians(p.arc_sweep_deg)
    rot = math.radians(p.arc_rotation_deg)
    passes = max(1, plan.passes)

    cols_active = [c for c in plan.columns if c.k_end > k0 and c.k_start < k1]
    paths_active = [pf for pf in plan.paths if k0 <= pf.k < k1]
    n_arcs = sum(max(0, 1 + int(c.extra_drops.get(k, 0))) for c in cols_active for (k, _, _) in c.centers
                 if k0 <= k < k1)
    n_poly = len(paths_active)
    ents = n_arcs + n_poly
    predicted = ents * passes

    # v0.7: the print order (lisp.order) — computed first, the header reports its travel
    from .order import drawn_passes, layer_entities, plan_start, seq_layer, tour_cache
    by_k: dict = {}
    for pf in paths_active:
        by_k.setdefault(pf.k, []).append(pf)
    order = getattr(plan, "order", "rows") or "rows"
    # `start_xy` (optional, mm): the corner every layer's order starts from, when it is not this plan's own lower-left
    # (`plan_start`) — a multi-material segment file ordered from the whole model's corner (Tartnik 1.7a A8)
    start = plan_start(plan) if start_xy is None else (float(start_xy[0]), float(start_xy[1]))
    pos = start
    cache = tour_cache(plan)
    layers_out = []
    travel = 0.0
    # alternate starts with copy passes: every pass drawn out (`lisp.order.drawn_passes`), its layers counted on
    reps = passes if drawn_passes(plan) else 1
    lead_on = bool(getattr(plan, "lead_in", False))
    lead_mm, n_lead = 0.0, 0
    pass_of = []                            # the drawn pass of each entry of `layers_out`
    for r in range(reps):
        for k in range(k0, k1):
            lp = by_k.get(k, [])
            if not lp and not any(c.center_at(k) is not None for c in cols_active):
                continue
            if reps > 1:
                ents_k, t, pos = layer_entities(plan, k, band, order=order, paths=lp, start=start, pos=pos,
                                                cache=cache, seq_k=seq_layer(k, k0, k1, passes, r))
            else:
                ents_k, t, pos = layer_entities(plan, k, band, order=order, paths=lp, start=start, pos=pos,
                                                cache=cache)
            travel += t
            layers_out.append((k, ents_k, f"k={k}" if reps == 1 else f"k={k} pass {r + 1}"))
            pass_of.append(r)
            if lead_on:
                for e in ents_k:
                    if e.lead_in_mm > 0.0:
                        lead_mm += e.lead_in_mm
                        n_lead += 1
    copies = passes // reps
    ref = getattr(plan, "reference_set", None)
    if ref is not None:                     # the reference set at the end of each of the file's layers, counted
        # (merge of 1.9 A2e and A3g: with drawn-out passes the set goes into every drawn pass; the count added is one
        # pass's, as `predicted` is one pass's entities times the passes; the travel is the merged layers' own)
        from ..refset import merge_layers
        merged, travel, ref_arcs, ref_poly = [], 0.0, 0, 0
        for r in range(reps):
            part = [(k, e) for (k, e, _lab), rr in zip(layers_out, pass_of) if rr == r]
            m, t_r, ref_arcs, ref_poly = merge_layers(plan, band, part, start)
            travel += t_r
            merged.extend((k, e, f"k={k}" if reps == 1 else f"k={k} pass {r + 1}") for k, e in m)
        layers_out = merged
        n_arcs += ref_arcs
        n_poly += ref_poly
        ents = n_arcs + n_poly
        predicted = ents * passes
    travel_info = {"order": order, "travel_mm": travel * copies, "rapid_speed_mm_s": float(p.rapid_speed_mm_s or 0)}
    if lead_on:
        travel_info.update(lead_in_mm=lead_mm * copies, lead_ins=n_lead * copies)

    # ---------------- body ----------------
    # The command's body is collected as units (one top-level form, or one comment / blank line, each a list of
    # lines) so `_command_lines` can cut a large command into parts without touching what it draws.
    U: list[tuple[list[str], str]] = [([""], "")]
    layer_names = []
    for c in cols_active:
        if c.layer_name not in layer_names:
            layer_names.append(c.layer_name)
    for pf in paths_active:
        if pf.layer_name not in layer_names:
            layer_names.append(pf.layer_name)
    if ref is not None:                     # its own layer; the copy passes copy it with the file's geometry
        from ..refset import REF_LAYER
        layer_names.append(REF_LAYER)
    def one(line: str, what: str = "") -> None:
        U.append(([line], what))

    for ln in layer_names:
        col = LAYER_COLORS.get(ln.split("_")[0], 1)
        one(f'  (el-make-layer "{ln}" {col})')
    one('  (el-make-layer "CALIB_BOX" 3)')
    one('  (el-make-layer "LABEL" 6)')
    one("")

    if plan.cal_box_mm:
        h = plan.cal_box_mm / 2.0
        # v1.6 (M7): the box prints, its text does not (was "1 feature if kept; freeze CALIB_BOX before the VMTools run")
        one(f"  ; calibration square {plan.cal_box_mm:g} mm - one closed polyline (1 feature: it prints,"
            " its text does not)")
        one(_set_layer("CALIB_BOX"))
        U.append((_lwpoly_entmake([(-h, -h), (h, -h), (h, h), (-h, h)], [0, 0, 0, 0], True), "the calibration box"))
        one("")

    one(_set_layer("LABEL"))
    lab1, lab2 = label_lines(plan, name, band, predicted)
    ybase = -(plan.cal_box_mm / 2.0 + 0.5) if plan.cal_box_mm else -0.5
    xlab = -4.8 if plan.cal_box_mm else 0.0
    one(_text(xlab, ybase, 0.25, lab1))
    one(_text(xlab, ybase - 0.35, 0.25, lab2))
    one("")

    one("  ; ---- geometry: layer-first, k GLOBAL ----")
    cur_layer = None
    for k, ents_k, label in layers_out:
        if not ents_k:
            continue
        one(f"  ; {label}")
        for e in ents_k:
            if e.layer_name != cur_layer:
                one(_set_layer(e.layer_name)); cur_layer = e.layer_name
            if e.kind == "arc":
                one(_arc_entmake(e.cx, e.cy, e.r, e.a0, e.a1), f"k={k} Arc on {e.layer_name}")
            else:
                U.append((_lwpoly_entmake(e.vertices, e.bulges, e.closed),
                          f"k={k} polyline of {len(e.vertices):,} vertices on {e.layer_name}"))
    one("")

    if passes > 1 and reps == 1:
        one(f"  ; repeat passes: copy every geometry entity {passes-1}x onto itself")
        # one unit: the selection and the copies stay in the same function
        U.append((['  (setq ss (ssget "_X" (list (cons -4 "<OR")' +
                   "".join(f' (cons 8 "{ln}")' for ln in layer_names) + ' (cons -4 "OR>"))))',
                   f"  (repeat {passes-1}",
                   '    (command "._copy" ss "" (list 0.0 0.0 0) (list 0.0 0.0 0))',
                   "  )"], "the copy passes"))
        one("")

    one('  (command "._-layer" "_s" "0" "")')
    tail = [f'  (princ "\\n{name} complete. predicted features {predicted}")']
    if band:
        tail.append(f'  (princ "\\n  >>> SCAN SPEED {speed} mm/s | RAISE Z +{band.z_raise_um:.0f} um '
                    'from the band-1 datum <<<")')
    tail.append("  (princ)")

    split = split_command(U, name, tail_calls=count_calls("\n".join(tail)))
    H = header_lines(plan, name, band=band, n_bands=n_bands, title=title, n_arcs=n_arcs, n_poly=n_poly,
                     n_cols=len(cols_active), passes=passes, predicted=predicted, slice_report=slice_report,
                     travel=travel_info, functions=split, copy_passes=None if reps == 1 else 1)
    B = ["(defun el-make-layer (lname lcolor / )",
         '  (command "._-layer" "_n" lname "_c" (itoa lcolor) lname "")',
         ")",
         ""]
    B += _command_lines(U, tail, name, split)
    B.append("")
    B.append(f"; End of {name}.lsp")

    # ';|' would open an AutoLISP block comment — never let header text produce one.
    text = to_ascii("\n".join(H + B) + "\n").replace(";|", "; |")
    bal = check_parens(text)
    if bal != 0:
        raise RuntimeError(f"paren imbalance {bal} in {name}")
    path.write_text(text, encoding="ascii")
    return EmitResult(path, text, n_arcs, n_poly, ents, passes, predicted, k0, k1, band)


# --------------------------------------------------------------------------- #
# verification helpers (used by golden tests)
# --------------------------------------------------------------------------- #
def check_parens(text: str) -> int:
    """Return open-minus-close, ignoring comments and strings.

    Each line is read in runs between its quote and semicolon characters (`str.find` / `str.count`) instead of one
    character at a time: the same count, the same string state carried from line to line."""
    depth = 0
    in_str = False
    for line in text.splitlines():
        if not in_str and '"' not in line and ';' not in line:
            depth += line.count('(') - line.count(')')
            continue
        i, n = 0, len(line)
        while i < n:
            if in_str:
                j = line.find('"', i)
                if j < 0:
                    break
                in_str = False
                i = j + 1
            else:
                q, c = line.find('"', i), line.find(';', i)
                j = n if q < 0 and c < 0 else (q if c < 0 else (c if q < 0 else min(q, c)))
                depth += line.count('(', i, j) - line.count(')', i, j)
                if j == n or line[j] == ';':
                    break
                in_str = True
                i = j + 1
    return depth


def count_entities(text: str) -> dict[str, int]:
    return {
        "Arc": len(re.findall(r'\(cons 0 "Arc"\)', text)),
        "LWPOLYLINE": len(re.findall(r'\(cons 0 "LWPOLYLINE"\)', text)),
        "Circle": len(re.findall(r'\(cons 0 "Circle"\)', text)),
        "Text": len(re.findall(r'\(cons 0 "Text"\)', text)),
        "copies": sum(int(m) for m in re.findall(r'\(repeat (\d+)\n\s*\(command "\._copy"', text)),
    }


def command_name(text: str) -> Optional[str]:
    m = re.search(r"\(defun c:([A-Za-z0-9_]+)", text)
    return m.group(1) if m else None
