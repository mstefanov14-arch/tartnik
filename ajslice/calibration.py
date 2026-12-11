"""
ajslice.calibration — a calibration coupon for your ink on the AJ300, and the fit that turns its measurements into a
measured preset (v0.5.2, process rule).

process rule: "is there anyway we can have a preloaded template 'Calibration File' for users to run with their
ink on the machine, to help define line thickness, layer thickness, etc.? Droplet diameter is difficult to capture
exactly, but the more physical parameters should be doable."  19:30: measured with "SEM or Keyence"; the print
"should be relatively quick … no more than half an hour to an hour".

The coupon (one .lsp, layer-first like every ajslice plan; µm values below at the 300 µm preset, ours):
    L  line-width lines      3 single-layer straight lines, 1.5 mm               → printed line width
    W  wall ladder           single-trace walls 0.6 mm long, N = 10/25/50/100 layers → wall height per layer
    P  pillar ladder         single pillars of N = 25/50/100/200 drops (one Arc per layer) → height per drop, diameter
    D  pad ladder            Ø 0.4 mm spiral pads, N = 4/8/16 layers → pad thickness per layer; v1.0: the spiral
                             pitch is "auto" (dense in the coverage model — process rule: "Battery pads should
                             end up a fully 2D Dense circle"; v0.5–v0.8: 100 µm, the group's pad style)
    Q  pad pitch row (v1.0)  Ø 0.4 mm spiral pads at 40/50/60/80/100 µm per turn, 1 and 4 layers → the largest pitch
                             that still prints a dense pad (`pad_pitch_um`, the pads' "auto" pitch)
    G  gap comb              pairs of 0.8 mm lines, 10 layers, edge gaps 30/45/60/75/90/120 µm → clearance
    A  angle sweep           single leaning pillars at 90/70/60/50/40/30°, 100 layers → critical angle
    M  orientation mark      an L at the lower-left corner (find feature 1 under the microscope)
v1.6 (work-package, process rule: M2 "Go ahead with the ledge coupon", M5 "The coupons wall ladder, correct.", M6 "Go
ahead", M1 "this arc can change ink to ink, and is why we have a calibration file"): four rows added ABOVE the angle
sweep (every 1.5 row keeps its ids, place, sheet lines and columns — process rule; `v16_rows=False` gives the
1.5 rows only).  Since 2026-11-11 (maintainer: AutoCAD "error 65536" on the coupon; its cause is one command function of too many
calls, not the file's size — the writer now cuts it into parts, `lisp.emit.MAX_CALLS_PER_FUNCTION`) the pad spirals are
drawn in 30° arcs (`generators.PAD_SPIRAL_STEP_DEG`, ≤ 61 vertices a polyline); same features, same sheet:
    S  wall ladder by layers ONE single-trace wall in steps of 50 / 25 / 10 layers, read at each step → the width at
                             each layer count, side by side on one wall (line_width_by_layers)
    T  tall gap comb         pairs of lines like G, 50 layers, edge gaps 1 / 1.5 / 2 / 2.5 × the preset's clearance
                             → the clearance at 50 layers (clearance_um, clearance_layers = 50)
    R  Arc stroke row        single pillars of ArcR droplet/2 … 3·droplet/2 (15 / 22.5 / 30 / 37.5 / 45 µm at 30 µm),
                             25 drops → printed diameter → arc_stroke_um (printed diameter − 2·ArcR + droplet)
    E  ledges                single-trace walls (E…w) shifted sideways, and pillars (E…p) whose drop grows, by one jut
                             at half height (20 layers); juts = LEDGE_JUT_STEPS × the preset's allowed step (2 / 4 / 7 /
                             10 / 15 / 20 µm at preset 300) → the largest ledge that stood (flat_ledge_um)
Default: ≈ 370 mm of path ≈ 25 min of deposition at 0.25 mm/s (ours), ≈ 1,340 features (shutter cycles, not timed —
at ~1 s each `[ASSUMED]` the print stays within the hour).  Expected flags: the angle columns below your critical
angle FAIL (ANGLE) and the gap comb's narrow pairs are closer than the clearance — the coupon is made to find those
limits.

The measurement sheet (CSV) has one row per measurement; fill the `measured` column (µm, °, or yes / no) and feed it
to `fit()` (CLI `ajslice calibrate-fit`, or the app's Calibrate panel).  Layer heights are least-squares slopes of
height vs N (the intercept = the first-layer offset); clearance = the smallest gap that stayed open with every wider
one open; critical angle = the smallest angle whose column stood with every steeper one standing.  The droplet diameter
is NOT fitted (maintainer: hard to capture) — the pillar diameter is reported for reference.
"""
from __future__ import annotations

import csv
import datetime as _dt
import io
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

from .model import BuildPlan, Column, PathFeature, ProcessProfile
from .rules.constraints import dx_for_angle

#: defaults (ours, [ASSUMED] — chosen for a ≤ ~30 min deposition with the 300 µm preset; every one is a parameter).
#: v0.7 (user/process NMC coupon, 2026-10-28): finer gap comb (60–75 µm was the NMC limit) with 0.4 mm lines (half the
#: deposition), finer angle sweep around the measured 1.2 µm-per-drop limit, the tallest pillar = the 90° reference
#: (an A90 column duplicated it), pad outline + spiral as one path, and a compact height-sorted layout.
#: v1.0 (process rule): the pad ladder's pitch "auto" (dense; "group" = the v0.5–v0.8 100 µm, or a number in mm —
#: `pad_pitch_mm` given explicitly also sets it), and the pad PITCH row (Q) at `pitch_um` × `pitch_layers`.
#: v1.6 (work-package): the ledge row's juts as multiples of the preset's allowed step (layer height / tan critical): one
#: under the step (stands by the angle — the row's control), two inside D5's WARN band (1–3 steps), three past its FAIL
#: edge.  At preset 300 (2.38 µm step) they are the 2 / 4 / 7 / 10 / 15 / 20 µm of the plan (M2: "ledges of 2–20 µm");
#: scaled from the step so every ink gets the same straddle of the band [ASSUMED] (ours)
LEDGE_JUT_STEPS = (0.84, 1.68, 2.94, 4.2, 6.3, 8.4)
#: v1.6 (work-package): the Arc stroke row's ArcR as multiples of the droplet — the whole Arc clamp, droplet/2 … 3·droplet/2
#: (15–45 µm at 30 µm, the plan's "ArcR 15 / 22.5 / 30 / 37.5 / 45 µm")
ARC_R_DROPLETS = (0.5, 0.75, 1.0, 1.25, 1.5)
#: v1.6 (work-package): the tall gap comb's edge gaps as multiples of the preset's clearance: from the gap that stayed open
#: at 10 layers up to 2.5 × it — brackets the predicted 50-layer clearance at every preset (300: 60 µm with no width
#: table, ≈ 118 µm if its walls widen as NMC's; 300-LFP / 300-NMC: 133 µm from NMC's +58 µm width growth, ours) in 4
#: pairs, so the 50-layer comb (400 features) keeps the coupon under an hour [ASSUMED] (ours)
TALL_GAP_CLEARANCES = (1.0, 1.5, 2.0, 2.5)
#: v1.6 (work-package): the rows' y (mm), above the angle sweep (A at 0.6): the 50-layer rows next to the tall cluster, then
#: the 25-layer Arc row, then the 20-layer ledges (walls, and the pillars a sub-row above)
V16_ROW_Y_MM = dict(S=1.25, T=1.55, R=2.25, E=2.65, Ep=3.05)
#: v1.6 (work-package): the new rows by the letter of their ids, and the groups their features carry: the Arc row (R…) and the
#: pillar ledges (E…p) are group "pillar" — single drop columns, which the photo calibration (`calib_images`) draws and
#: locates as the pillars they are; the 1.5 ids start with L, W, P, D, Q, G, A or M
V16_GROUPS = {"S": ("ladder",), "T": ("tallgap",), "R": ("pillar",), "E": ("ledge", "pillar")}


def v16_row(fid, group=None) -> Optional[str]:
    """v1.6 (work-package): the new row a feature belongs to — "S", "T", "R" or "E" — or None for a 1.5 row."""
    k = str(fid or "").strip()[:1]
    if k not in V16_GROUPS or (group is not None and str(group).strip() not in V16_GROUPS[k]):
        return None
    return k
DEFAULTS = dict(line_len_mm=1.5, n_lines=3, wall_layers=(10, 25, 50, 100), wall_len_mm=0.6,
                pillar_drops=(25, 50, 100, 200), pillar_reps=1, pad_layers=(4, 8, 16), pad_dia_mm=0.4,
                pad_pitch_mm=0.100, gap_um=(30, 45, 60, 70, 80, 90, 105, 120), gap_layers=10, gap_len_mm=0.4,
                angles_deg=(80, 70, 60, 55, 50, 40, 30), angle_layers=100, spacing_mm=0.5,
                pad_pitch="auto", pitch_um=(40, 50, 60, 80, 100), pitch_layers=(1, 4),
                # v1.6 (work-package): the four new rows (False = the 1.5 rows only); juts / gaps in µm override the
                # multiples (None = from the preset)
                v16_rows=True, ledge_steps=LEDGE_JUT_STEPS, ledge_um=None, ledge_layers=20, ledge_len_mm=0.25,
                arc_r_droplets=ARC_R_DROPLETS, arc_layers=25, ladder_layers=(10, 25, 50), ladder_step_mm=0.25,
                tall_gap_um=None, tall_gap_clearances=TALL_GAP_CLEARANCES, tall_gap_layers=50, tall_gap_len_mm=0.25)
#: the row of each group in the v0.7 layout (y of the row's base line, mm; origin = the lower-left of the pillar row).
#: Rows sorted by how many layers they print: the tall features (pillars, angle sweep, the tallest walls) sit
#: together, so the late layers — where only they are left — need almost no travel (process rule: "pillars should
#: probably be nearby, and similar layer heights near each other to limit tool pathing times").
#: v1.0: the pad pitch row Q (its tallest layer count at Q, the next one 0.5 mm below) between the comb and the lines.
ROW_Y_MM = dict(A=0.6, P=0.0, W=-0.6, D=-1.5, G=-2.6, Q=-3.05, L=-4.05)
#: v1.0: the pitch row's sub-rows (one per layer count) are this far apart (mm) (ours)
Q_SUBROW_MM = 0.5
SHEET_COLUMNS = ["feature_id", "group", "n_layers", "design", "measure", "unit", "measured", "notes"]
#: angle columns: x pitch = max(spacing, the column's drift + this gap) [ASSUMED] (ours)
ANGLE_GAP_MM = 0.35
#: walls / pads: the gap between neighbours in their row [ASSUMED] (ours)
ROW_GAP_MM = 0.4


#: the angle sweep around a known lean-step limit: these multiples of the limit per drop (v0.7) [ASSUMED] (ours)
SWEEP_STEP_FACTORS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


def sweep_around_step(profile: ProcessProfile) -> tuple[float, ...]:
    """Design angles (° from the substrate, to 0.5°) whose lateral step per drop is SWEEP_STEP_FACTORS × the profile's
    measured limit — rounded UP (steeper), so a column never steps more than its factor (the ×1.0 column sits at or
    just inside the limit and stands).  The coupon prints one drop per layer and turns an angle into a step with the
    LAYER height, so the angles are computed with it (= the pillar drop on the measured preset)."""
    h = float(profile.layer_height_um)
    lim = float(profile.max_lean_step_um)
    out = []
    for f in SWEEP_STEP_FACTORS:
        a = math.degrees(math.atan2(h, f * lim))
        out.append(min(90.0, math.ceil(a * 2.0 - 1e-9) / 2.0))
    return tuple(sorted(set(out), reverse=True))


@dataclass
class CouponFeature:
    id: str
    group: str                 # "line" | "wall" | "pillar" | "pad" | "gap" | "angle" | "mark"; v1.6 (work-package): "ladder" |
                               # "tallgap" | "ledge" (walls), and "pillar" for the Arc row and the pillar ledges
    n: int                     # layers (drops for pillars)
    xy_mm: tuple[float, float]
    design: str = ""           # what was designed (e.g. "gap 30 µm", "lean 60°")
    value: Optional[float] = None    # the designed number (gap µm, angle °)


def coupon(profile: ProcessProfile, *, name: str = "Calibration_Coupon", **kw) -> tuple[BuildPlan, list[CouponFeature]]:
    """The calibration coupon as a BuildPlan (mm) + its feature list.  v0.7 layout: rows sorted by layer count — angle
    sweep and pillars on top, then walls, pads, gap comb, lines; the L mark at the lower-left corner.  Printed in the
    nearest-neighbour order (`lisp.order`).  v1.0: the pad ladder's pitch is "auto" (`pad_pitch`), a pad PITCH row
    (Q: `pitch_um` × `pitch_layers`) sits between the gap comb and the lines, and `plan.design` holds what every layer
    is meant to cover (the coverage overlay)."""
    p = dict(DEFAULTS)
    unknown = set(kw) - set(p)
    if unknown:
        raise TypeError(f"coupon(): unknown parameter(s) {sorted(unknown)}")
    p.update({k: v for k, v in kw.items() if v is not None})
    if kw.get("pad_pitch_mm") is not None and kw.get("pad_pitch") is None:
        p["pad_pitch"] = float(kw["pad_pitch_mm"])        # the v0.5–v0.8 keyword: a fixed pitch
    if kw.get("angles_deg") is None and profile.max_lean_step_um:
        # v0.7: a profile that already knows its lean-step limit gets a sweep around it (×0.5 … ×2 the limit per drop)
        p["angles_deg"] = sweep_around_step(profile)
    for key in ("wall_layers", "pillar_drops", "pad_layers", "angle_layers", "gap_layers", "n_lines", "pillar_reps",
                "pitch_layers") + (("arc_layers", "ladder_layers", "tall_gap_layers") if p["v16_rows"] else ()):
        vals = p[key] if isinstance(p[key], (list, tuple)) else [p[key]]
        if any(int(v) < 1 for v in vals):
            raise ValueError(f"coupon(): {key} must be ≥ 1 (got {p[key]})")
    if p["v16_rows"] and int(p["ledge_layers"]) < 2:
        raise ValueError(f"coupon(): ledge_layers must be ≥ 2 (a ledge at half height; got {p['ledge_layers']})")
    S = float(p["spacing_mm"])
    lw = profile.line_width_mm
    plan = BuildPlan(name=name, profile=profile, passes=1, cal_box_mm=None, order="nearest")
    feats: list[CouponFeature] = []

    def wall(fid, k, pts, kind="wall"):
        plan.paths.append(PathFeature(k=k, kind=kind, vertices=[tuple(map(float, q)) for q in pts],
                                      bulges=[0.0] * len(pts), closed=False, layer_name="CAL_" + fid[0], id=f"{fid}_k{k}"))

    # P: pillar ladder, tallest first (one Arc per layer, droplet / 2 radius, no lean)
    na = int(p["angle_layers"])
    col = 0
    pillar_ns = sorted((int(n) for n in p["pillar_drops"]), reverse=True)
    for n in pillar_ns:
        for r in range(int(p["pillar_reps"])):
            fid = f"P{n}" + ("" if int(p["pillar_reps"]) == 1 else "abcdefghij"[r])
            x, y = col * S, ROW_Y_MM["P"]
            plan.columns.append(Column(id=fid, centers=[(k, x, y) for k in range(n)], radius_mm=profile.arc_r_mm,
                                       base_xy=(x, y), layer_name="CAL_P"))
            ref = " — also the 90° reference of the angle sweep" if n == na and r == 0 else ""
            feats.append(CouponFeature(fid, "pillar", n, (x, y), f"pillar, {n} drops{ref}"))
            col += 1
    # A: angle sweep — single leaning pillars, drift in +x, steepest first; the 90° column only when no pillar has
    # the sweep's height (a vertical pillar of `angle_layers` drops IS the 90° column)
    angles = sorted((float(a) for a in p["angles_deg"]), reverse=True)
    if na in pillar_ns:
        angles = [a for a in angles if a < 90.0 - 1e-9]
    elif not any(a >= 90.0 - 1e-9 for a in angles):
        angles = [90.0] + angles                    # the sweep needs its vertical reference
    x = 0.0
    for a in angles:
        dx = dx_for_angle(a, profile.layer_height_mm)
        y = ROW_Y_MM["A"]
        plan.columns.append(Column(id=f"A{a:g}", centers=[(k, x + k * dx, y) for k in range(na)],
                                   radius_mm=profile.arc_r_mm, base_xy=(x, y), layer_name="CAL_A"))
        feats.append(CouponFeature(f"A{a:g}", "angle", na, (x, y),
                                   f"pillar leaning {a:g}° from the substrate ({dx * 1000:.4g} µm/layer at the "
                                   f"{profile.layer_height_um:g} µm layer height)", float(a)))
        x += max(S, dx * na + ANGLE_GAP_MM)
    # W: wall ladder, tallest first
    wl = float(p["wall_len_mm"])
    for i, n in enumerate(sorted((int(n) for n in p["wall_layers"]), reverse=True)):
        x0, y = i * (wl + ROW_GAP_MM), ROW_Y_MM["W"]
        for k in range(n):
            wall(f"W{n}", k, [(x0, y), (x0 + wl, y)])
        feats.append(CouponFeature(f"W{n}", "wall", n, (x0 + wl / 2, y), f"single-trace wall, {n} layers"))
    # D: pad ladder, thickest first — outline circle + Archimedean spiral (as generators.pad_2d) as ONE path per layer;
    # v1.0: the spiral pitch "auto" per pad (dense at its layer count in the coverage model), "group" or a number (mm)
    from .generators import PAD_GROUP_PITCH_MM, PAD_SPIRAL_STEP_DEG, auto_pad_pitch, spiral_path
    R = p["pad_dia_mm"] / 2.0
    pitch_info: dict = {}

    def pad_paths(fid, n, cx, cy, pitch_mm, layer):
        # v1.6 (work-package, process rule "error 65536" on the coupon: one oversized function): 30° arcs, not 3° — ≤ 61 vertices
        sv, sb = spiral_path(R, pitch_mm, PAD_SPIRAL_STEP_DEG, center=(cx, cy))
        verts, bulges = [(cx + R, cy), (cx - R, cy)] + sv, [1.0, 1.0] + sb   # the outline: two CCW semicircles
        for k in range(n):
            plan.paths.append(PathFeature(k=k, kind="fill", vertices=list(verts), bulges=list(bulges), closed=False,
                                          layer_name=layer, id=f"{fid}_k{k}"))
        design_parts.append((range(n), _disc_mm(R, (cx, cy))))

    design_parts: list = []
    mode = p["pad_pitch"]
    for i, n in enumerate(sorted((int(n) for n in p["pad_layers"]), reverse=True)):
        cx, cy = R + i * (2 * R + ROW_GAP_MM), ROW_Y_MM["D"]
        if isinstance(mode, str) and mode.strip().lower() == "auto":
            info = auto_pad_pitch(p["pad_dia_mm"], n, profile)
            pitch_mm, how = info["pitch_mm"], "auto"
            pitch_info[f"D{n}"] = info
        elif isinstance(mode, str) and mode.strip().lower() == "group":
            pitch_mm, how = PAD_GROUP_PITCH_MM, "group style"
        else:
            pitch_mm, how = float(mode), "fixed"
        pad_paths(f"D{n}", n, cx, cy, pitch_mm, "CAL_D")
        feats.append(CouponFeature(f"D{n}", "pad", n, (cx, cy),
                                   f"Ø{p['pad_dia_mm'] * 1000:g} µm spiral pad, {n} layers, {pitch_mm * 1000:.1f} µm "
                                   f"per turn ({how}) (outline + spiral in one path)"))
    # Q (v1.0): the pad PITCH row — the same pads at fixed pitches, tallest layer count on top
    for j, n in enumerate(sorted((int(n) for n in p["pitch_layers"]), reverse=True)):
        cy = ROW_Y_MM["Q"] - j * Q_SUBROW_MM
        for i, pu in enumerate(sorted(float(v) for v in p["pitch_um"])):
            cx = R + i * (2 * R + ROW_GAP_MM)
            fid = f"Q{pu:g}x{n}"
            pad_paths(fid, n, cx, cy, pu / 1000.0, "CAL_Q")
            feats.append(CouponFeature(fid, "pitch", n, (cx, cy),
                                       f"Ø{p['pad_dia_mm'] * 1000:g} µm spiral pad, {n} layer(s), {pu:g} µm per turn",
                                       float(pu)))
    # G: gap comb — pairs of lines along y, edge-to-edge gap g (centre spacing g + line width)
    for i, g in enumerate(p["gap_um"]):
        xa = i * S
        xb = xa + g / 1000.0 + lw
        y0, y1 = ROW_Y_MM["G"], ROW_Y_MM["G"] + p["gap_len_mm"]
        for k in range(int(p["gap_layers"])):
            wall(f"G{g:g}a", k, [(xa, y0), (xa, y1)])
            wall(f"G{g:g}b", k, [(xb, y0), (xb, y1)])
        feats.append(CouponFeature(f"G{g:g}", "gap", int(p["gap_layers"]), ((xa + xb) / 2, y1),
                                   f"two lines, edge gap {g:g} µm (centre {g + lw * 1000:g} µm)", float(g)))
    # L: line-width lines (one layer each)
    for i in range(int(p["n_lines"])):
        y = ROW_Y_MM["L"] - i * 0.25
        wall(f"L{i + 1}", 0, [(0.0, y), (p["line_len_mm"], y)])
        feats.append(CouponFeature(f"L{i + 1}", "line", 1, (p["line_len_mm"] / 2, y), "single trace, 1 layer"))
    # M: orientation mark (one layer) — an L, 0.6 mm legs, at the lower-left corner
    y_low = ROW_Y_MM["L"] - (int(p["n_lines"]) - 1) * 0.25
    m0 = (-0.4, y_low - 0.4)
    wall("M", 0, [(m0[0], m0[1] + 0.6), m0, (m0[0] + 0.6, m0[1])], kind="outline")
    feats.append(CouponFeature("M", "mark", 1, m0, "L-shaped orientation mark (lower-left)"))
    # v1.6 (work-package): the rows that measure what the 1.6 checks assume, above the angle sweep (the 1.5 rows untouched)
    v16 = _v16_rows(plan, feats, profile, p, wall) if p["v16_rows"] else None
    # the sheet lists the features as v0.5.2 did (mark, lines, then each ladder from the shortest; the sweep from
    # the steepest) — only the PLACEMENT is height-sorted; v1.0: the pitch row after the pads (finest pitch first);
    # v1.6: the new rows after the sweep (ladder by layer count, tall comb and Arc row by value, ledges walls first)
    rank = {"mark": 0, "line": 1, "wall": 2, "pillar": 3, "pad": 4, "pitch": 5, "gap": 6, "angle": 7}
    new = {"S": 8, "T": 9, "R": 10, "E": 11}
    feats.sort(key=lambda f: (new[v16_row(f.id, f.group)], f.n if f.id[:1] == "S" else (
        (f.id.endswith("p"), f.value) if f.id[:1] == "E" else f.value), f.id) if v16_row(f.id, f.group) else
        (rank[f.group], -(f.value or 0) if f.group == "angle" else
         ((f.n, f.value) if f.group == "pitch" else (f.value if f.group == "gap" else f.n)), f.id))
    plan.layers = []
    plan.design = _coupon_design(plan, design_parts)
    if pitch_info:
        plan.pad_pitch_info = pitch_info                 # not a dataclass field: for the CLI / app
    plan.scale_note = (f"calibration coupon: {len(feats) - 1} features to measure (lines, walls, pillars, pads, pad "
                       f"pitch row, gap comb, angle sweep{V16_ROWS_TEXT if v16 else ''}); expected: ANGLE / STEP FAIL "
                       "on the columns past your limit (ours)")
    pads_txt = ", ".join(f"{k} {v['pitch_mm'] * 1000:.1f} um" for k, v in pitch_info.items())
    plan.extra_header = ["Calibration coupon (ajslice v1.0): measure with SEM / Keyence, fill the measurement sheet "
                         "(<name>_measurements.csv), then `ajslice calibrate-fit`.",
                         "Expected: angle columns past the critical angle / lean step FAIL and gap-comb pairs closer "
                         "than the clearance — the coupon looks for those limits.",
                         "Layout v1.0: rows by layer count (angle sweep + pillars on top, then walls, pads, gap comb, "
                         "pad pitch row, lines; L mark lower-left) — the late layers print only the tall cluster."]
    if pads_txt:
        plan.extra_header.append(f"Pad ladder spiral pitch auto (dense in the coverage model, ours [ASSUMED]): {pads_txt}; "
                                 "the pitch row (Q) measures the real limit -> pad_pitch_um.")
    if v16:
        plan.extra_header += v16
    return plan, feats


#: v1.6 (work-package): the new rows in the coupon's note
V16_ROWS_TEXT = "; v1.6: wall ladder by layers, tall gap comb, Arc stroke row, ledges"


def allowed_step_um(profile: ProcessProfile) -> float:
    """The allowed step of one layer (µm): layer height / tan(critical angle) — the support check's L (ours)."""
    t = math.tan(math.radians(float(profile.critical_angle_deg)))
    return float(profile.layer_height_um) / t if t > 0 and math.isfinite(t) else 0.0


def ledge_juts_um(profile: ProcessProfile, steps: Sequence[float] = LEDGE_JUT_STEPS) -> tuple[float, ...]:
    """v1.6 (work-package): the ledge row's juts (µm, to 0.1 µm): `steps` × the preset's allowed step — 2 / 4 / 7 / 10 / 15 /
    20 µm at preset 300 (40°, 2 µm), 1.2 … 11.8 µm at 300-LFP, 1.2 … 11.5 µm at 300-NMC (ours)."""
    step = allowed_step_um(profile)
    out = sorted({round(float(f) * step, 1) for f in steps})
    if not out or out[0] <= 0:
        raise ValueError(f"coupon(): the ledge juts need an allowed step > 0 (critical angle "
                         f"{profile.critical_angle_deg:g}°) — give ledge_um")
    return tuple(out)


def tall_gaps_um(profile: ProcessProfile, factors: Sequence[float] = TALL_GAP_CLEARANCES) -> tuple[float, ...]:
    """v1.6 (work-package): the tall gap comb's edge gaps (whole µm): `factors` × the preset's clearance (60 / 90 / 120 / 150
    µm at preset 300, 75 / 113 / 150 / 188 µm at 300-LFP and 300-NMC; ours)."""
    c = float(profile.clearance_um)
    return tuple(sorted({float(math.floor(float(f) * c + 0.5)) for f in factors if float(f) * c > 0}))


def _v16_rows(plan: BuildPlan, feats: list, profile: ProcessProfile, p: dict, wall) -> list[str]:
    """v1.6 (work-package): the wall ladder by layers (S), the tall gap comb (T), the Arc stroke row (R) and the ledges (E),
    above the angle sweep; returns the .lsp header lines that describe them.  Every 1.5 row is left as it was."""
    from .model import printed_arc_radius_for
    S = float(p["spacing_mm"])
    lw = profile.line_width_mm
    d_um = float(profile.droplet_um)
    lh = float(profile.layer_height_um)
    crit = float(profile.critical_angle_deg)
    # S: ONE single-trace wall in steps (tallest on the left); layer k runs over every step taller than k, so each step
    # is the same trace as its neighbours — its width read in the middle of each step.  The polyline of layer k is
    # named after the shortest step it still covers (S10 on layers 0–9: the whole wall), so each feature has its paths
    ns = sorted({int(n) for n in p["ladder_layers"]}, reverse=True)
    st = float(p["ladder_step_mm"])
    y = V16_ROW_Y_MM["S"]
    for k in range(ns[0]):
        cover = [n for n in ns if n > k]
        wall(f"S{min(cover)}", k, [(0.0, y), (len(cover) * st, y)])
    for i, n in enumerate(ns):
        feats.append(CouponFeature(f"S{n}", "ladder", n, ((i + 0.5) * st, y),
                                   f"wall ladder: one single-trace wall in steps of {'/'.join(map(str, ns))} layers; "
                                   f"this step {n} layers — its width at {n} layers, read mid-step"))
    # T: the gap comb at 50 layers — pairs of lines along y, edge gap g (centre g + one line), 0.4 mm between pairs
    gaps = sorted(float(g) for g in (p["tall_gap_um"] or tall_gaps_um(profile, p["tall_gap_clearances"])))
    if any(g <= 0 for g in gaps):
        raise ValueError(f"coupon(): tall_gap_um must be positive µm (got {p['tall_gap_um']})")
    nt = int(p["tall_gap_layers"])
    y0, y1 = V16_ROW_Y_MM["T"], V16_ROW_Y_MM["T"] + float(p["tall_gap_len_mm"])
    xa = 0.0
    for g in gaps:
        xb = xa + g / 1000.0 + lw
        for k in range(nt):
            wall(f"T{g:g}a", k, [(xa, y0), (xa, y1)])
            wall(f"T{g:g}b", k, [(xb, y0), (xb, y1)])
        feats.append(CouponFeature(f"T{g:g}", "tallgap", nt, ((xa + xb) / 2, y1),
                                   f"two lines, {nt} layers, edge gap {g:g} µm (centre {g + lw * 1000:g} µm) — the gap "
                                   f"comb at {nt} layers", float(g)))
        xa = xb + ROW_GAP_MM
    # R: the Arc stroke row — single vertical pillars, one Arc per drop, ArcR droplet/2 … 3·droplet/2
    na = int(p["arc_layers"])
    for i, f in enumerate(sorted(float(v) for v in p["arc_r_droplets"])):
        r_um = round(f * d_um, 2)
        if r_um <= 0:
            raise ValueError(f"coupon(): arc_r_droplets must be positive (got {p['arc_r_droplets']})")
        x, y = i * S, V16_ROW_Y_MM["R"]
        plan.columns.append(Column(id=f"R{r_um:g}", centers=[(k, x, y) for k in range(na)], radius_mm=r_um / 1000.0,
                                   base_xy=(x, y), layer_name="CAL_R"))
        pred = 2000.0 * printed_arc_radius_for(profile, r_um / 1000.0)
        feats.append(CouponFeature(f"R{r_um:g}", "pillar", na, (x, y),
                                   f"single pillar, ArcR {r_um:g} µm (droplet {d_um:g} µm), {na} drops — the drop "
                                   f"model predicts {pred:.1f} µm printed (ours)", float(r_um)))
    # E: ledges — walls shifted sideways and pillars whose drop grows, by one jut at half height
    juts = sorted(float(j) for j in (p["ledge_um"] or ledge_juts_um(profile, p["ledge_steps"])))
    if any(j <= 0 for j in juts):
        raise ValueError(f"coupon(): ledge_um must be positive µm (got {p['ledge_um']})")
    step = allowed_step_um(profile)
    ne = int(p["ledge_layers"])
    half = ne // 2
    le = float(p["ledge_len_mm"])
    r0 = profile.arc_r_mm
    r_max = 1.5 * profile.droplet_mm
    left_out = []
    for i, j in enumerate(juts):
        how = (f"{j / step:.2f} × the {step:.2f} µm allowed step at {crit:g}°, {lh:g} µm layers" if step > 0 else
               f"the allowed step is 0 at {crit:g}°")
        x0, y = i * (le + ROW_GAP_MM), V16_ROW_Y_MM["E"]
        for k in range(ne):
            yy = y + (j / 1000.0 if k >= half else 0.0)
            wall(f"E{j:g}w", k, [(x0, yy), (x0 + le, yy)])
        feats.append(CouponFeature(f"E{j:g}w", "ledge", ne, (x0 + le / 2, y),
                                   f"single-trace wall, {ne} layers; from layer {half + 1} on it is shifted {j:g} µm "
                                   f"sideways — a {j:g} µm ledge in one layer ({how})", float(j)))
        if r0 + j / 1000.0 > r_max + 1e-12:              # the Arc clamp: a head drop wider than 3·droplet/2
            left_out.append(j)
            continue
        x, y = i * S, V16_ROW_Y_MM["Ep"]
        plan.columns.append(Column(id=f"E{j:g}p", centers=[(k, x, y) for k in range(ne)], radius_mm=r0,
                                   base_xy=(x, y), layer_name="CAL_E",
                                   radii={k: r0 + j / 1000.0 for k in range(half, ne)}))
        feats.append(CouponFeature(f"E{j:g}p", "pillar", ne, (x, y),
                                   f"single pillar, {ne} drops; from drop {half + 1} on ArcR {r0 * 1000:g} → "
                                   f"{r0 * 1000 + j:g} µm — its head juts {j:g} µm all round in one layer ({how})",
                                   float(j)))
    head = ["v1.6 rows (above the angle sweep): S = one wall in steps of " + "/".join(map(str, ns)) + " layers (width "
            f"at each); T = the gap comb at {nt} layers, edge gaps " + "/".join(f"{g:g}" for g in gaps) + " um; R = "
            f"single pillars of ArcR " + "/".join(f"{c.radius_mm * 1000:g}" for c in plan.columns
                                                  if c.layer_name == "CAL_R") + f" um, {na} drops (printed diameter "
            f"-> Arc stroke); E = walls (w) and pillars (p) with one ledge at layer {half + 1} of {ne}, juts "
            + "/".join(f"{j:g}" for j in juts) + f" um = steps x the {step:.2f} um allowed step [ASSUMED] (ours)."]
    if left_out:
        head.append("Ledge pillars left out (head ArcR past 3 x droplet / 2): " + ", ".join(f"{j:g}" for j in left_out)
                    + " um.")
    return head


def _disc_mm(r: float, c=(0.0, 0.0)):
    from .generators import disc
    return disc(r, c)


def _coupon_design(plan: BuildPlan, pad_parts: list) -> dict:
    """plan.design (v1.0): what each coupon layer is meant to cover — every line / wall / comb line as one trace at the
    1-layer line width, every pad as its disc, every pillar drop as a disc of ArcR."""
    import shapely
    from shapely.geometry import LineString, Point
    lw = plan.profile.line_width_mm
    by_k: dict = {}
    band_cache: dict = {}
    for pf in plan.paths:
        if pf.layer_name in ("CAL_D", "CAL_Q"):
            continue
        key = tuple(pf.vertices)
        if key not in band_cache:
            band_cache[key] = shapely.buffer(LineString(pf.vertices), lw / 2.0, quad_segs=4)
        by_k.setdefault(pf.k, []).append(band_cache[key])
    for ks, g in pad_parts:
        for k in ks:
            by_k.setdefault(k, []).append(g)
    for c in plan.columns:
        for (k, x, y) in c.centers:                     # v1.6 (work-package): the drop of that layer (a ledge pillar's head)
            by_k.setdefault(k, []).append(Point(x, y).buffer(c.radius_at(k), quad_segs=8))
    return {k: shapely.union_all(gs) for k, gs in sorted(by_k.items())}


# --------------------------------------------------------------------------- #
# the measurement sheet
# --------------------------------------------------------------------------- #
def sheet_rows(feats: Sequence[CouponFeature]) -> list[dict]:
    """One row per measurement (blank `measured`)."""
    rows = []

    def add(f, measure, unit, notes=""):
        rows.append(dict(feature_id=f.id, group=f.group, n_layers=f.n, design=f.design, measure=measure, unit=unit,
                         measured="", notes=notes))
    for f in feats:
        if f.group == "line":
            add(f, "width", "µm", "top view, mid-length")
        elif f.group == "wall":
            add(f, "height", "µm", "Keyence height profile or SEM tilt / cross-section, mid-length")
            add(f, "width", "µm", "top view, mid-length")
        elif f.group == "pillar" and v16_row(f.id, f.group) == "R":        # v1.6 (work-package): the Arc stroke row
            add(f, "diameter", "µm", "top view at mid-height")
        elif f.group == "pillar" and v16_row(f.id, f.group) == "E":        # v1.6 (work-package): a pillar ledge
            add(f, "stood", "yes/no", "yes = what printed above the ledge sits on it: no sag, droop or fall-off at the "
                                      "step (side view / SEM tilt)")
            add(f, "jut", "µm", "optional: the printed step at the ledge, side view")
        elif f.group == "pillar":
            add(f, "height", "µm")
            add(f, "diameter", "µm", "top view at mid-height")
        elif f.group == "pad":
            add(f, "thickness", "µm", "centre of the pad")
        elif f.group == "pitch":
            add(f, "dense", "yes/no", "yes = no open band between the spiral turns anywhere on the pad (SEM / optical)")
            add(f, "gap", "µm", "optional: width of the open band between two turns, mid-radius (0 when dense)")
        elif f.group == "gap":
            add(f, "open", "yes/no", "yes = a clear gap between the two lines along the whole length")
            add(f, "width", "µm", "optional: width of ONE line of the pair, mid-length (the line width at this many "
                                  "layers)")
        elif f.group == "angle":
            add(f, "stands", "yes/no", "yes = printed to full height without toppling or merging")
            add(f, "lean", "°", "optional: measured lean from the substrate")
        # v1.6 (work-package): the new rows
        elif f.group == "ladder":
            add(f, "width", "µm", "top view, middle of this step (the wall's width at this many layers)")
        elif f.group == "tallgap":
            add(f, "open", "yes/no", "yes = a clear gap between the two lines along the whole length")
            add(f, "width", "µm", "optional: width of ONE line of the pair, mid-length (the line width at this many "
                                  "layers)")
        elif f.group == "ledge":
            add(f, "stood", "yes/no", "yes = what printed above the ledge sits on it: no sag, droop or fall-off at the "
                                      "step (side view / SEM tilt)")
            add(f, "jut", "µm", "optional: the printed step at the ledge, side view")
    return rows


def sheet_csv(feats: Sequence[CouponFeature]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=SHEET_COLUMNS, lineterminator="\n")
    w.writeheader()
    for r in sheet_rows(feats):
        w.writerow(r)
    return buf.getvalue()


def read_sheet(src) -> list[dict]:
    """Rows from a filled sheet: a path, CSV text, or rows (dicts) as they are."""
    if isinstance(src, (list, tuple)):
        return [dict(r) for r in src]
    text = Path(src).read_text(encoding="utf-8-sig") if isinstance(src, Path) or (
        isinstance(src, str) and src.strip() and "\n" not in src and Path(src).is_file()) else str(src or "")
    return list(csv.DictReader(io.StringIO(text)))


# --------------------------------------------------------------------------- #
# the fit
# --------------------------------------------------------------------------- #
@dataclass
class Slope:
    per_layer_um: Optional[float]
    offset_um: Optional[float]
    r2: Optional[float]
    n_points: int

    def text(self, what: str) -> str:
        if self.per_layer_um is None:
            return f"{what}: not enough points ({self.n_points}; need ≥ 2 different N)"
        r2 = "" if self.r2 is None else f", R² {self.r2:.3f}"
        return (f"{what}: {self.per_layer_um:.3g} µm per layer (offset {self.offset_um:+.3g} µm{r2}, "
                f"{self.n_points} points)")


@dataclass
class Rate:
    """v0.7: build height per layer from the TALLEST measured feature of a type (process rule: "assume heights off
    of the taller structures") — the regression slope stays in `Slope` for reference."""
    per_layer_um: Optional[float] = None
    n_layers: Optional[int] = None
    height_um: Optional[float] = None

    def text(self, what: str) -> str:
        if self.per_layer_um is None:
            return f"{what}: not measured"
        return f"{what}: {self.per_layer_um:.3g} µm per layer (tallest measured: {self.height_um:g} µm over {self.n_layers})"


@dataclass
class CalibrationResult:
    line_width_um: Optional[float] = None          # single lines (L)
    wall_width_um: Optional[float] = None          # walls (W)
    wall: Slope = field(default_factory=lambda: Slope(None, None, None, 0))
    pillar: Slope = field(default_factory=lambda: Slope(None, None, None, 0))
    pad: Slope = field(default_factory=lambda: Slope(None, None, None, 0))
    pillar_diameter_um: Optional[float] = None
    clearance_um: Optional[float] = None
    critical_angle_deg: Optional[float] = None     # v0.7: the PRINTED lean when the sheet has lean rows, else the design
    notes: list = field(default_factory=list)
    # v0.7
    wall_rate: Rate = field(default_factory=Rate)
    pillar_rate: Rate = field(default_factory=Rate)
    pad_rate: Rate = field(default_factory=Rate)
    width_by_layers: dict = field(default_factory=dict)     # {layers: µm} for the preset's line_width_by_layers
    clearance_layers: Optional[int] = None
    critical_angle_design_deg: Optional[float] = None       # the last standing column's DESIGN angle
    critical_angle_basis: str = ""                          # "printed lean" | "design angle"
    max_lean_step_um: Optional[float] = None                # the last standing column's lateral step per layer
    # v1.0: the pad pitch row — per layer count the largest pitch that printed dense (every finer one dense too), kept
    # per layer count (the preset's pad_pitch_by_layers — QA m5: a 4-pass pad uses the 4-layer answer), and
    # pad_pitch_um = the smallest of them (dense at every layer count measured; the fallback)
    pad_pitch_um: Optional[float] = None
    pad_pitch_by_layers: dict = field(default_factory=dict)
    # v1.6 (work-package): the new rows — all empty / None for a sheet without them (a 1.5 sheet fits exactly as before)
    ladder_width_um: dict = field(default_factory=dict)     # {layers: µm} the wall ladder by layers (S), as read
    tall_width_um: dict = field(default_factory=dict)       # {layers: µm} one line of the tall gap comb's pairs (T)
    width_sources: dict = field(default_factory=dict)       # {layers: text} the table entries the new rows set
    clearance_tall_um: Optional[float] = None               # smallest tall-comb gap that stayed open
    clearance_tall_layers: Optional[int] = None
    arc_points: list = field(default_factory=list)          # [(feature id, ArcR µm, printed diameter µm)]
    arc_excess_um: Optional[float] = None                   # mean(printed diameter − 2·ArcR) = stroke − droplet (ours)
    arc_droplet_um: Optional[float] = None                  # the coupon's droplet (the rows' design text)
    arc_stroke_um: Optional[float] = None                   # excess + that droplet (ours)
    arc_slope: Optional[float] = None                       # free fit: µm of printed diameter per µm of ArcR (model: 2)
    ledge_um_by_kind: dict = field(default_factory=dict)    # {"wall" | "pillar": the largest jut that stood, µm}
    flat_ledge_um: Optional[float] = None                   # the smaller of the two (ours)

    def has_v16(self) -> bool:
        """True when the sheet had any of the 1.6 rows measured."""
        return bool(self.ladder_width_um or self.tall_width_um or self.clearance_tall_um is not None
                    or self.arc_points or self.ledge_um_by_kind or self.flat_ledge_um is not None)

    def lines(self) -> list[str]:
        f = lambda v, u: "—" if v is None else (f"{v:.3g}{u}" if u == "°" else f"{v:.3g} {u}")
        wt = ", ".join(f"{n} → {w:.0f}" for n, w in sorted(self.width_by_layers.items())) or "—"
        out = [f"printed line width (single lines): {f(self.line_width_um, 'µm')}",
               f"wall width (single-trace walls, mean): {f(self.wall_width_um, 'µm')}",
               f"line width by layers (µm): {wt}",
               self.pillar_rate.text("pillar height per drop"), self.wall_rate.text("wall layer height"),
               self.pad_rate.text("pad thickness per layer"),
               self.pillar.text("  (pillar slope)"), self.wall.text("  (wall slope)"), self.pad.text("  (pad slope)"),
               f"pillar diameter (reference; the droplet is not fitted): {f(self.pillar_diameter_um, 'µm')}",
               f"clearance (smallest gap that stayed open): {f(self.clearance_um, 'µm')}"
               + (f" at {self.clearance_layers} layers" if self.clearance_layers else ""),
               f"critical angle ({self.critical_angle_basis or 'smallest angle that stood'}): "
               f"{f(self.critical_angle_deg, '°')}"
               + (f" (design {self.critical_angle_design_deg:g}°)" if self.critical_angle_design_deg is not None
                  and self.critical_angle_basis == "printed lean" else ""),
               f"largest lateral step per drop that stood: {f(self.max_lean_step_um, 'µm')}"]
        if self.pad_pitch_um is not None:
            by = ", ".join(f"{n} layer(s) → {v:g}" for n, v in sorted(self.pad_pitch_by_layers.items()))
            out.append(f"pad pitch that printed dense (largest, every finer one dense), per layer count: {by} µm — the "
                       f"auto pads use the one at their pass count (fallback {self.pad_pitch_um:g} µm, the smallest)")
        out += self.v16_lines()
        return out + [f"note: {n}" for n in self.notes]

    def v16_lines(self) -> list[str]:
        """v1.6 (work-package): the new rows' results (nothing for a sheet without them)."""
        out = []
        if self.ladder_width_um:
            out.append("wall ladder by layers (as read, µm): "
                       + ", ".join(f"{n} → {w:.0f}" for n, w in sorted(self.ladder_width_um.items())))
        if self.tall_width_um:
            out.append("tall gap comb line width (µm): "
                       + ", ".join(f"{n} layers → {w:.0f}" for n, w in sorted(self.tall_width_um.items())))
        if self.clearance_tall_um is not None:
            out.append(f"clearance at {self.clearance_tall_layers} layers (tall gap comb, smallest gap that stayed "
                       f"open): {self.clearance_tall_um:g} µm")
        if self.arc_points:
            pts = ", ".join(f"{fid} {d:g}" for fid, _r, d in self.arc_points)
            st = "—" if self.arc_stroke_um is None else f"{self.arc_stroke_um:.1f} µm"
            sl = "" if self.arc_slope is None else (f"; the diameter grows {self.arc_slope:.2f} µm per µm of ArcR (the "
                                                    "drop model says 2)")
            out.append(f"Arc stroke (printed diameter − 2·ArcR + droplet, mean over {len(self.arc_points)} pillars, "
                       f"ours): {st} (printed diameters, µm: {pts}{sl})")
        if self.ledge_um_by_kind or self.flat_ledge_um is not None:
            by = ", ".join(f"{k} {v:g} µm" for k, v in sorted(self.ledge_um_by_kind.items()))
            fl = "—" if self.flat_ledge_um is None else f"{self.flat_ledge_um:g} µm"
            out.append(f"largest one-layer ledge that stood (every smaller one stood): {fl}" + (f" ({by})" if by else ""))
        return out


def _num(v) -> Optional[float]:
    try:
        s = str(v).strip().replace(",", ".")
        return float(s) if s else None
    except (TypeError, ValueError):
        return None


def _yes(v) -> Optional[bool]:
    s = str(v or "").strip().lower()
    if s in ("y", "yes", "true", "1", "open", "stands", "ok"):
        return True
    if s in ("n", "no", "false", "0", "closed", "merged", "fell", "toppled"):
        return False
    return None


def _slope(points: Iterable[tuple[float, float]]) -> Slope:
    pts = [(float(n), float(h)) for n, h in points]
    if len({n for n, _ in pts}) < 2:
        return Slope(None, None, None, len(pts))
    nb = sum(n for n, _ in pts) / len(pts)
    hb = sum(h for _, h in pts) / len(pts)
    sxx = sum((n - nb) ** 2 for n, _ in pts)
    sxy = sum((n - nb) * (h - hb) for n, h in pts)
    a = sxy / sxx
    b = hb - a * nb
    ss_tot = sum((h - hb) ** 2 for _, h in pts)
    ss_res = sum((h - (a * n + b)) ** 2 for n, h in pts)
    r2 = None if ss_tot <= 0 else 1.0 - ss_res / ss_tot
    return Slope(a, b, r2, len(pts))


def _tallest(points: Iterable[tuple[float, float]]) -> Rate:
    """Height per layer of the tallest measured feature (most layers; ties → the larger height)."""
    pts = [(int(n), float(h)) for n, h in points if n and h is not None and h > 0]
    if not pts:
        return Rate()
    n, h = max(pts, key=lambda t: (t[0], t[1]))
    return Rate(h / n, n, h)


def _threshold(rows: list[tuple[float, Optional[bool]]], *, larger_is_easier: bool) -> tuple[Optional[float], list[str]]:
    """The limit from pass / fail rows: walk from the easy end; the last design value of the unbroken run of passes."""
    known = sorted([(v, ok) for v, ok in rows if ok is not None], key=lambda t: t[0], reverse=larger_is_easier)
    notes, best = [], None
    for i, (v, ok) in enumerate(known):
        if not ok:
            if any(o for _, o in known[i + 1:]):
                notes.append(f"a harder value passed after a failure at {v:g} — check the sheet")
            break
        best = v
    return best, notes


_DX_RE = re.compile(r"\(([\d.]+)\s*µm/layer")
_LH_RE = re.compile(r"at the ([\d.]+)\s*µm layer")


def _design_dx_um(row: dict) -> Optional[float]:
    """The lateral step per layer written in an angle row's design text ('… (1.155 µm/layer at …)'), or computed from
    the design angle and the layer height it names ('… at the 2 µm layer …')."""
    txt = str(row.get("design", ""))
    m = _DX_RE.search(txt)
    if m:
        return float(m.group(1))
    h, a = _LH_RE.search(txt), _design_value(row)
    if h and a is not None and 0 < a < 90:
        return round(float(h.group(1)) / math.tan(math.radians(a)), 4)
    return None


def _int_or_none(v) -> Optional[int]:
    try:
        n = int(round(float(str(v).strip())))
    except (TypeError, ValueError, OverflowError):
        return None
    return n if n > 0 else None


class JointSheetError(ValueError):
    """`fit` was given the JOINT coupon's sheet (B4's `joint_coupon`) — it has its own fit (QA m3)."""


#: columns only the joint coupon's sheet has (joint_coupon.SHEET_COLUMNS), and its groups / measures
JOINT_SHEET_COLUMNS = ("angle_deg", "struts", "span_um")
JOINT_SHEET_MEASURES = ("gap_open", "arch_stood")


def is_joint_sheet(rows) -> bool:
    """True for the joint coupon's measurement sheet (its columns, or its joint rows and measures)."""
    rows = list(rows or [])
    if not rows:
        return False
    if all(c in rows[0] for c in JOINT_SHEET_COLUMNS):
        return True
    return any(str(r.get("group")).strip() == "joint" or str(r.get("measure")).strip() in JOINT_SHEET_MEASURES
               for r in rows)


def fit(rows_or_csv) -> CalibrationResult:
    rows = read_sheet(rows_or_csv)
    if not rows:
        raise ValueError("the sheet has no rows (expected the measurement sheet's CSV with a header line)")
    if is_joint_sheet(rows):                            # QA m3: never a silent preset without the joint values
        raise JointSheetError("this is a joint-coupon sheet — use `ajslice gen joint-coupon --fit SHEET`")
    if not any({"group", "measure", "measured"} <= set(r) for r in rows):
        raise ValueError("no 'group', 'measure' and 'measured' columns (not the coupon's measurement sheet)")
    res = CalibrationResult()
    by = lambda g, m: [(r, _num(r.get("measured"))) for r in rows
                       if str(r.get("group")).strip() == g and str(r.get("measure")).strip() == m]
    lw = [v for _, v in by("line", "width") if v is not None]
    # rows with a blank / unreadable layer count (a hand-edited sheet) are left out of the per-layer fits
    nl = lambda r: _int_or_none(r.get("n_layers"))
    ww = [(nl(r), v) for r, v in by("wall", "width") if v is not None and nl(r)]
    gw = [(nl(r), v) for r, v in by("gap", "width") if v is not None and nl(r)]
    # v1.6 (work-package): the pillar ladder only — the Arc row and the pillar ledges (also pillars) have their own fit
    pd = [v for r, v in by("pillar", "diameter") if v is not None and not v16_row(r.get("feature_id"), "pillar")]
    res.line_width_um = sum(lw) / len(lw) if lw else None
    res.wall_width_um = sum(v for _, v in ww) / len(ww) if ww else None
    res.pillar_diameter_um = sum(pd) / len(pd) if pd else None
    wall_h = [(nl(r), v) for r, v in by("wall", "height") if v is not None and nl(r)]
    pil_h = [(nl(r), v) for r, v in by("pillar", "height") if v is not None and nl(r)
             and not v16_row(r.get("feature_id"), "pillar")]
    pad_h = [(nl(r), v) for r, v in by("pad", "thickness") if v is not None and nl(r)]
    res.wall, res.pillar, res.pad = _slope(wall_h), _slope(pil_h), _slope(pad_h)
    res.wall_rate, res.pillar_rate, res.pad_rate = _tallest(wall_h), _tallest(pil_h), _tallest(pad_h)
    # line width by layers: single lines (1 layer) and the gap comb's lines (their layer count); walls only ABOVE the
    # comb's height, shifted by the wall-vs-comb difference at the comb's height when both are measured there
    # (the comb lines are measured at high magnification next to the gap that matters) — (ours)
    tab: dict = {}
    if res.line_width_um is not None:
        tab[1] = res.line_width_um
    for n in sorted({n for n, _ in gw}):
        vals = [v for m, v in gw if m == n]
        tab[n] = sum(vals) / len(vals)
    n_comb = max(tab) if tab else 0
    walls = {}
    for n, v in ww:
        walls.setdefault(n, []).append(v)
    walls = {n: sum(v) / len(v) for n, v in walls.items()}
    shift = (walls[n_comb] - tab[n_comb]) if (n_comb in walls and n_comb in tab and n_comb > 1) else 0.0
    for n, v in sorted(walls.items()):
        if n > n_comb:
            tab[n] = v - shift
    res.width_by_layers = {int(n): round(float(v), 2) for n, v in sorted(tab.items())}
    if shift:
        res.notes.append(f"wall widths above {n_comb} layers shifted by {-shift:+.0f} µm (wall vs comb line at "
                         f"{n_comb} layers) in the width table")
    gaps = [(_design_value(r), _yes(r.get("measured")), (nl(r) or 0)) for r in rows
            if str(r.get("group")).strip() == "gap" and str(r.get("measure")).strip() == "open"]
    res.clearance_um, n1 = _threshold([(v, ok) for v, ok, _ in gaps if v is not None], larger_is_easier=True)
    res.clearance_layers = max((n for _, _, n in gaps), default=None) or None
    angs = [(r, _design_value(r), _yes(r.get("measured"))) for r in rows
            if str(r.get("group")).strip() == "angle" and str(r.get("measure")).strip() == "stands"]
    lean = {str(r.get("feature_id")).strip(): v for r, v in by("angle", "lean") if v is not None}
    best, n2 = _threshold([(v, ok) for _, v, ok in angs if v is not None], larger_is_easier=True)
    res.critical_angle_design_deg = best
    res.notes += [f"gap comb: {n}" for n in n1] + [f"angle sweep: {n}" for n in n2]
    if best is not None:
        run = [(r, v) for r, v, ok in angs if v is not None and ok and v >= best]
        printed = [lean[str(r.get("feature_id")).strip()] for r, _ in run if str(r.get("feature_id")).strip() in lean]
        if printed:
            res.critical_angle_deg, res.critical_angle_basis = min(printed), "printed lean"
        else:
            res.critical_angle_deg, res.critical_angle_basis = best, "design angle"
        last = next((r for r, v in run if v == best), None)
        res.max_lean_step_um = _design_dx_um(last) if last is not None else None
    # v1.0: the pad pitch row — per layer count, walk from the finest pitch: the last of the unbroken run of dense pads
    pits: dict = {}
    for r in rows:
        if str(r.get("group")).strip() == "pitch" and str(r.get("measure")).strip() == "dense":
            v, ok, n = _pitch_value(r), _yes(r.get("measured")), nl(r)
            if v is not None and n:
                pits.setdefault(n, []).append((v, ok))
    for n, vals in sorted(pits.items()):
        best_p, n3 = _threshold(vals, larger_is_easier=False)
        res.notes += [f"pad pitch row ({n} layer(s)): {m}" for m in n3]
        if best_p is not None:
            res.pad_pitch_by_layers[int(n)] = float(best_p)
            known = [v for v, ok in vals if ok is not None]
            if known and best_p == max(known):
                res.notes.append(f"every pad of the pitch row printed dense at {n} layer(s) — the dense limit may be "
                                 "larger than the largest pitch printed")
        elif any(ok is not None for _, ok in vals):
            res.notes.append(f"no pad of the pitch row printed dense at {n} layer(s) — print finer pitches")
    if res.pad_pitch_by_layers:
        res.pad_pitch_um = min(res.pad_pitch_by_layers.values())
    if res.clearance_um is not None and gaps and res.clearance_um == min(v for v, _, _ in gaps if v is not None):
        res.notes.append("every gap stayed open — the clearance may be smaller than the smallest gap printed")
    if best is not None and angs and best == min(v for _, v, _ in angs if v is not None):
        res.notes.append("every angle column stood — the critical angle may be lower than the lowest angle printed")
    _fit_v16(rows, res, gw)                             # v1.6 (work-package): the new rows (nothing for a 1.5 sheet)
    return res


_DROPLET_RE = re.compile(r"droplet ([\d.]+)\s*µm")


def _fit_v16(rows: list, res: CalibrationResult, comb_widths: list) -> None:
    """v1.6 (work-package): the wall ladder by layers (S), the tall gap comb (T), the Arc stroke row (R) and the ledges (E)
    into `res`.  A sheet without these rows (or with them blank) leaves `res` exactly as `fit` made it (ours)."""
    nl = lambda r: _int_or_none(r.get("n_layers"))
    by = lambda g, m: [(r, _num(r.get("measured"))) for r in rows
                       if str(r.get("group")).strip() == g and str(r.get("measure")).strip() == m]
    fid = lambda r: str(r.get("feature_id", "")).strip()

    def mean_by_n(pairs):
        acc: dict = {}
        for n, v in pairs:
            acc.setdefault(n, []).append(v)
        return {n: sum(v) / len(v) for n, v in sorted(acc.items())}
    # widths: the ladder as read, the tall comb's lines
    res.ladder_width_um = {int(n): round(float(v), 2) for n, v in mean_by_n(
        [(nl(r), v) for r, v in by("ladder", "width") if v is not None and nl(r)]).items()}
    res.tall_width_um = {int(n): round(float(v), 2) for n, v in mean_by_n(
        [(nl(r), v) for r, v in by("tallgap", "width") if v is not None and nl(r)]).items()}
    if res.ladder_width_um or res.tall_width_um:
        # merged into the table the 1.5 rows give (ours): a comb line at its layer count is kept as the reference
        # (the 10-layer comb, then the tall comb's lines); the ladder's steps go in at their layer counts, shifted by
        # the ladder-vs-comb difference at the smallest layer count both have (the 1.5 rule for the walls) — they
        # replace a wall-ladder (W) entry at the same count, never a comb line
        tab = dict(res.width_by_layers)
        comb = mean_by_n(comb_widths)
        for n, w in res.tall_width_um.items():
            tab[n] = w
            res.width_sources[n] = f"the tall gap comb's lines ({n} layers)"
            comb[n] = w
        common = sorted(set(res.ladder_width_um) & set(comb))
        shift = (res.ladder_width_um[common[0]] - comb[common[0]]) if common else 0.0
        for n, w in res.ladder_width_um.items():
            if n in comb:
                continue
            tab[n] = w - shift
            res.width_sources[n] = (f"the wall ladder by layers, step {n}" + (
                f", shifted by {-shift:+.0f} um (ladder vs comb line at {common[0]} layers)" if shift else ""))
        if res.ladder_width_um and not common:
            res.notes.append("wall ladder by layers: no gap-comb line measured at one of its layer counts — its "
                             "widths go into the table as read")
        res.width_by_layers = {int(n): round(float(v), 2) for n, v in sorted(tab.items())}
    # the tall comb's clearance: the smallest gap that stayed open with every wider one open
    tall = [(_lead_value(r, "T"), _yes(r.get("measured")), (nl(r) or 0)) for r in rows
            if str(r.get("group")).strip() == "tallgap" and str(r.get("measure")).strip() == "open"]
    known = [(v, ok) for v, ok, _ in tall if v is not None]
    res.clearance_tall_um, nt = _threshold(known, larger_is_easier=True)
    res.notes += [f"tall gap comb: {m}" for m in nt]
    if res.clearance_tall_um is not None:
        res.clearance_tall_layers = max((n for _, ok, n in tall if ok is not None), default=None) or None
        if res.clearance_tall_um == min(v for v, _ in known):
            res.notes.append("every gap of the tall comb stayed open — the clearance at "
                             f"{res.clearance_tall_layers} layers may be smaller than the smallest gap printed")
    elif any(ok is not None for _, ok in known):
        res.notes.append("no gap of the tall comb stayed open — print wider gaps (--tall-gaps)")
    # the Arc row: stroke = printed diameter − 2·ArcR + droplet (M1), the mean over the row; the free slope as a check
    pts = []
    for r, v in by("pillar", "diameter"):
        if v16_row(fid(r), "pillar") != "R":
            continue
        a = _lead_value(r, "R")
        if v is not None and a is not None and v > 0:
            pts.append((fid(r), a, v))
            m = _DROPLET_RE.search(str(r.get("design", "")))
            if m and res.arc_droplet_um is None:
                res.arc_droplet_um = float(m.group(1))
    if pts:
        res.arc_points = pts
        res.arc_excess_um = round(sum(d - 2.0 * a for _, a, d in pts) / len(pts), 3)
        if res.arc_droplet_um is not None:
            res.arc_stroke_um = round(res.arc_excess_um + res.arc_droplet_um, 2)
            if res.arc_stroke_um <= 0:
                res.notes.append(f"Arc row: printed diameters below 2·ArcR − droplet ({res.arc_stroke_um:g} µm stroke) "
                                 "— check the sheet")
        s = _slope([(a, d) for _, a, d in pts])
        res.arc_slope = None if s.per_layer_um is None else round(s.per_layer_um, 3)
    # the ledges: per kind, the largest jut that stood with every smaller one standing
    kinds: dict = {}
    for r in rows:
        if v16_row(fid(r), str(r.get("group")).strip()) == "E" and str(r.get("measure")).strip() == "stood":
            f = fid(r)
            j = _lead_value(r, "E", tail=1)
            if j is not None and f[-1:] in ("w", "p"):
                kinds.setdefault("wall" if f.endswith("w") else "pillar", []).append((j, _yes(r.get("measured"))))
    none_stood = []
    for kind, vals in sorted(kinds.items()):
        best, nn = _threshold(vals, larger_is_easier=False)
        res.notes += [f"ledges ({kind}s): {m}" for m in nn]
        known_j = [j for j, ok in vals if ok is not None]
        if best is not None:
            res.ledge_um_by_kind[kind] = float(best)
            if best == max(known_j):
                res.notes.append(f"every {kind} ledge stood — the limit may be larger than the largest jut printed "
                                 f"({best:g} µm)")
        elif known_j:
            none_stood.append(kind)
            res.notes.append(f"no {kind} ledge stood, not even the smallest ({min(known_j):g} µm, under one allowed "
                             "step on the coupon's preset) — check the critical angle; flat_ledge_um is not written")
    if res.ledge_um_by_kind and not none_stood:
        res.flat_ledge_um = min(res.ledge_um_by_kind.values())


def _lead_value(row: dict, letter: str, tail: int = 0) -> Optional[float]:
    """v1.6 (work-package): the design number in a new row's feature id: 'T120' → 120, 'R22.5' → 22.5, 'E4.8w' (tail=1) → 4.8."""
    f = str(row.get("feature_id", "")).strip()
    if f[:1] != letter:
        return None
    try:
        return float(f[1:len(f) - tail] if tail else f[1:])
    except ValueError:
        return None


def _pitch_value(row: dict) -> Optional[float]:
    """The designed pitch (µm) of a pitch-row feature id 'Q40x4'."""
    fid = str(row.get("feature_id", "")).strip()
    if fid[:1] != "Q" or "x" not in fid:
        return None
    try:
        return float(fid[1:].split("x")[0])
    except ValueError:
        return None


def _design_value(row: dict) -> Optional[float]:
    fid = str(row.get("feature_id", "")).strip()
    try:
        return float(fid[1:]) if fid[:1] in "GA" else None
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
# the measured preset (a full preset table — AJSLICE_NOZZLES replaces the whole table)
# --------------------------------------------------------------------------- #
LAYER_FROM = ("pillars", "walls", "pads")


def preset_table(res: CalibrationResult, base_nozzle, *, preset_id: str, ink: str = "", when: Optional[str] = None,
                 layer_from: str = "pillars", table_path: Optional[str] = None) -> dict:
    """The current preset table with one new entry `preset_id`: the base preset's values, the measured ones on top,
    each with a 'measured …' note.  Write it to a JSON file and point AJSLICE_NOZZLES at it.

    v0.7: the layer height comes from the pillars by default (`layer_from`); the per-type rates (pillar drop, wall
    and fill layer) from the TALLEST measured feature of each type; the line width from the single lines (v0.5.2 took
    the walls' — 150 µm on user/process NMC coupon); the width-by-layers table, the clearance's layer count, the critical
    angle (printed lean when measured) and the lateral-step limit go into the entry too."""
    from .model import _DEFAULT_PRESET_FILE
    import os
    if layer_from not in LAYER_FROM:
        raise ValueError(f"layer_from must be one of {LAYER_FROM}")
    src = Path(table_path or os.environ.get("AJSLICE_NOZZLES") or _DEFAULT_PRESET_FILE)
    table = json.loads(src.read_text(encoding="utf-8"))
    presets = table["presets"]
    base = dict(presets.get(str(base_nozzle)) or presets.get(base_nozzle) or {})
    if not base:
        raise KeyError(f"base preset {base_nozzle!r} not in {src}")
    when = when or _dt.date.today().isoformat()
    tag = f"measured {when}{f', ink {ink}' if ink else ''} on the ajslice calibration coupon (SEM / Keyence) — fit (ours)"
    notes = dict(base.get("notes") or {})
    entry = {k: v for k, v in base.items() if k not in ("notes", "calibration")}
    entry["label"] = f"{base.get('label', base_nozzle)} — measured {when}{f' ({ink})' if ink else ''}"
    width = res.line_width_um if res.line_width_um is not None else res.wall_width_um
    if width is not None:
        entry["line_width_um"] = round(width, 2)
        notes["line_width_um"] = f"{tag}: mean width of the {'single lines' if res.line_width_um is not None else 'walls'}"
    if len(res.width_by_layers) >= 2:
        entry["line_width_by_layers"] = {str(n): float(w) for n, w in sorted(res.width_by_layers.items())}
        notes["line_width_by_layers"] = f"{tag}: single lines, gap-comb lines and walls (optical widths)"
    rates = {"pillars": res.pillar_rate, "walls": res.wall_rate, "pads": res.pad_rate}
    rate = rates[layer_from]
    if rate.per_layer_um:
        entry["layer_height_um"] = round(rate.per_layer_um, 3)
        notes["layer_height_um"] = (f"{tag}: {layer_from[:-1]} height per layer from the tallest measured "
                                    f"({rate.height_um:g} µm over {rate.n_layers})")
    for fld, r, what in (("pillar_drop_um", res.pillar_rate, "pillar"), ("path_layer_um", res.wall_rate, "wall"),
                         ("fill_layer_um", res.pad_rate, "pad")):
        if r.per_layer_um:
            entry[fld] = round(r.per_layer_um, 3)
            notes[fld] = f"{tag}: {what} height per layer from the tallest measured ({r.height_um:g} µm over {r.n_layers})"
    if res.clearance_um is not None:
        entry["clearance_um"] = float(res.clearance_um)
        notes["clearance_um"] = f"{tag}: smallest gap-comb gap that stayed open"
        if res.clearance_layers:
            entry["clearance_layers"] = int(res.clearance_layers)
            notes["clearance_layers"] = f"{tag}: the gap comb's lines are {res.clearance_layers} layers"
    if res.critical_angle_deg is not None:
        entry["critical_angle_deg"] = float(round(res.critical_angle_deg, 2))
        notes["critical_angle_deg"] = f"{tag}: {res.critical_angle_basis} of the last column that stood"
    if res.max_lean_step_um:
        entry["max_lean_step_um"] = float(res.max_lean_step_um)
        notes["max_lean_step_um"] = f"{tag}: lateral step per layer of the last column that stood"
    if res.pad_pitch_um is not None:
        entry["pad_pitch_um"] = float(res.pad_pitch_um)
        by = ", ".join(f"{n} layer(s): {v:g} um" for n, v in sorted(res.pad_pitch_by_layers.items()))
        notes["pad_pitch_um"] = (f"{tag}: the largest pad-pitch-row pitch that printed dense, the smallest over the "
                                 f"layer counts ({by}) — the auto spiral pitch where pad_pitch_by_layers has no answer")
    if res.pad_pitch_by_layers:
        entry["pad_pitch_by_layers"] = {str(n): float(v) for n, v in sorted(res.pad_pitch_by_layers.items())}
        notes["pad_pitch_by_layers"] = (f"{tag}: per layer count, the largest pad-pitch-row pitch that printed dense — "
                                        "the pads' auto spiral pitch at their pass count (linear between, the "
                                        "nearest outside)")
    v16_cal = _preset_v16(res, entry, notes, tag, base) if res.has_v16() else {}     # v1.6 (work-package)
    entry["notes"] = notes
    entry["calibration"] = {"date": when, "ink": ink, "layer_from": layer_from,
                            "critical_angle_deg": res.critical_angle_deg,
                            "critical_angle_design_deg": res.critical_angle_design_deg,
                            "pillar_diameter_um": res.pillar_diameter_um,
                            "wall_layer_um": res.wall_rate.per_layer_um, "pillar_drop_um": res.pillar_rate.per_layer_um,
                            "pad_layer_um": res.pad_rate.per_layer_um, "line_width_um": res.line_width_um,
                            "wall_slope_um": res.wall.per_layer_um, "pillar_slope_um": res.pillar.per_layer_um,
                            "pad_slope_um": res.pad.per_layer_um, "wall_width_um": res.wall_width_um,
                            "pad_pitch_by_layers_um": {str(n): v for n, v in sorted(res.pad_pitch_by_layers.items())},
                            "note": "the critical angle is a starting value the user still confirms; droplet: not fitted"}
    entry["calibration"].update(v16_cal)
    presets[str(preset_id)] = entry
    table["presets"] = presets
    return table


def _preset_v16(res: CalibrationResult, entry: dict, notes: dict, tag: str, base: dict) -> dict:
    """v1.6 (work-package): the new rows into the preset entry, each value marked measured with its date and row; a value the
    sheet does not have leaves the base preset's value as it is.  Returns the extra `calibration` record."""
    cal: dict = {}
    # the width table: the measured entries over the base preset's own (merged — the base's other layer counts stay)
    if res.width_sources:
        merged = {}
        for n, w in (base.get("line_width_by_layers") or {}).items():
            try:
                merged[int(n)] = float(w)
            except (TypeError, ValueError):
                continue
        kept = sorted(n for n in merged if n not in res.width_by_layers)
        merged.update({int(n): float(w) for n, w in res.width_by_layers.items()})
        if len(merged) >= 2:
            entry["line_width_by_layers"] = {str(n): float(w) for n, w in sorted(merged.items())}
            src = "; ".join(f"{n} layers: {t}" for n, t in sorted(res.width_sources.items()))
            notes["line_width_by_layers"] = (
                f"{tag}: single lines, gap-comb lines, walls, and the v1.6 rows ({src}) (optical widths)"
                + (f"; kept from the base preset: {', '.join(map(str, kept))} layers" if kept else ""))
        cal["width_sources"] = {str(n): t for n, t in sorted(res.width_sources.items())}
    if res.ladder_width_um:
        cal["ladder_width_um"] = {str(n): w for n, w in sorted(res.ladder_width_um.items())}
    if res.tall_width_um:
        cal["tall_comb_width_um"] = {str(n): w for n, w in sorted(res.tall_width_um.items())}
    # the clearance: the tall comb's when the sheet has it (the checks grow it with the width table from there); the
    # 10-layer comb's value stays in the record as clearance_10_um
    if res.clearance_tall_um is not None:
        entry["clearance_um"] = float(res.clearance_tall_um)
        notes["clearance_um"] = (f"{tag}: smallest tall-gap-comb gap that stayed open at {res.clearance_tall_layers} "
                                 "layers" + (f"; the {res.clearance_layers or '?'}-layer gap comb's was "
                                             f"{res.clearance_um:g} um (calibration.clearance_10_um)"
                                             if res.clearance_um is not None else ""))
        if res.clearance_tall_layers:
            entry["clearance_layers"] = int(res.clearance_tall_layers)
            notes["clearance_layers"] = f"{tag}: the tall gap comb's lines are {res.clearance_tall_layers} layers"
        cal["clearance_tall_um"] = float(res.clearance_tall_um)
        cal["clearance_tall_layers"] = res.clearance_tall_layers
        cal["clearance_10_um"] = res.clearance_um
        cal["clearance_10_layers"] = res.clearance_layers
    # the Arc stroke (M1): printed diameter − 2·ArcR + droplet with THIS preset's droplet (the one the drop model uses)
    if res.arc_excess_um is not None:
        d = float(entry.get("droplet_um") or res.arc_droplet_um or 0.0)
        stroke = res.arc_excess_um + d
        cal["arc_row"] = {"points_um": [[f, a, dd] for f, a, dd in res.arc_points], "excess_um": res.arc_excess_um,
                          "droplet_um": d, "slope": res.arc_slope}
        if d > 0 and stroke > 0:
            entry["arc_stroke_um"] = round(stroke, 2)
            notes["arc_stroke_um"] = (
                f"{tag}: Arc stroke row ({', '.join(f for f, _a, _d in res.arc_points)}): printed diameter - 2 x ArcR "
                f"+ droplet {d:g} um, mean over {len(res.arc_points)} pillars (ours)"
                + ("" if res.arc_slope is None else f"; the diameter grew {res.arc_slope:.2f} um per um of ArcR "
                                                    "(the drop model says 2)"))
    # the ledge (D5 / M2): the largest jut that stood with every smaller one standing — the smaller of walls and pillars
    if res.flat_ledge_um is not None:
        entry["flat_ledge_um"] = float(res.flat_ledge_um)
        by = ", ".join(f"{k}s {v:g} um" for k, v in sorted(res.ledge_um_by_kind.items()))
        notes["flat_ledge_um"] = (f"{tag}: ledge row, the largest one-layer jut that stood with every smaller one "
                                  f"standing ({by}; the smaller is used)")
    if res.ledge_um_by_kind:
        cal["ledge_um_by_kind"] = dict(sorted(res.ledge_um_by_kind.items()))
    return cal


# --------------------------------------------------------------------------- #
# the map (which feature is where) — a labelled plan view for the microscope
# --------------------------------------------------------------------------- #
def map_label_xy(plan: BuildPlan, f: CouponFeature) -> tuple[float, float]:
    """Where the feature map puts `f`'s label (its bottom centre): above the top of the feature's own drawing — its
    paths (id `f.id`, `f.id` + a letter, each with its layer suffix) and columns — at the feature's x (QA p2: at the
    centre the labels sat on the spiral pads' lines)."""
    from .preview.frames import path_polyline
    cache = getattr(plan, "_map_tops", None)
    if cache is None:
        cache = {}
        for pf in plan.paths:
            base = pf.id.split("_k")[0]
            if base in cache and pf.k != 0:
                continue
            cache[base] = max(cache.get(base, -1e9), float(path_polyline(pf)[:, 1].max()))
        for c in plan.columns:
            cid = getattr(c, "id", None)
            if cid:
                cache[cid] = max(cache.get(cid, -1e9), max(y for _, _, y in c.centers) + c.radius_mm)
        try:
            plan._map_tops = cache
        except Exception:                                # a slotted stand-in: no cache
            pass
    ys = [v for b, v in cache.items() if b == f.id or (b.startswith(f.id) and b[len(f.id):].isalpha())]
    return (f.xy_mm[0], max([f.xy_mm[1]] + ys))


def map_png(plan: BuildPlan, feats: Sequence[CouponFeature], *, width_px: int = 1400) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from .preview.frames import BG, GRID, TEXT, TICK, path_polyline
    xs, ys = [], []
    for pf in plan.paths:
        for x, y in pf.vertices:
            xs.append(x); ys.append(y)
    for c in plan.columns:
        for _, x, y in c.centers:
            xs.append(x); ys.append(y)
    x0, x1, y0, y1 = min(xs) - 0.3, max(xs) + 0.6, min(ys) - 0.3, max(ys) + 0.4
    aspect = (y1 - y0) / (x1 - x0)
    fig = Figure(figsize=(width_px / 100, width_px * aspect / 100 + 0.6), dpi=100, facecolor=BG)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.06, 0.05, 0.92, 0.9])
    ax.set_facecolor(BG)
    seen = set()
    for pf in plan.paths:
        key = (pf.id.split("_k")[0], tuple(pf.vertices[:2]))
        if key in seen:
            continue
        seen.add(key)
        pl = path_polyline(pf)
        ax.plot(pl[:, 0], pl[:, 1], color=TEXT, lw=1.2)
    for c in plan.columns:
        cx = [x for _, x, _ in c.centers]; cy = [y for _, _, y in c.centers]
        ax.plot(cx, cy, color=TEXT, lw=1.0)
        ax.add_patch(matplotlib.patches.Circle((cx[0], cy[0]), c.radius_mm, fill=False, color=TEXT, lw=1.0))
        if getattr(c, "radii", None):                    # v1.6 (work-package): a ledge pillar's head drop, dashed
            ax.add_patch(matplotlib.patches.Circle((cx[-1], cy[-1]), c.max_radius_mm, fill=False, color=TEXT, lw=0.8,
                                                   ls="--"))
    for f in feats:                                    # just above each feature (QA p2: not on the spiral pads)
        ax.annotate(f.id, map_label_xy(plan, f), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", color="#FDB515", fontsize=9, fontweight="bold")
    rows: dict = {}
    for f in feats:                                    # v1.6 (work-package): the new rows by their letter
        rows.setdefault({"R": "arc", "E": "ledge"}.get(v16_row(f.id, f.group) or "", f.group), f.xy_mm[1])
    names = {"line": "lines", "wall": "walls", "pillar": "pillars", "pad": "pads", "gap": "gap comb",
             "angle": "angle sweep", "pitch": "pad pitch",
             # v1.6 (work-package)
             "ladder": "wall ladder by layers", "tallgap": "tall gap comb", "arc": "Arc stroke", "ledge": "ledges"}
    for g, y in rows.items():
        if g in names:
            ax.text(x0 + 0.05, y, names[g], color=TICK, fontsize=8, va="center")
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
    ax.grid(color=GRID, lw=0.5)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=TICK, labelsize=8)
    ax.set_xlabel("x (mm)", color=TICK); ax.set_ylabel("y (mm)", color=TICK)
    ax.set_title(f"{plan.name} — feature map (the L mark is the lower-left corner; ids as in the measurement sheet)",
                 color=TEXT, fontsize=10, loc="left")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG)
    return buf.getvalue()
