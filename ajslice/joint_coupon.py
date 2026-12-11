"""
ajslice.joint_coupon — G6: a joint coupon that measures how chevron joints print with your ink (design specification; module).

process rule: "Sure, make a joint coupon for testing"; articulation "depends on the material" (LFP "may fracture
even after drying or sintering", metal is "more forgiving"); the smallest gap between two parts comes from the
calibration coupon until this one is printed (NMC data borrowed).

What is on it (one .lsp, layer-first like every ajslice plan; mm in the plan, µm in the text):
    J<angle>g<gap>s<struts>  chevron joints — a TONGUE (one trace, `tongue_layers` tall, TONGUE_LEN_MM long) under an
                             inverted-V ARCH: two struts of `struts` traces (one serpentine path per strut per layer,
                             ARCH_LEN_MM along the tongue) that stand `gap` µm (edge to edge, at the 1-layer line width,
                             like the calibration gap comb) beside the tongue while it prints, then lean in at `angle`°
                             from the substrate (one step h / tan θ per layer) until they meet over it, plus a cap of
                             CAP_LAYERS layers — the joint G5 `articulate_chevron` builds;
    C<gap>                   controls: the same tongue and the two strut feet at the same gap, no arch (plain two-body
                             gaps);
    P<gap>                   v1.4: pins and holes — the optimizer's own pin (`optimize.pins.pin_hole_sizes`: one drop
                             column, the widest the slicer prints) standing in a ring whose hole is the printed pin +
                             `gap` µm all round, the ring one trace (the optimizer's wall) with a bar to nudge it,
                             PIN_LAYERS tall, every wall vertical; one row at 40–100 µm in 10 µm steps (1.3: a pin
                             hinge, a knob in a C-shaped socket — the joint the app no longer builds);
    M                        the orientation mark (an L, one layer) at the lower-left corner.
Layouts: "sweep" (default) — one factor at a time around the reference joint (the middle angle, gap and strut count):
a row of angles, a row of gaps, a row of strut counts, the controls (≈ one hour at 0.25 mm/s with the 300-LFP preset,
ours); "grid" — every combination (rows by angle; ≈ several hours — the header says how long).

The measurement sheet (`joint_sheet_csv`): per joint "gap_open", "arch_stood", "released" (yes / no) and notes; per
control "gap_open"; per pin "turns" (v1.3; v1.4 the ring around its pin).  `fit_joint(rows)` → {"joint_min_gap_um": the smallest gap that
stayed open (and released) with every wider one open, "joint_max_span_um": the widest arch span (tongue + both gaps)
that stood with every narrower one standing, "joint_fit_um": the smallest pin fit that turns freely with every
wider one turning} for the preset table.  `joint_map_png` is the labelled plan view for the microscope.
Our numbers are module constants marked [ASSUMED] (ours).
"""
from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from .model import BuildPlan, PathFeature, ProcessProfile
from .model import printed_arc_radius_mm                     # v1.6 M1: the one drop model

#: defaults (the brief, parent 2026-10-31)
DEFAULT_ANGLES = (55, 60, 70, 80)
DEFAULT_GAPS_UM = (40, 60, 80, 100, 120)
DEFAULT_STRUTS = (1, 2, 3)
#: v1.3 (H2): the pin-hinge row's gaps (µm) and height (layers) [ASSUMED] (ours) — as tall as the chevron joints'
#: tongues (TONGUE_LAYERS): the row adds ≈ 18 min of deposition to the ≈ 50 min coupon (300-LFP), 20 layers 35 min
DEFAULT_PIN_GAPS_UM = (40, 50, 60, 70, 80, 90, 100)
PIN_LAYERS = 10
#: v1.7 work-package: the slotted-loop row (opt-in, ``slot_fits_um``): the fit per side of a channel, µm, stepped across the
#: 15 µm the optimizer uses at preset 300 (half a droplet) [ASSUMED] (ours); the U's base bar and its arms, in layers
#: [ASSUMED] (ours); the arm's length along y, in lines [ASSUMED] (ours); the ring's height, in layers [ASSUMED] (ours)
DEFAULT_SLOT_FITS_UM = (5, 10, 15, 20, 25, 30)
SLOT_BASE_LAYERS = 5
SLOT_LAYERS = 30
SLOT_ARM_Y_L = 2.0
SLOT_RING_LAYERS = 10
#: v1.7 work-package: the flat slotted-ring row (opt-in, ``ring_fits_um``): a flat one-trace C-ring whose straight gap is one
#: line + 2 × the fit, and a flat closed ring beside it to thread through the gap — the fits stepped as the slotted-loop
#: row's (DEFAULT_SLOT_FITS_UM); both rings this many layers tall [ASSUMED] (ours, as the slotted-loop row's ring)
RING_LAYERS = 10
#: the bar each half of a pin hinge stood on (1.3); v1.4: the ring's nudge bar is this many lines long (ours) [ASSUMED]
PIN_BAR_TRACES = 1
PIN_NUDGE_L = 2.0
LAYOUTS = ("sweep", "grid")
#: geometry (ours) [ASSUMED]: tongue length / layers, arch length along the tongue, neighbouring traces of a strut
#: overlap by this share of the line width (the pad default), the cap after the struts meet
TONGUE_LEN_MM = 0.30
TONGUE_LAYERS = 10
ARCH_LEN_MM = 0.10
TRACE_OVERLAP = 0.15
CAP_LAYERS = 5
#: layout: gap between cells in a row / between rows (mm), the mark's leg length (ours) [ASSUMED]
COL_GAP_MM = 0.15
ROW_GAP_MM = 0.25
MARK_LEG_MM = 0.4
SHEET_COLUMNS = ["feature_id", "group", "angle_deg", "gap_um", "struts", "span_um", "n_layers", "design", "measure",
                 "unit", "measured", "notes"]
MEASURES = {"joint": (("gap_open", "yes = a clear gap between the tongue and both struts along the whole tongue"),
                      ("arch_stood", "yes = both struts reached the top and met over the tongue (no fall, no split)"),
                      ("released", "yes = the tongue moves / slides free under the arch after drying (or sintering)")),
            "control": (("gap_open", "yes = a clear gap on both sides of the tongue along its length"),),
            # v1.3 (H2): the pin-hinge row
            "pin": (("turns", "yes = a clear gap all round, and the ring turns freely around its pin (nudge its bar "
                              "with a probe) after drying (or sintering)"),),
            # v1.7 work-package: the slotted-loop row
            "slot": (("slides", "yes = the ring printed beside it, held by its far side, slides down the channel "
                                "between the U's arms onto its base and lifts out again, without force"),),
            # v1.7 work-package: the flat slotted-ring row
            "ring": (("threads", "yes = the closed ring printed beside it, held on edge, passes its wire through the "
                                 "C-ring's gap into the C-ring's hole and back out again, without force"),)}


@dataclass
class JointFeature:
    id: str
    group: str                          # "joint" | "control" | "pin" | "slot" | "ring" | "mark"
    angle_deg: Optional[float]
    gap_um: Optional[float]
    struts: Optional[int]
    n_layers: int
    xy_mm: tuple
    design: str = ""
    span_um: Optional[float] = None     # open width under the arch at its base: tongue + both gaps (2 g + L)
    n_paths: int = 0                    # features (shutter cycles) this one adds to the plan
    row: str = ""


def _numbers(profile: ProcessProfile) -> dict:
    L = float(profile.line_width_mm)
    return {"L": L, "h": float(profile.layer_height_mm), "p": L * (1.0 - TRACE_OVERLAP)}


def joint_layers(profile: ProcessProfile, angle_deg: float, gap_um: float, *, tongue_layers: int = TONGUE_LAYERS) -> dict:
    """Layer counts of one joint: tongue, lean (the struts step in by h / tan θ until they meet), cap."""
    nb = _numbers(profile)
    dx = nb["h"] / math.tan(math.radians(float(angle_deg)))
    travel = gap_um / 1000.0 + nb["L"] - nb["p"] / 2.0
    lean = max(1, int(math.ceil(travel / dx - 1e-9)))
    return {"tongue": int(tongue_layers), "lean": lean, "cap": CAP_LAYERS, "total": int(tongue_layers) + lean + CAP_LAYERS,
            "dx_mm": dx}


def _serpentine(x0: float, x1: float, ys: list) -> list:
    """One path over parallel traces at the given y (alternating direction)."""
    pts = []
    for i, y in enumerate(ys):
        a, b = (x0, x1) if i % 2 == 0 else (x1, x0)
        pts += [(a, y), (b, y)]
    return pts


def _cell_halfwidth(profile: ProcessProfile, gap_um: float, struts: int) -> float:
    nb = _numbers(profile)
    return gap_um / 1000.0 + nb["L"] + (struts - 1) * nb["p"] + nb["L"] / 2.0


def _add_joint(plan: BuildPlan, profile: ProcessProfile, fid: str, cx: float, cy: float, angle: float, gap_um: float,
               struts: int, tongue_layers: int) -> int:
    """The paths of one chevron joint centred at (cx, cy); returns the number of paths."""
    nb = _numbers(profile)
    L, p = nb["L"], nb["p"]
    lay = joint_layers(profile, angle, gap_um, tongue_layers=tongue_layers)
    n0 = len(plan.paths)
    tx0, tx1 = cx - TONGUE_LEN_MM / 2.0, cx + TONGUE_LEN_MM / 2.0
    ax0, ax1 = cx - ARCH_LEN_MM / 2.0, cx + ARCH_LEN_MM / 2.0
    for k in range(lay["tongue"]):
        plan.paths.append(PathFeature(k=k, kind="wall", vertices=[(tx0, cy), (tx1, cy)], bulges=[0.0, 0.0],
                                      layer_name="JC_TONGUE", id=f"{fid}t_k{k}"))
    y_in0 = gap_um / 1000.0 + L
    for k in range(lay["total"]):
        j = k - lay["tongue"] + 1                      # lean steps taken (≤ 0 while the tongue prints)
        y_in = y_in0 if j <= 0 else max(p / 2.0, y_in0 - j * lay["dx_mm"])
        if y_in <= p / 2.0 + 1e-12 and k >= lay["tongue"] + lay["lean"]:
            y_in = p / 2.0                             # the cap: the struts stand side by side
        for side, tag in ((-1.0, "a"), (1.0, "b")):
            ys = [cy + side * (y_in + i * p) for i in range(int(struts))]
            pts = _serpentine(ax0, ax1, ys if side > 0 else ys)
            plan.paths.append(PathFeature(k=k, kind="wall", vertices=pts, bulges=[0.0] * len(pts),
                                          layer_name="JC_ARCH", id=f"{fid}{tag}_k{k}"))
    return len(plan.paths) - n0


def _add_control(plan: BuildPlan, profile: ProcessProfile, fid: str, cx: float, cy: float, gap_um: float,
                 tongue_layers: int) -> int:
    nb = _numbers(profile)
    L = nb["L"]
    n0 = len(plan.paths)
    tx0, tx1 = cx - TONGUE_LEN_MM / 2.0, cx + TONGUE_LEN_MM / 2.0
    ax0, ax1 = cx - ARCH_LEN_MM / 2.0, cx + ARCH_LEN_MM / 2.0
    yo = gap_um / 1000.0 + L
    for k in range(int(tongue_layers)):
        plan.paths.append(PathFeature(k=k, kind="wall", vertices=[(tx0, cy), (tx1, cy)], bulges=[0.0, 0.0],
                                      layer_name="JC_TONGUE", id=f"{fid}t_k{k}"))
        for side, tag in ((-1.0, "a"), (1.0, "b")):
            y = cy + side * yo
            plan.paths.append(PathFeature(k=k, kind="wall", vertices=[(ax0, y), (ax1, y)], bulges=[0.0, 0.0],
                                          layer_name="JC_CONTROL", id=f"{fid}{tag}_k{k}"))
    return len(plan.paths) - n0


def pin_cell_sizes(profile: ProcessProfile, gap_um: float) -> dict:
    """v1.4: the pin and hole of one cell (mm): the optimizer's pin (`optimize.pins.pin_hole_sizes` — ArcR ``arc``,
    printed radius ``r_print``), the hole ``r_hole`` = printed pin + the gap, the ring's trace centre ``r_ring`` (one
    trace: the optimizer's wall) and outer edge ``r_out``, the nudge bar, and the cell's half width / half height."""
    from .optimize.pins import pin_hole_sizes
    nb = _numbers(profile)
    L = nb["L"]
    s = dict(pin_hole_sizes(profile, max(4, PIN_LAYERS * 4), float(gap_um) / 1000.0))
    s["g"] = float(gap_um) / 1000.0
    s["r_ring"] = s["r_hole"] + L / 2.0
    s["r_out"] = s["r_hole"] + L
    s["bar"] = PIN_NUDGE_L * L
    s["half_w"] = s["r_out"] + s["bar"]
    s["half_h"] = s["r_out"]
    return s


def _add_pin(plan: BuildPlan, profile: ProcessProfile, fid: str, cx: float, cy: float, gap_um: float,
             n_layers: int) -> int:
    """v1.4: one PIN AND HOLE centred at (cx, cy) on `n_layers` layers, every layer the same (vertical walls): the pin
    = one drop column (a pillar Arc of the optimizer's pin radius); the hole part = one closed ring trace whose inner
    edge is the gap from the pin's printed edge, and a short bar out along +x to nudge it.  Returns the number of
    features added (paths + the column's arcs, one per layer — v1.4 gate check, 2026-11-08: was paths + 1 column, so
    the coupon's feature total missed the pin arcs)."""
    from .model import Column
    nb = _numbers(profile)
    L = nb["L"]
    s = pin_cell_sizes(profile, gap_um)
    rr, r_out, bar = s["r_ring"], s["r_out"], s["bar"]
    n0 = len(plan.paths)
    n_col0 = len(plan.columns)
    if not s.get("traced"):
        plan.columns.append(Column(id=f"{fid}pin", centers=[(k, cx, cy) for k in range(int(n_layers))],
                                   radius_mm=float(s["arc"]), base_xy=(cx, cy), layer_name="JC_PIN"))
    else:
        # v1.5 (process rule: the pin "should be solid once printed … a circular print, or a pillar like we
        # have on our test coupons, depending on the size"): the optimizer's pin is too wide for one solid Arc, so the
        # coupon prints it as the optimizer's pin prints — a traced circle, its bead inside the pin's printed edge,
        # and a centre drop where the circle's bead leaves a core
        r_c = max(float(s["r_print"]) - L / 2.0, 0.0)
        for k in range(int(n_layers)):
            plan.paths.append(PathFeature(k=k, kind="wall", vertices=[(cx - r_c, cy), (cx + r_c, cy)],
                                          bulges=[1.0, 1.0], closed=True, layer_name="JC_PIN", id=f"{fid}p_k{k}"))
        if r_c - L / 2.0 > 0.0:
            plan.columns.append(Column(id=f"{fid}pin", centers=[(k, cx, cy) for k in range(int(n_layers))],
                                       radius_mm=float(profile.droplet_mm) / 2.0, base_xy=(cx, cy),
                                       layer_name="JC_PIN"))
    for k in range(int(n_layers)):
        plan.paths.append(PathFeature(k=k, kind="wall", vertices=[(cx - rr, cy), (cx + rr, cy)], bulges=[1.0, 1.0],
                                      closed=True, layer_name="JC_PIN", id=f"{fid}r_k{k}"))
        plan.paths.append(PathFeature(k=k, kind="wall", vertices=[(cx + rr, cy), (cx + r_out + bar - L / 2.0, cy)],
                                      bulges=[0.0, 0.0], layer_name="JC_PIN", id=f"{fid}b_k{k}"))
    return len(plan.paths) - n0 + sum(c.n_drops for c in plan.columns[n_col0:])


def slot_cell_sizes(profile: ProcessProfile, fit_um: float) -> dict:
    """v1.7 work-package: one slotted-loop cell (mm) — a standing U (the vertical loop with its channel open: a base bar
    along x, then two one-trace arms along y) whose channel, edge to edge, is one line + 2 × the fit (the ring's wire
    as it prints + the fit on each side, as the optimizer cuts it); beside it a flat one-trace ring whose hole passes an
    arm with the fit and a line to spare."""
    L = float(profile.line_width_mm)
    f = float(fit_um) / 1000.0
    chan = L + 2.0 * f
    arm_y = SLOT_ARM_Y_L * L
    hole_x = L + 2.0 * f + L
    hole_y = arm_y + L + 2.0 * f + L
    u_half = chan / 2 + L
    return {"L": L, "fit": f, "channel": chan, "arm_x": [-(chan / 2 + L / 2), chan / 2 + L / 2], "arm_y": arm_y,
            "bar_half": u_half, "ring_w": hole_x + 2 * L, "ring_h": hole_y + 2 * L, "hole": (hole_x, hole_y),
            "half_w": u_half + COL_GAP_MM / 2 + (hole_x + 2 * L) / 2, "half_h": max(arm_y, hole_y + 2 * L) / 2}


def _add_slot(plan: BuildPlan, profile: ProcessProfile, fid: str, cx: float, cy: float, fit_um: float) -> int:
    """v1.7 work-package: one slotted-loop cell centred at (cx, cy): the U (base bar SLOT_BASE_LAYERS tall, arms up to
    SLOT_LAYERS) on the left, the ring (SLOT_RING_LAYERS tall, one closed trace) on the right.  Returns the features
    added."""
    s = slot_cell_sizes(profile, fit_um)
    L = s["L"]
    n0 = len(plan.paths)
    ux = cx - s["half_w"] + s["bar_half"]
    for k in range(SLOT_LAYERS):
        if k < SLOT_BASE_LAYERS:
            plan.paths.append(PathFeature(k=k, kind="wall", vertices=[(ux - s["bar_half"] + L / 2, cy),
                                                                      (ux + s["bar_half"] - L / 2, cy)],
                                          bulges=[0.0, 0.0], layer_name="JC_SLOT", id=f"{fid}u_k{k}"))
        else:
            for j, ax in enumerate(s["arm_x"]):
                plan.paths.append(PathFeature(k=k, kind="wall", vertices=[(ux + ax, cy - s["arm_y"] / 2),
                                                                          (ux + ax, cy + s["arm_y"] / 2)],
                                              bulges=[0.0, 0.0], layer_name="JC_SLOT", id=f"{fid}a{j}_k{k}"))
    rx0 = ux + s["bar_half"] + COL_GAP_MM / 2 + L / 2
    rw, rh = s["ring_w"] - L, s["ring_h"] - L          # (the trace's centre line)
    for k in range(SLOT_RING_LAYERS):
        pts = [(rx0, cy - rh / 2), (rx0 + rw, cy - rh / 2), (rx0 + rw, cy + rh / 2), (rx0, cy + rh / 2)]
        plan.paths.append(PathFeature(k=k, kind="wall", vertices=pts, bulges=[0.0] * 4, closed=True,
                                      layer_name="JC_SLOT", id=f"{fid}r_k{k}"))
    return len(plan.paths) - n0


def ring_cell_sizes(profile: ProcessProfile, fit_um: float) -> dict:
    """v1.7 work-package: one flat slotted-ring cell (mm) — a flat one-trace C-ring whose straight gap, edge to edge, is one
    line + 2 × the fit (the other ring's wire as it prints + the fit on each side, as the optimizer cuts it), its hole
    the slotted-loop row's ring hole; beside it a flat closed one-trace ring of the same size, whose wire threads the
    gap."""
    s = slot_cell_sizes(profile, fit_um)
    L, f = s["L"], s["fit"]
    gap = L + 2.0 * f
    hole_x, hole_y = s["hole"]
    hole_x = max(hole_x, gap + 2.0 * L)                # (the gap lies in the top side: it leaves a line each side)
    w, hh = hole_x + 2 * L, hole_y + 2 * L
    return {"L": L, "fit": f, "gap": gap, "hole": (hole_x, hole_y), "ring_w": w, "ring_h": hh,
            "half_w": w + COL_GAP_MM / 2, "half_h": hh / 2}


def _add_ring(plan: BuildPlan, profile: ProcessProfile, fid: str, cx: float, cy: float, fit_um: float) -> int:
    """v1.7 work-package: one flat slotted-ring cell centred at (cx, cy): the C-ring (an open trace, its gap in the middle of
    its top side) on the left, the closed ring on the right, both RING_LAYERS tall.  Returns the features added."""
    s = ring_cell_sizes(profile, fit_um)
    L = s["L"]
    n0 = len(plan.paths)
    rw, rh = s["ring_w"] - L, s["ring_h"] - L          # (the trace's centre line)
    x0 = cx - s["half_w"] + L / 2
    xm = x0 + rw / 2
    e = s["gap"] / 2 + L / 2                           # (each end's centre line: the gap edge to edge between them)
    c_pts = [(xm + e, cy + rh / 2), (x0 + rw, cy + rh / 2), (x0 + rw, cy - rh / 2), (x0, cy - rh / 2),
             (x0, cy + rh / 2), (xm - e, cy + rh / 2)]
    rx0 = x0 + rw + L + COL_GAP_MM
    r_pts = [(rx0, cy - rh / 2), (rx0 + rw, cy - rh / 2), (rx0 + rw, cy + rh / 2), (rx0, cy + rh / 2)]
    for k in range(RING_LAYERS):
        plan.paths.append(PathFeature(k=k, kind="wall", vertices=c_pts, bulges=[0.0] * len(c_pts),
                                      layer_name="JC_RING", id=f"{fid}c_k{k}"))
        plan.paths.append(PathFeature(k=k, kind="wall", vertices=r_pts, bulges=[0.0] * 4, closed=True,
                                      layer_name="JC_RING", id=f"{fid}r_k{k}"))
    return len(plan.paths) - n0


def ring_id(fit_um: float) -> str:
    return f"R{fit_um:g}"


def slot_id(fit_um: float) -> str:
    return f"S{fit_um:g}"


def pin_id(gap_um: float) -> str:
    return f"P{gap_um:g}"


def joint_id(angle: float, gap_um: float, struts: int) -> str:
    return f"J{angle:g}g{gap_um:g}s{int(struts)}"


def _rows(angles, gaps, struts, layout: str) -> list[tuple[str, list]]:
    """[(row name, [(angle, gap, struts), …])] — 'sweep': one factor at a time around the middle values."""
    if layout == "grid":
        return [(f"{a:g}°", [(a, g, s) for g in gaps for s in struts]) for a in angles]
    a0 = angles[(len(angles) - 1) // 2]
    g0 = gaps[(len(gaps) - 1) // 2]
    s0 = struts[(len(struts) - 1) // 2]
    seen = set()
    rows = []
    for name, items in (("angle", [(a, g0, s0) for a in angles]), ("gap", [(a0, g, s0) for g in gaps]),
                        ("struts", [(a0, g0, s) for s in struts])):
        keep = [t for t in items if t not in seen]
        seen.update(keep)
        if keep:
            rows.append((name, keep))
    return rows


def joint_coupon(profile: ProcessProfile, *, angles_deg: Sequence[float] = DEFAULT_ANGLES,
                 gaps_um: Sequence[float] = DEFAULT_GAPS_UM, struts: Sequence[int] = DEFAULT_STRUTS,
                 name: str = "Joint_Coupon", layout: str = "sweep", tongue_layers: int = TONGUE_LAYERS,
                 controls: bool = True, order: Optional[str] = None,
                 pin_gaps_um: Sequence[float] = DEFAULT_PIN_GAPS_UM, pin_layers: int = PIN_LAYERS,
                 slot_fits_um: Sequence[float] = (),
                 ring_fits_um: Sequence[float] = ()) -> tuple[BuildPlan, list[JointFeature]]:
    """The joint coupon as a BuildPlan (mm) + its feature list (module doc).  ``plan.design`` holds what every layer
    is meant to cover (one trace per path at the 1-layer line width).  v1.3 (H2): ``pin_gaps_um`` — the pin-hinge
    row's gaps (empty: no row), ``pin_layers`` its height."""
    angles = [float(a) for a in angles_deg]
    gaps = [float(g) for g in gaps_um]
    sts = [int(s) for s in struts]
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS} (got {layout!r})")
    if not angles or not gaps or not sts:
        raise ValueError("joint_coupon(): angles, gaps and struts need at least one value each")
    if any(not 0 < a <= 90 for a in angles):
        raise ValueError(f"joint_coupon(): angles in (0, 90] degrees from the substrate (got {angles})")
    if any(g <= 0 for g in gaps):
        raise ValueError(f"joint_coupon(): gaps must be positive µm (got {gaps})")
    if any(s < 1 for s in sts) or any(float(s) != int(s) for s in struts):
        raise ValueError(f"joint_coupon(): struts are whole numbers ≥ 1 (got {list(struts)})")
    if int(tongue_layers) < 1:
        raise ValueError("joint_coupon(): tongue_layers must be ≥ 1")
    pgaps = [float(g) for g in (pin_gaps_um or ())]
    if any(g <= 0 for g in pgaps):
        raise ValueError(f"joint_coupon(): pin gaps must be positive µm (got {pgaps})")
    if pgaps and int(pin_layers) < 1:
        raise ValueError("joint_coupon(): pin_layers must be ≥ 1")
    sfits = [float(g) for g in (slot_fits_um or ())]     # v1.7 work-package: the slotted-loop row (opt-in)
    if any(g <= 0 for g in sfits):
        raise ValueError(f"joint_coupon(): slot fits must be positive µm (got {sfits})")
    rfits = [float(g) for g in (ring_fits_um or ())]     # v1.7 work-package: the flat slotted-ring row (opt-in)
    if any(g <= 0 for g in rfits):
        raise ValueError(f"joint_coupon(): ring fits must be positive µm (got {rfits})")
    plan = BuildPlan(name=name, profile=profile, passes=1, cal_box_mm=None, order="nearest")
    feats: list[JointFeature] = []
    L = profile.line_width_mm
    pitch_x = TONGUE_LEN_MM + COL_GAP_MM
    rows = _rows(angles, gaps, sts, layout)
    if controls:
        rows = rows + [("control", [(None, g, None) for g in gaps])]
    if pgaps:                                  # v1.3 (H2): the pin-hinge row
        rows = rows + [("pin", [(None, g, None) for g in pgaps])]
    if sfits:
        rows = rows + [("slot", [(None, g, None) for g in sfits])]
    if rfits:
        rows = rows + [("ring", [(None, g, None) for g in rfits])]
    y = 0.0
    x_max = 0.0
    for ri, (rname, items) in enumerate(rows):
        if rname == "pin":
            hw = max(pin_cell_sizes(profile, g)["half_h"] for _, g, _s in items)
        elif rname == "slot":
            hw = max(slot_cell_sizes(profile, g)["half_h"] for _, g, _s in items)
        elif rname == "ring":
            hw = max(ring_cell_sizes(profile, g)["half_h"] for _, g, _s in items)
        else:
            hw = max(_cell_halfwidth(profile, g, s if s else 1) for _, g, s in items)
        cy = y - hw
        px = 0.0
        for ci, (a, g, s) in enumerate(items):
            cx = TONGUE_LEN_MM / 2.0 + ci * pitch_x
            if rname == "pin":
                ps = pin_cell_sizes(profile, g)
                cx = px + ps["half_w"]
                px = cx + ps["half_w"] + COL_GAP_MM
                fid = pin_id(g)
                n = _add_pin(plan, profile, fid, cx, cy, g, int(pin_layers))
                feats.append(JointFeature(fid, "pin", None, g, None, int(pin_layers), (cx, cy),
                                          f"pin and hole, fit {g:g} µm: a {2 * ps['r_print'] * 1000:.0f} µm pin (one "
                                          f"drop column) in a ring with a {2 * ps['r_hole'] * 1000:.0f} µm hole, "
                                          f"{int(pin_layers)} layers, every wall vertical", None, n, rname))
                x_max = max(x_max, cx + ps["half_w"])
                continue
            if rname == "slot":
                ss = slot_cell_sizes(profile, g)
                cx = px + ss["half_w"]
                px = cx + ss["half_w"] + COL_GAP_MM
                fid = slot_id(g)
                n = _add_slot(plan, profile, fid, cx, cy, g)
                feats.append(JointFeature(fid, "slot", None, g, None, SLOT_LAYERS, (cx, cy),
                                          f"slotted loop, fit {g:g} µm a side: a standing U whose channel is "
                                          f"{ss['channel'] * 1000:.0f} µm edge to edge (one line + 2 × the fit), "
                                          f"{SLOT_LAYERS} layers, and a flat one-trace ring beside it to slide down it",
                                          None, n, rname))
                x_max = max(x_max, cx + ss["half_w"])
                continue
            if rname == "ring":                        # v1.7 work-package
                rs = ring_cell_sizes(profile, g)
                cx = px + rs["half_w"]
                px = cx + rs["half_w"] + COL_GAP_MM
                fid = ring_id(g)
                n = _add_ring(plan, profile, fid, cx, cy, g)
                feats.append(JointFeature(fid, "ring", None, g, None, RING_LAYERS, (cx, cy),
                                          f"flat slotted ring, fit {g:g} µm a side: a flat C-ring whose straight gap "
                                          f"is {rs['gap'] * 1000:.0f} µm edge to edge (one line + 2 × the fit), "
                                          f"{RING_LAYERS} layers, and a flat closed ring beside it to thread through "
                                          "the gap", None, n, rname))
                x_max = max(x_max, cx + rs["half_w"])
                continue
            if rname == "control":
                fid = f"C{g:g}"
                n = _add_control(plan, profile, fid, cx, cy, g, tongue_layers)
                feats.append(JointFeature(fid, "control", None, g, None, int(tongue_layers), (cx, cy),
                                          f"tongue + two strut feet, edge gap {g:g} µm, {int(tongue_layers)} layers, "
                                          "no arch", 2.0 * g + L * 1000.0, n, rname))
            else:
                fid = joint_id(a, g, s)
                lay = joint_layers(profile, a, g, tongue_layers=tongue_layers)
                n = _add_joint(plan, profile, fid, cx, cy, a, g, s, tongue_layers)
                feats.append(JointFeature(fid, "joint", a, g, s, lay["total"], (cx, cy),
                                          f"chevron {a:g}°, gap {g:g} µm, {s} trace strut(s), {lay['total']} layers "
                                          f"({lay['tongue']} tongue + {lay['lean']} lean at {lay['dx_mm'] * 1000:.3f} "
                                          f"µm/layer + {lay['cap']} cap)", 2.0 * g + L * 1000.0, n, rname))
            x_max = max(x_max, cx + TONGUE_LEN_MM / 2.0)
        y = cy - hw - ROW_GAP_MM
    # M: the orientation mark (one layer) at the lower-left corner
    m0 = (-0.25, y)
    plan.paths.append(PathFeature(k=0, kind="outline", vertices=[(m0[0], m0[1] + MARK_LEG_MM), m0,
                                                                 (m0[0] + MARK_LEG_MM, m0[1])],
                                  bulges=[0.0] * 3, layer_name="JC_M", id="M_k0"))
    feats.append(JointFeature("M", "mark", None, None, None, 1, m0, "L-shaped orientation mark (lower-left)",
                              None, 1, "mark"))
    plan.layers = []
    plan.design = _design(plan)
    if order:
        plan.order = order                     # the print order the time (travel) is counted in
    n_j = sum(1 for f in feats if f.group == "joint")
    n_c = sum(1 for f in feats if f.group == "control")
    n_p = sum(1 for f in feats if f.group == "pin")
    n_s = sum(1 for f in feats if f.group == "slot")
    n_r = sum(1 for f in feats if f.group == "ring")
    t = _time_text(plan)
    plan.scale_note = (f"joint coupon ({layout}): {n_j} chevron joint(s) + {n_c} control gap(s)"
                       + (f" + {n_p} pin(s) and hole(s)" if n_p else "")
                       + (f" + {n_s} slotted loop(s)" if n_s else "")
                       + (f" + {n_r} flat slotted ring(s)" if n_r else "")
                       + f" to measure; {plan.n_layers} layers, {t} (ours)")
    plan.extra_header = [
        "Joint coupon (ajslice v1.0): chevron joints (tongue under an inverted-V arch) + plain gaps as controls — "
        "measure gap open / arch stood / released, fill <name>_joint_measurements.csv, fit -> joint_min_gap_um, "
        "joint_max_span_um.",
        f"Layout {layout}: " + "; ".join(f"row {r}: " + ", ".join(
            (f"C{g:g}" if r == "control" else pin_id(g) if r == "pin" else slot_id(g) if r == "slot"
             else ring_id(g) if r == "ring" else joint_id(a, g, s)) for a, g, s in items)
            for r, items in rows),
        f"Gaps are edge to edge at the 1-layer line width ({L * 1000:g} um), like the calibration gap comb; strut "
        f"traces overlap {TRACE_OVERLAP:.0%} [ASSUMED]; estimated {t} (ours).",
        "Material (process rule): LFP may fracture even after drying or sintering; metal is more forgiving — "
        "print one coupon per ink."]
    if n_p:
        plan.extra_header.append(
            f"Pins and holes (v1.4): the optimizer's pin (one drop column) in a ring, fits "
            f"{', '.join(f'{g:g}' for g in pgaps)} um all round, {int(pin_layers)} layers — measure 'turns' (the ring "
            "turns freely around its pin); the fit gives joint_fit_um, the fit the optimizer's pins use (ours).")
    if n_s:
        plan.extra_header.append(
            f"Slotted loops (v1.7): a standing U whose channel is one line + 2 x the fit "
            f"({', '.join(f'{g:g}' for g in sfits)} um a side), and a flat ring to slide down it — measure 'slides'; "
            "the smallest fit that slid is given in the fit's notes, for the record: the optimizer sizes slotted forms "
            "from joint_fit_um (ours).")
    if n_r:
        plan.extra_header.append(
            f"Flat slotted rings (v1.7): a flat C-ring whose straight gap is one line + 2 x the fit "
            f"({', '.join(f'{g:g}' for g in rfits)} um a side), and a flat closed ring to thread through it — measure "
            "'threads'; the smallest fit that threaded is given in the fit's notes, for the record: the optimizer "
            "sizes slotted forms from joint_fit_um (ours).")
    return plan, feats


def _design(plan: BuildPlan) -> dict:
    import shapely
    from shapely.geometry import LineString
    lw = plan.profile.line_width_mm
    by_k: dict = {}
    cache: dict = {}
    for pf in plan.paths:
        key = (tuple(pf.vertices), tuple(pf.bulges), bool(pf.closed))
        if key not in cache:
            if pf.closed or any(abs(b) > 1e-12 for b in pf.bulges):     # v1.3 (H2): the pin row's circles / arcs
                from .preview.frames import path_polyline
                pts = [tuple(q) for q in path_polyline(pf)]
                cache[key] = shapely.buffer(LineString(pts), lw / 2.0, quad_segs=4)
            else:
                cache[key] = shapely.buffer(LineString(pf.vertices), lw / 2.0, quad_segs=4)
        by_k.setdefault(pf.k, []).append(cache[key])
    d = float(plan.profile.droplet_mm)
    for c in plan.columns or []:                      # v1.4: the pin row's columns (each drop's printed disc)
        for (k, x, y) in c.centers:
            by_k.setdefault(k, []).append(shapely.Point(x, y).buffer(                         # v1.6 M1
                printed_arc_radius_mm(c.radius_mm, d, plan.profile.arc_stroke_mm), quad_segs=16))
    return {k: shapely.union_all(gs) for k, gs in sorted(by_k.items())}


def coupon_seconds(plan: BuildPlan) -> Optional[float]:
    """The coupon's total print time (s): deposition + travel + shutter cycles, as the .lsp TIME line, the slice summary
    and the app give it (`pipeline.print_time_block` with `lisp.order.plan_travel` of the plan in its print order)."""
    try:
        from .lisp.order import plan_travel
        from .pipeline import print_time_block
        pt = print_time_block(plan, plan_travel(plan))
        return pt.get("total_seconds") or pt.get("seconds")
    except Exception:
        return None


def _time_text(plan: BuildPlan) -> str:
    try:
        s = coupon_seconds(plan)
        if s:
            return f"≈ {s / 60.0:.0f} min of printing ({plan.predicted_features():,} features)"
    except Exception:
        pass
    return f"{plan.predicted_features():,} features"


# --------------------------------------------------------------------------- #
# the measurement sheet and the fit
# --------------------------------------------------------------------------- #
def joint_sheet_rows(feats: Sequence[JointFeature]) -> list[dict]:
    rows = []
    for f in feats:
        for measure, note in MEASURES.get(f.group, ()):
            rows.append({"feature_id": f.id, "group": f.group,
                         "angle_deg": "" if f.angle_deg is None else f"{f.angle_deg:g}",
                         "gap_um": "" if f.gap_um is None else f"{f.gap_um:g}",
                         "struts": "" if f.struts is None else str(f.struts),
                         "span_um": "" if f.span_um is None else f"{f.span_um:.1f}",
                         "n_layers": str(f.n_layers), "design": f.design, "measure": measure, "unit": "yes/no",
                         "measured": "", "notes": note})
    return rows


def joint_sheet_csv(feats: Sequence[JointFeature]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=SHEET_COLUMNS, lineterminator="\n")
    w.writeheader()
    for r in joint_sheet_rows(feats):
        w.writerow(r)
    return buf.getvalue()


def read_joint_sheet(src) -> list[dict]:
    """Rows from a filled sheet: a path, CSV text, or rows (dicts)."""
    from .calibration import read_sheet
    return read_sheet(src)


def _num(v) -> Optional[float]:
    from .calibration import _num as num
    return num(v)


def _yes(v) -> Optional[bool]:
    from .calibration import _yes as yes
    return yes(v)


def fit_joint_report(rows_or_csv) -> tuple[dict, list[str]]:
    """({"joint_min_gap_um", "joint_max_span_um", "joint_fit_um"}, notes) — see `fit_joint`."""
    from .calibration import _threshold
    rows = read_joint_sheet(rows_or_csv)
    if not rows:
        raise ValueError("the sheet has no rows (expected the joint coupon's measurement sheet with a header line)")
    if not any({"feature_id", "measure", "measured"} <= set(r) for r in rows):
        raise ValueError("no 'feature_id', 'measure' and 'measured' columns (not the joint coupon's measurement sheet)")
    by: dict = {}
    for r in rows:
        fid = str(r.get("feature_id", "")).strip()
        by.setdefault(fid, {"row": r})[str(r.get("measure", "")).strip()] = _yes(r.get("measured"))
    notes = []
    gap_ok: dict = {}
    span_ok: dict = {}
    turn_ok: dict = {}
    slide_ok: dict = {}
    thread_ok: dict = {}
    for fid, d in by.items():
        r = d["row"]
        g, span = _num(r.get("gap_um")), _num(r.get("span_um"))
        if g is not None and d.get("threads") is not None:  # v1.7 work-package: the flat slotted-ring row
            thread_ok[g] = thread_ok.get(g, True) and bool(d["threads"])
            continue
        if g is not None and d.get("slides") is not None:  # v1.7 work-package: the slotted-loop row
            slide_ok[g] = slide_ok.get(g, True) and bool(d["slides"])
            continue
        if g is not None and d.get("turns") is not None:   # v1.3 (H2): the pin-hinge row
            turn_ok[g] = turn_ok.get(g, True) and bool(d["turns"])
            continue
        if g is not None and d.get("gap_open") is not None:
            ok = bool(d["gap_open"]) and d.get("released") is not False
            gap_ok[g] = gap_ok.get(g, True) and ok
        if span is not None and d.get("arch_stood") is not None:
            span_ok[span] = span_ok.get(span, True) and bool(d["arch_stood"])
    min_gap, n1 = _threshold(sorted(gap_ok.items()), larger_is_easier=True)
    max_span, n2 = _threshold(sorted(span_ok.items()), larger_is_easier=False)
    fit_gap, n3 = _threshold(sorted(turn_ok.items()), larger_is_easier=True) if turn_ok else (None, [])
    notes += [f"gaps: {n}" for n in n1] + [f"arch spans: {n}" for n in n2] + [f"pins: {n}" for n in n3]
    if min_gap is not None and min_gap == min(gap_ok):
        notes.append("every gap stayed open — the joint gap may be smaller than the smallest printed")
    if max_span is not None and max_span == max(span_ok):
        notes.append("every arch stood — the arch span may be larger than the widest printed")
    if gap_ok and min_gap is None:
        notes.append("no gap stayed open — print wider gaps")
    if span_ok and max_span is None:
        notes.append("no arch stood — print steeper or thicker arches")
    if fit_gap is not None and fit_gap == min(turn_ok):
        notes.append("every pin turned — the pin fit may be smaller than the smallest printed")
    if turn_ok and fit_gap is None:
        notes.append("no pin turned — print wider pin fits")
    out = {"joint_min_gap_um": min_gap, "joint_max_span_um": max_span, "joint_fit_um": fit_gap}
    # Tartnik 1.7a row T (2026-11-23): the slotted-loop and flat slotted-ring rows give their fit as a NOTE, not as a
    # value of the report: nothing reads a slot or ring fit — the optimizer sizes both slotted forms from the pin fit
    # (``joint_fit_um``, `optimize.pins.pin_clearance_mm`), and `joint_preset_table` writes only the three values above.
    # A report value nothing reads would look like a setting; the note keeps the measurement for the user.
    if slide_ok:                                       # (v1.7 work-package: only when the sheet has the slotted-loop row)
        slot_fit, n4 = _threshold(sorted(slide_ok.items()), larger_is_easier=True)
        notes += [f"slotted loops: {n}" for n in n4]
        if slot_fit is None:
            notes.append("no ring slid down its channel — print wider slot fits")
        else:
            notes.append(f"slotted loops: the smallest fit that slid, with every wider one sliding: {slot_fit:g} µm — "
                         + UNUSED_FIT_TAIL)
    if thread_ok:                                      # (v1.7 work-package: only when the sheet has the flat slotted-ring row)
        ring_fit, n5 = _threshold(sorted(thread_ok.items()), larger_is_easier=True)
        notes += [f"flat slotted rings: {n}" for n in n5]
        if ring_fit is None:
            notes.append("no ring threaded its C-ring's gap — print wider ring fits")
        else:
            notes.append(f"flat slotted rings: the smallest fit that threaded, with every wider one threading: "
                         f"{ring_fit:g} µm — " + UNUSED_FIT_TAIL)
    return out, notes


#: Tartnik 1.7a row T: what the slot / ring fit notes say about their use
UNUSED_FIT_TAIL = ("for your records; the optimizer sizes slotted loops and rings from the pin fit (joint_fit_um), not "
                   "from this row")


def fit_joint(rows_or_csv) -> dict:
    """{"joint_min_gap_um": the smallest gap that stayed open (and released, where measured) with every wider gap open,
    over the joints and the controls; "joint_max_span_um": the widest arch span (tongue + both gaps) that stood with
    every narrower one standing; v1.3 (H2): "joint_fit_um": the smallest pin-hinge gap that turned freely with every
    wider one turning} — None where the sheet has no answer.  For the preset table (`model` fields)."""
    return fit_joint_report(rows_or_csv)[0]


def joint_preset_table(fitted: dict, base_nozzle, *, preset_id: str, ink: str = "", when: Optional[str] = None,
                       table_path: Optional[str] = None) -> dict:
    """The current preset table with one new entry `preset_id`: the base preset's values with the joint coupon's
    fitted ``joint_min_gap_um`` / ``joint_max_span_um`` / ``joint_fit_um`` on top (each with a 'measured …' note) — what
    `calibration.preset_table` writes for the calibration coupon.  Write it to a JSON file and point AJSLICE_NOZZLES
    at it; G5 (`optimize.joints`) then uses the gap and the arch span."""
    import datetime as _dt
    import json
    import os
    from .model import _DEFAULT_PRESET_FILE
    src = Path(table_path or os.environ.get("AJSLICE_NOZZLES") or _DEFAULT_PRESET_FILE)
    table = json.loads(src.read_text(encoding="utf-8"))
    presets = table["presets"]
    base = dict(presets.get(str(base_nozzle)) or presets.get(base_nozzle) or {})
    if not base:
        raise KeyError(f"base preset {base_nozzle!r} not in {src}")
    when = when or _dt.date.today().isoformat()
    tag = f"measured {when}{f', ink {ink}' if ink else ''} on the ajslice joint coupon — fit (ours)"
    notes = dict(base.get("notes") or {})
    entry = {k: v for k, v in base.items() if k not in ("notes", "calibration")}
    entry["label"] = f"{base.get('label', base_nozzle)} — joints measured {when}{f' ({ink})' if ink else ''}"
    what = {"joint_min_gap_um": "the smallest gap that stayed open (and released) with every wider one open",
            "joint_max_span_um": "the widest arch span (tongue + both gaps) that stood with every narrower one",
            "joint_fit_um": "the smallest pin fit that turned freely with every wider one turning"}
    for k, v in fitted.items():
        if k in what and v is not None:
            entry[k] = round(float(v), 2)
            notes[k] = f"{tag}: {what[k]}"
    entry["notes"] = notes
    presets[preset_id] = entry
    table["presets"] = presets
    return table


# --------------------------------------------------------------------------- #
# the map
# --------------------------------------------------------------------------- #
def joint_map_png(plan: BuildPlan, feats: Sequence[JointFeature], *, width_px: int = 1400) -> bytes:
    """A labelled plan view of the coupon (which joint is where; ids as in the measurement sheet)."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from .preview.frames import BG, GRID, TEXT, TICK, path_polyline
    xs, ys = [], []
    for pf in plan.paths:
        for x, y in pf.vertices:
            xs.append(x)
            ys.append(y)
    x0, x1, y0, y1 = min(xs) - 0.3, max(xs) + 0.3, min(ys) - 0.2, max(ys) + 0.35
    aspect = (y1 - y0) / (x1 - x0)
    fig = Figure(figsize=(width_px / 100, width_px * aspect / 100 + 0.6), dpi=100, facecolor=BG)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.06, 0.05, 0.92, 0.9])
    ax.set_facecolor(BG)
    seen = set()
    for pf in plan.paths:
        sig = (pf.id.split("_k")[0], tuple(pf.vertices))
        if sig in seen:
            continue
        seen.add(sig)
        pl = path_polyline(pf)
        color = "#8A9099" if pf.layer_name == "JC_ARCH" else TEXT
        ax.plot(pl[:, 0], pl[:, 1], color=color, lw=0.6 if pf.layer_name == "JC_ARCH" else 1.2)
    for f in feats:
        if f.group == "mark":
            continue
        top = f.xy_mm[1] + (pin_cell_sizes(plan.profile, f.gap_um)["half_h"] if f.group == "pin" else
                            _cell_halfwidth(plan.profile, f.gap_um or 0.0, f.struts or 1))
        ax.annotate(f.id, (f.xy_mm[0], top), xytext=(0, 3), textcoords="offset points", ha="center",
                    color="#FDB515", fontsize=8, fontweight="bold")
    rows: dict = {}
    for f in feats:
        if f.group != "mark":
            rows.setdefault(f.row, f.xy_mm[1])
    for r, yv in rows.items():
        ax.text(x0 + 0.02, yv, r, color=TICK, fontsize=8, va="center")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.grid(color=GRID, lw=0.5)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=TICK, labelsize=8)
    ax.set_xlabel("x (mm)", color=TICK)
    ax.set_ylabel("y (mm)", color=TICK)
    ax.set_title(f"{plan.name} — joint coupon map (tongue under each arch; grey = the arch's struts as they lean in; "
                 "P = pins in rings; the L mark is the lower-left corner)", color=TEXT, fontsize=10,
                 loc="left")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG)
    return buf.getvalue()


__all__ = ["DEFAULT_ANGLES", "DEFAULT_GAPS_UM", "DEFAULT_PIN_GAPS_UM", "DEFAULT_STRUTS", "JointFeature", "LAYOUTS",
           "PIN_LAYERS", "fit_joint", "pin_cell_sizes",
           "fit_joint_report", "joint_coupon", "joint_layers", "joint_map_png", "joint_sheet_csv", "joint_sheet_rows",
           "read_joint_sheet"]
