"""
ajslice.gui.optimizer — "Optimize for AJ…": the optimizer sheet and the candidate compare (v1.0;
docs/PLAN_v1.0.md §3 E, H).

A detail is redesigned to keep the general appearance, not cut away (unless a trimmed design is asked for, below), and
the overall volume is key.  The two intents: as much infill and solid geometry as possible (3D battery style), or the
design elements preserved.

* the sheet asks for the intent (`optimize.INTENT_LABELS`), the target envelope (height 500 µm, max width 8,000 µm —
  `contracts.DEFAULT_*`, user-editable), the preset (default 300-LFP) and "Also offer a trimmed design" (off; the
  one option that cuts material away, explained in place with a before / after picture — `TRIM_LABEL`);
* Run calls `ajslice.optimize.candidates.optimize(...)` — v1.1 Phase 3 (G3, PLAN D3): in its OWN process
  (`optimize.worker`, spawn): progress over a queue, Cancel ends the process at once, a crash or memory death of the
  worker shows "The optimizer stopped unexpectedly (exit code N) — the app is fine; …" with its last log lines; the
  window stays usable (the sheet can be closed while it runs; its own controls are disabled except Cancel);
* the candidates side by side: before / after in the workspace's 3D model view (`view3d.make_model_view`), the
  deviation heatmap from `Candidate.heat` (added warm, removed cool, with its legend), the scores in plain labels, a
  "What changed" dropdown (each `OpReport.summary` and its details), and *Use this design* — the window saves it with
  `candidates.save_candidate` into a NEW folder and opens it as the current result (the original is never changed).

The GUI computes no score: every number comes from `Candidate.metrics` / `OpReport` (contracts.py).
"""
from __future__ import annotations

import logging
import math
import re
import time
from typing import Any, Callable, Optional, Sequence

import numpy as np
from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout,
                               QHeaderView, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..optimize.contracts import (DEFAULT_MAX_WIDTH_MM, DEFAULT_PRESET, DEFAULT_TARGET_HEIGHT_MM, INTENT_LABELS,
                                  INTENTS, OPERATOR_NAMES)
from ..services import helpers as H
from ..services import jobs as J
from ..services import plain as P
from . import style as S
from . import tokens as T
from . import viewdata as VD
from .sheets import Sheet
from .widgets import (Banner, Button, CurrentStack, InfoButton, NumberField, ParamRow, ProgressBar, ProgressFeed,
                      SegmentedControl, StatusLine, WhyDropdown, WrapLabel, clear_layout, label, must_read, overline,
                      set_line, set_prop, split_line)

log = logging.getLogger("ajslice.gui")
SP = T.SPACE
#: one line per intent (plain words)
INTENT_HELP = {
    "solid": "Maximize the printed volume — thick walls, fewer and larger cells (3D battery style).",
    "preserve": "Keep the recognizable elements — hull, legs, bodies, the pattern — by redesigning them. A design that "
                "loses one is shown only when no design that keeps them all prints.",
}
#: the one optimizer option that cuts material away: its name, its line in place, its tooltip, and what it means
#: under Preserve design (`candidates._pick`: a design that loses an element is hidden while one that keeps them all
#: prints). `candidates.REMOVAL_APP` and `services.plain.APP_CONTROL_FOR_FLAG` name the box by `TRIM_LABEL`.
TRIM_LABEL = "Also offer a trimmed design"
TRIM_LINE = "Adds one design cut back to what the critical angle can build; what reaches past it is lost."
TRIM_PRESERVE_LINE = "Preserve design hides it if it loses an element and a design keeping all prints."
TRIM_TIP = ("Off (default): no design is trimmed. On: the optimizer also makes one design cut back, layer by layer, "
            "so that no layer reaches out past the critical angle; whatever reached past it is lost (STL models "
            "only). The other designs are made as before.")
#: 1.9 (D1a, D1f): the option that lets an element that cannot print be lost — its name, its line in place (one caption
#: line), its tooltip.  On by default (`candidates.optimize`'s ``allow_loss``)
LOSS_LABEL = "Allow elements that cannot print to be lost"
LOSS_LINE = "If no design that keeps every hole and opening prints, offers those that lose the fewest."
LOSS_TIP = ("On (default): a hole, bore, opening or room may be lost only when no design that keeps it prints at this "
            "size. Then the designs that print and lose the fewest are offered, below any design that keeps them all, "
            "each naming what it loses, and a support may close a gap inside one body (never one between two bodies). "
            "Off: a design that closes one is never offered, and the run may end with no design.")
#: v1.3: the line under the intent — one short sentence; `INTENT_HELP` is its tooltip
#: v1.3 fix round (2026-11-07): the settings column's slice options — the defaults (left out of the sheet's line)
SLICE_DEFAULTS = {"order": "nearest", "edge": "auto", "thin": "widen", "growth": "auto"}
#: 1.9 (D2): an envelope edit re-reads "What Tartnik found" once typing pauses this long (ms; a GUI delay that
#: decides no result) [ASSUMED]
FOUND_DELAY_MS = 600
SLICE_TIP = ("Fill edges, print order, keep thin features and growth come from the settings column: the original's "
             "slice, every redesign's and the export use them.")


def slice_bits(o: dict) -> dict:
    """{option: its words} — "Path nearest", "edges auto", "widen thin" / "thin dropped", "growth auto"."""
    out = {}
    if o.get("order"):
        out["order"] = f"Path {o['order']}"
    if o.get("edge"):
        out["edge"] = f"edges {o['edge']}"
    if o.get("thin"):
        out["thin"] = "widen thin" if o["thin"] == "widen" else "thin dropped"
    if o.get("growth"):
        out["growth"] = f"growth {o['growth']}"
    return out


INTENT_LINE = {"solid": "Thick walls, fewer and larger cells.",
               "preserve": "Keeps the recognizable elements, redesigned."}
#: operator names in plain words (the "What changed" rows)
OP_LABELS = {
    "contour_harmonics": "Fewer, larger scallops",
    "lattice_coarsen": "Coarser lattice",
    "thicken_strokes": "Thicker lines",
    "widen_below": "Widened below",
    "trim_unsupported": "Trimmed overhangs",
    "abstract_members": "Members simplified",
    "lowpoly_rigid": "Low-poly body",
    "articulate_chevron": "Joints",          # v1.1 (G2): chevrons or strut brackets — the styles follow
    "widen_bores": "Bore opened",            # v1.1 F1: a bore the slice printed closed, widened with a wall round it
    "repair": "Repaired",                    # the 0-FAIL repair rounds (optimize.repair)
    "strut_support": "Struts under the roof",        # v1.6: drop struts under a ceiling
}
#: v1.1 (after F1): the element counts' plain names (`metrics.elements` keys) in the Elements row and "Kept"
ELEMENT_LABELS = {"holes": "holes", "holes_top": "openings from the top", "openings_front": "front openings",
                  "openings_side": "side openings", "bores": "bores", "bodies": "bodies", "symmetry": "symmetry",
                  "cell_um": "cell size"}


def element_label(key: str) -> str:
    return ELEMENT_LABELS.get(str(key), str(key).replace("_", " "))
POLL_MS = 100
#: the sheet's subtitle (v1.1 G2: true for a jointed design too — its Material line names the joint gaps it opens)
SUBTITLE = ("Redesign the shape so it prints — thicker, re-angled or coarser. Nothing is removed except the open gaps "
            "of a jointed design, and the overhangs of a trimmed design when you ask for one; the original stays as "
            "it is.")
#: v1.3: what the sheet shows under its title (`SUBTITLE` is its tooltip)
SUBTITLE_SHORT = "Redesigns the shape so it prints by aerosol jet (AJ). The original stays as it is."   # v1.4 (R16)
#: the height of every 3D view in the compare (px)
VIEW_H = 270
#: v1.3: what Find a size does (its note's tooltip)
#: v1.5 (S2): finished searches kept for this session, one per model and preset (ours)
FIND_MEMO_MAX = 4
#: v1.5 (S3): the compare page's size row — four sizes for any model
SIZE_LABELS = {"true": "True to scale", "mid1": "Between", "mid2": "Between", "design": "Design-optimized"}
SIZE_TIPS = {"true": "The size you asked for (the envelope), with its designs — the best fit.",
             "mid1": "A size between the size asked and Design-optimized: set it by its scale or its footprint.",
             "mid2": "A size between the size asked and Design-optimized: set it by its scale or its footprint.",
             "design": "The smallest footprint at which the whole geometry prints as designed — every bar at least "
                       "one line and every gap at least the clearance (est.) — checked by a real slice."}
FIND_TIP = ("Real optimizer runs, one height at a time, nearest the height asked first: 0.1, 0.5, 1, 1.5 and 2 × "
            "the height asked (in a box: five heights from 10 % of its height up to it), then up to 2 halving steps "
            "toward the height asked. A height passes when the model prints there as it is, or when a redesign prints "
            "and its outline matches the model's from the top, front and side by 70 % or more (est.). Each height "
            "also says how much of what prints lies outside your model and how much of the model is left unprinted "
            "(est.); more than 100 % outside or 30 % unprinted is marked with a warning, and the height is still "
            "offered. Of the heights that pass, the one that prints least outside your model is offered — the one "
            "nearest the height asked when they print alike. Each run has a short time budget per redesign and ends "
            "after 5 min at most. Only a tested height is offered.")
#: v1.3: the envelope's modes — the Size step's (height, scale, box + height scaled separately)
ENV_MODES = [("height", "Height", None, "A target height, capped by a max width (uniform scale)"),
             ("scale", "Scale ×", None, "A scale factor of the file as loaded (uniform)"),
             ("box", "Fit in a box", None, "Fit in a box X / Y / Z — as the Size step's")]   # v1.4 (R17): one name
ENV_INDEX = {"height": 0, "scale": 1, "box": 2}
#: 1.9 (B3, follow-up W4): the sheet's switch for how the optimizer's limits are counted (off = this computer's seconds,
#: as before; on = work, the same on every computer — the optimizer's `budget="work"`)
WORK_BUDGET_TEXT = "Same designs on any computer"
WORK_BUDGET_TIP = ("Off by default: each redesign's time limit is seconds of this computer's processor, so a slower or "
                   "busier computer may offer fewer designs. On: the limits count the work done instead (the same on "
                   "every computer), so a model gives the same designs anywhere and a slow computer takes longer "
                   "instead. Find a size's runs use it too; each of its runs still ends after 5 min at most.")
BOX_HELP = ("The largest size at which the model fits every limit given (blank = no limit), as the Size step's Fit in "
            "a box; with Scale height separately, X and Y share one factor and Z gets its own.")


# --------------------------------------------------------------------------- #
# the deviation heatmap (Candidate.heat: per-vertex signed distance, µm; + added, − removed)
# --------------------------------------------------------------------------- #
def bodies_model_data(mesh: Any, name: str, theme: str) -> Optional[VD.ModelData]:
    """v1.1 A7: the candidate's mesh, one colour per body (None for a one-body design)."""
    from . import design as D
    fc, legend = D.body_face_rgba(mesh, theme)
    if fc is None:
        return None
    md = VD.model_data(mesh, None, 1.0, name)
    return VD.apply_face_colors(md, mesh, fc, 1.0, legend)


def heat_scale_um(heat: np.ndarray) -> float:
    """The colour scale's end (µm): the 98th percentile of |heat|, at least 1 µm (ours, display only)."""
    h = np.abs(np.asarray(heat, dtype=float))
    h = h[np.isfinite(h)]
    if not len(h):
        return 1.0
    return max(1.0, float(np.percentile(h, 98)))


def heat_vertex_rgba(heat: np.ndarray, theme: str, hmax: Optional[float] = None) -> np.ndarray:
    """Per-vertex RGBA: neutral (the mesh colour) at 0, warm (axis_x) for added material, cool (axis_z) for removed —
    shades mixed from the theme's tokens (no new hex)."""
    pal = T.palette(theme)
    base = np.array(T.rgbaf(pal["mesh"], 1.0), dtype=np.float32)
    warm = np.array(T.rgbaf(pal["axis_x"], 1.0), dtype=np.float32)
    cool = np.array(T.rgbaf(pal["axis_z"], 1.0), dtype=np.float32)
    h = np.nan_to_num(np.asarray(heat, dtype=float), nan=0.0)
    t = np.clip(h / float(hmax or heat_scale_um(h)), -1.0, 1.0)[:, None].astype(np.float32)
    out = np.where(t >= 0, base + (warm - base) * t, base + (cool - base) * (-t))
    out[:, 3] = 1.0
    return out.astype(np.float32)


def heat_model_data(mesh: Any, heat: Optional[np.ndarray], *, name: str = "", theme: str = T.DEFAULT_THEME,
                    scale: float = 1.0) -> VD.ModelData:
    """`viewdata.model_data` of a candidate's mesh with the heatmap as face colours (each display face = the mean of its
    vertices' colours; a decimated display mesh takes the colour of the nearest full-mesh face) + its legend."""
    md = VD.model_data(mesh, None, scale, name)
    if heat is None or len(np.asarray(heat)) != len(np.asarray(mesh.vertices)):
        return md
    heat = np.asarray(heat, dtype=float)
    hmax = heat_scale_um(heat)
    vcol = heat_vertex_rgba(heat, theme, hmax)
    f0 = np.asarray(mesh.faces, dtype=np.int64)
    fcol_full = vcol[f0].mean(axis=1)
    if md.n_faces == len(f0):
        fcol = fcol_full
    else:                                                   # decimated: nearest full-mesh face centroid
        from scipy.spatial import cKDTree
        v0 = np.asarray(mesh.vertices, dtype=float) * 1000.0 * float(scale or 1.0) - np.array(md.offset_um)
        c_full = v0[f0].mean(axis=1)
        c_disp = md.vertices[md.faces].mean(axis=1)
        _, idx = cKDTree(c_full).query(c_disp)
        fcol = fcol_full[idx]
    md.face_rgba = fcol.astype(np.float32)
    pal = T.palette(theme)
    added = float(np.nanmax(heat)) if len(heat) else 0.0
    removed = float(np.nanmin(heat)) if len(heat) else 0.0
    md.legend = [("square", pal["axis_x"][:7], f"added material (up to {max(added, 0.0):,.0f} µm)"),
                 ("square", pal["mesh"][:7], "unchanged"),
                 ("square", pal["axis_z"][:7], f"removed (up to {abs(min(removed, 0.0)):,.0f} µm)")]
    return md


# --------------------------------------------------------------------------- #
# scores in plain labels (from Candidate.metrics — never computed here)
# --------------------------------------------------------------------------- #
def material_text(m: Any) -> str:
    """The material ratio in plain words: "Material ×1.78 · nothing removed" (contracts.Metrics.volume_ratio,
    removed_mm3) — v1.0: kept apart from the volume match, so added material never reads as a loss."""
    ratio = float(getattr(m, "volume_ratio", 1.0) or 0.0)
    removed = float(getattr(m, "removed_mm3", 0.0) or 0.0)
    added = float(getattr(m, "added_mm3", 0.0) or 0.0)
    # v1.6.0 (UI review UI-14): under 1,000 µm³ (less than one 30 µm drop) is float noise — "nothing removed"; a
    # real removal in µm³, never in scientific notation
    tail = " · nothing removed" if removed < 1e-6 else (" · nothing added" if added <= 1e-9 else
                                                         f" · {removed * 1e9:,.0f} µm³ removed")
    return f"Material ×{ratio:.2f}{tail}"


def score_lines(m: Any) -> list[tuple[str, str]]:
    """[(severity, plain label)] — "Printable: 0 failing layers", "Volume match 56%" (the volume IoU, explained in the
    scores dropdown), "Material ×1.78 · nothing removed", "Outline match (top / side) 98% / 91%", "Print time ~41 min"
    (contracts.Metrics; v1.0: the IoU is never called "kept")."""
    if m is None:
        return [("info", "No scores (the optimizer returned none)")]
    out = []
    fl = int(getattr(m, "fail_layers", 0) or 0)
    out.append(("ok" if fl == 0 else "fail", f"Printable: {fl:,} failing layer{'s' if fl != 1 else ''}"))
    dl = deviation_line(m)                                 # v1.6: what prints against the model's skin
    if dl:
        out.append(("info", dl))
    out.append(("info", f"Volume match {float(m.volume_iou):.0%}"))
    out.append(("info", material_text(m)))
    sil = dict(getattr(m, "silhouette_iou", None) or {})
    if sil:
        top, side = sil.get("top"), sil.get("side", sil.get("front"))
        if top is not None and side is not None:
            out.append(("info", f"Outline match (top / side) {float(top):.0%} / {float(side):.0%}"))
    if getattr(m, "print_time_s", None) is not None:
        out.append(("info", f"Print time {H.fmt_hours(float(m.print_time_s))}"))
    return out


#: v1.6: the compare card's deviation line starts with this (its tooltip names the juts)
DEVIATION_PREFIX = "Prints outside"


def _pct0(x: float) -> str:
    v = 100.0 * float(x)
    return "under 1 %" if 0.0 < v < 0.5 else f"{v:.0f} %"   # v1.6.0 (UI-32): never "<" in rich text


def deviation_line(m: Any) -> str:
    """v1.6: the two numbers of what the candidate PRINTS against the original's skin — "Prints outside
    11 % · unprinted 3 % (est.)" (`metrics.deviation_of`; "" when it was not measured).  1.9: the first number is the
    share of what prints that lies outside the original (`metrics.outside_share`, at most 100 %); it was the area outside
    ÷ the original's area, which read "1698 %" on a thickened lattice."""
    from ..optimize.metrics import deviation_of, outside_share
    dv = deviation_of(m)
    if not dv:
        return ""
    return f"{DEVIATION_PREFIX} {_pct0(outside_share(dv))} · unprinted {_pct0(dv['left_unprinted'])} (est.)"


def _area_times(ratio: float) -> str:
    """An area as a multiple of the original's: "0.12 ×", "9.9 ×" (two significant figures)."""
    return f"{float(ratio):.2g} ×"


def deviation_tip(m: Any) -> str:
    """The deviation line's tooltip: what the two numbers are, and how far the print juts out (est.)."""
    from ..optimize.metrics import deviation_of, outside_share
    dv = deviation_of(m)
    if not dv:
        return ""
    return (f"What this design prints, against the original's skin at this size: {_pct0(outside_share(dv))} of what "
            f"it prints lies outside the original (an area {_area_times(dv['printed_outside'])} the original's own; "
            f"the farthest {float(dv['largest_jut_um']):,.0f} µm out, 95 % within {float(dv['p95_jut_um']):,.0f} µm) "
            f"and {_pct0(dv['left_unprinted'])} of the original is left unprinted (est., on "
            f"{int(dv.get('heights') or 0):,} layers).")


#: v1.3: the score rows that compare the shape with the original — a Jointed design whose
#: parts print laid apart is scored as assembled (`candidates.assembled_stack`), and these rows say so in their tooltip
ASSEMBLED_ROWS = ("Volume match", "Material", "Outline match")
ASSEMBLED_TIP = ("Scored as assembled: each part that prints apart on the plate is moved back to its place before it "
                 "is compared with the original.")


def assembled_scores(c: Any) -> bool:
    """The candidate's shape scores are for its assembled pose (`stack.meta["scored_as"]`)."""
    return str(((getattr(getattr(c, "stack", None), "meta", None) or {}).get("scored_as")) or "") == "assembled"


def fail_model_data(mesh: Any, fail_layers: Sequence[int], layer_h_mm: float, *, name: str = "",
                    theme: str = T.DEFAULT_THEME) -> VD.ModelData:
    """v1.3: a not-printable design with its failing layers marked — the faces on a failing layer in the
    theme's fail colour, the rest in the mesh colour, with a legend."""
    md = VD.model_data(mesh, None, 1.0, name)
    pal = T.palette(theme)
    f0 = np.asarray(mesh.faces, dtype=np.int64)
    if not len(f0):
        return md
    v = np.asarray(mesh.vertices, dtype=float)
    z = v[f0][:, :, 2].mean(axis=1) - float(v[:, 2].min())
    k = np.floor(z / max(float(layer_h_mm), 1e-12)).astype(np.int64)
    bad = np.isin(k, np.asarray(sorted(int(x) for x in fail_layers), dtype=np.int64))
    base = np.array(T.rgbaf(pal["mesh"], 1.0), dtype=np.float32)
    red = np.array(T.rgbaf(pal["fail"], 1.0), dtype=np.float32)
    fc = np.where(bad[:, None], red[None, :], base[None, :]).astype(np.float32)
    n = len(set(int(x) for x in fail_layers))
    legend = [("square", pal["fail"][:7], f"failing layers ({n:,})"), ("square", pal["mesh"][:7], "prints")]
    return VD.apply_face_colors(md, mesh, fc, 1.0, legend)


def closest_views(cand: Any, fail_layers: Sequence[int], profile: Any, theme: str) -> tuple:
    """(the failing layers marked, the plain shape) of a not-printable design — its mesh made here when it has none
    (`stack.stack_to_mesh`, each body its own shell; slow on a large design: the sheet runs it in the background)."""
    mesh = getattr(cand, "mesh", None)
    if mesh is None:
        from ..optimize.stack import stack_to_mesh
        mesh = stack_to_mesh(cand.stack, per_body=True, profile=profile)
        cand.mesh = mesh
    md = fail_model_data(mesh, fail_layers, float(cand.stack.layer_height_mm), name="closest attempt", theme=theme)
    return md, VD.model_data(mesh, None, 1.0, "closest attempt")


def _um_text(um: Optional[float]) -> str:
    """A size as the header says it: mm from 1 mm up ("4 mm"), else µm ("150 µm")."""
    if um is None:
        return "—"
    return f"{um / 1000.0:.4g} mm" if um >= 1000.0 else f"{um:,.4g} µm"


def _mm(v_mm: Optional[float]) -> str:
    """A footprint side: "28.5 mm" from 1 mm up, else "714 µm"."""
    if v_mm is None:
        return "—"
    return f"{v_mm:,.1f} mm" if v_mm >= 1.0 else f"{v_mm * 1000.0:,.0f} µm"


def size_line(req: Optional[dict], height_um: Optional[float] = None) -> str:
    """The envelope in one short line (v1.3): "Box 4 × 4 mm × 150 µm · 100 µm tall" (the box, then the
    height it gives — with the height separate it is the box's Z, else Z is a limit and a flat part may end lower),
    "×0.025 · 350 µm tall",
    "500 µm tall · ≤ 8 mm wide" — `height_um` the height the envelope gives, when known."""
    if not req:
        return ""
    mode = str(req.get("mode") or "height")
    if mode == "box":
        b = (list(req.get("box_um") or []) + [None] * 3)[:3]
        t = [_um_text(v) for v in b]
        for i in (0, 1):                               # "4 × 4 mm": a unit said once where two neighbours share it
            if t[i] != "—" and t[i + 1] != "—" and t[i].split()[-1] == t[i + 1].split()[-1]:
                t[i] = t[i].rsplit(" ", 1)[0]
        tall = f" · {height_um:,.0f} µm tall" if height_um else ""
        return f"Box {t[0]} × {t[1]} × {t[2]}{tall}" + (" · height separate" if req.get("separate") else "")
    if mode == "scale":
        h = f" · {height_um:,.0f} µm tall" if height_um else ""
        return f"×{float(req.get('scale') or 0.0):.4g}{h}"
    h = req.get("height_um")
    w = req.get("max_width_um")
    # v1.4 (R12): one unit — µm, as the field beside it
    return (f"{float(h):,.0f} µm tall" if h else "height —") + (f" · ≤ {float(w):,.0f} µm wide" if w else "")


#: "about N µm tall" in an optimizer sentence — an estimate the yellow box marks unless the session tested it
_ABOUT_H = re.compile(r"about ([\d,]+(?:\.\d+)?) µm tall\)?")


def mark_estimates(text: str, tested: Callable[[float], Optional[bool]]) -> str:
    """v1.3: each height an optimizer sentence names ("a larger size (about 1,240 µm tall)") says whether it
    was tested — "… (about 1,240 µm tall — estimate, not tested)" — or what the test gave."""
    def sub(m) -> str:
        h = float(m.group(1).replace(",", ""))
        t = tested(h)
        tail = m.group(0)[len(f"about {m.group(1)} µm tall"):]
        word = {None: "estimate, not tested", True: "tested: prints", False: "tested: fails too"}[t]
        return f"about {m.group(1)} µm tall — {word}{tail}"
    return _ABOUT_H.sub(sub, str(text or ""))


def score_rationale(m: Any) -> P.Rationale:
    """The scores dropdown: what each score measures, with the candidate's numbers (contracts.Metrics)."""
    if m is None:
        return P.Rationale(heading="", rows=[("Scores", "none")])
    sil = dict(getattr(m, "silhouette_iou", None) or {})
    from ..optimize.metrics import deviation_of, outside_share
    dv = deviation_of(m)                                   # v1.6: the deviation from the original's skin
    # 1.9: the share of what prints (≤ 100 %), the area as a multiple of the original's beside it
    rows = ([("Prints outside", f"{_pct0(outside_share(dv))} of what prints ({_area_times(dv['printed_outside'])} the "
                                f"original's area) · farthest {float(dv['largest_jut_um']):,.0f} µm · 95 % within "
                                f"{float(dv['p95_jut_um']):,.0f} µm"),
             ("Left unprinted", f"{_pct0(dv['left_unprinted'])} of the original")] if dv else [])
    rows += [("Volume match", f"{float(m.volume_iou):.1%} (IoU)"),
            ("Material", f"×{float(m.volume_ratio):.3g} of the original"),
            ("Added", f"{float(m.added_mm3):.4g} mm³"), ("Removed", f"{float(m.removed_mm3):.4g} mm³")]
    if sil:
        rows.append(("Outline match", " · ".join(f"{k} {float(v):.0%}" for k, v in sil.items())))
    rows.append(("Surface distance", f"mean {float(m.mean_dist_um):,.1f} µm · max {float(m.max_dist_um):,.1f} µm"))
    el = dict(getattr(m, "elements", None) or {})
    if el:
        # v1.1 fix round 2 (F4): an unchanged count is said once ("holes 8, same"), never "8 → 8"
        rows.append(("Elements", " · ".join((f"{element_label(k)} {v[0]}, same" if str(v[0]) == str(v[1]) else
                                             f"{element_label(k)} {v[0]} → {v[1]}")
                                            if isinstance(v, (tuple, list)) and len(v) == 2
                                            else f"{element_label(k)} {v}" for k, v in el.items())))
    if getattr(m, "warn_layers", None):
        rows.append(("To check", f"{int(m.warn_layers):,} WARN layers"))
    if getattr(m, "coverage", None) is not None:
        rows.append(("Coverage", f"{float(m.coverage):.1%} of the filled sections"))
    bullets = ([f"Prints outside / unprinted = what this design PRINTS (each line at its printed width, each drop at "
                f"its printed size) laid over the original's skin at this size, on {int(dv.get('heights') or 0):,} "
                "layers: the share of what it prints that lies outside the original, and the share of the original "
                "left unprinted (est.)."] if dv else [])
    bullets += ["Volume match = the volume both shapes share ÷ the volume of the two together (IoU): 100% is the same "
               "shape. Added material lowers it too — it is a match, not what was kept.",
               "Material = the new volume ÷ the original's: above 1 means material was added (more material "
               "and thicker walls are fine).",
               "Outline match = the same IoU for the top / front / side views (silhouettes)."]
    basis = ["Ranking: printable first, then how close what prints stays to your model (as-printed match), then "
             "volume match, outline match, print time (optimize.candidates, est.).",
             "Measured against the original at the same envelope (optimize.metrics.compare, voxels ≈ half a bead)."]
    return P.Rationale(heading="", rows=rows, bullets=bullets, basis=basis)


def score_basis(m: Any) -> list[str]:
    """The scores' explanation as plain lines (kept for callers of v1.0 B1; the pane shows `score_rationale`)."""
    r = score_rationale(m)
    return [f"{k}: {v}" for k, v in r.rows] + list(r.bullets)


def _el_value(k: str, v: Any) -> str:
    """An element count / size as the "What changed" line says it (cell sizes in µm, numbers without trailing .0)."""
    if isinstance(v, float):
        v = f"{v:.4g}"
    return f"{v} µm" if str(k).endswith("_um") else str(v)


def kept_line(eb: dict, ea: dict) -> str:
    """An operator's element counts before → after, honestly (v1.1 fix round 2, F4): what changed as
    "a → b", what did not as its one value ("Kept: 8 holes"), an unknown side left out — never "—" or "a → a".
    "" when there is nothing to say."""
    changed, same = [], []
    for k in dict.fromkeys([*eb, *ea]):
        a, b = eb.get(k), ea.get(k)
        if a is None and b is None:
            continue
        lab = element_label(k)
        if k == "symmetry":                             # 1 = none, 0 = round: say only an order that means something
            if a == b and a in (None, 1):
                continue
        if a is None:
            changed.append(f"{lab} {_el_value(k, b)}")
        elif b is None:
            continue                                    # the after side is unknown: nothing true to say
        elif str(a) == str(b) or (isinstance(a, (int, float)) and isinstance(b, (int, float)) and float(a) == float(b)):
            same.append(f"{lab} {_el_value(k, a)}")
        else:
            changed.append(f"{lab} {_el_value(k, a)} → {_el_value(k, b)}")
    bits = []
    if changed:
        bits.append("Changed: " + ", ".join(changed) + ".")
    if same:
        bits.append("Kept: " + ", ".join(same) + ".")
    return " ".join(bits)


#: v1.1 fix round 2 (F4, check 1b): the design elements on the pane itself — (one, several) per kind
_EL_NAMES = {"front": ("Front opening", "front openings"), "side": ("Side opening", "side openings"),
             "hole": ("Hole", "holes"), "bore": ("Bore", "bores"),
             "roofed": ("Hollow under a flat ceiling", "hollows under flat ceilings"),
             # v1.1 fix round 3 (E1): a room / space is kept, a recess may be filled
             "space": ("Room under a roof", "rooms under roofs"), "recess": ("Recess", "recesses"),
             "socket": ("Socket", "sockets")}
_EL_TIPS = {"front": "a see-through opening seen from the front — a window, a door, an arch",
            "side": "a see-through opening seen from the side — a window, a door, an arch",
            "hole": "a hole through the sections", "bore": "a hole through a compact column (a chimney)",
            "roofed": "a hollow under a flat ceiling",
            "space": "a room, a tunnel or the space under a bridge: kept open (an opening looks into it, or it is "
                     "not clearly a shallow recess)",
            "recess": "a shallow recess such as lettering: it may be filled",
            "socket": "a blind pocket open to the substrate under its roof, no opening looking in: a socket "
                      "— kept clear when its pointed roof prints, else a column holds its roof"}
#: the order they are read in: what got worse first
_EL_ORDER = ("lost", "narrower", "part_filled", "filled", "recess", "roofed", "widened", "supported", "clear", "pointed",
             "opened",
             "kept", "too_small", "closed_before", "floor")
_EL_KINDS = ("front", "side", "space", "socket", "bore", "hole", "recess", "roofed")
#: at most this many element lines on a pane; the rest are in What changed
ELEMENT_LINES_MAX = 6
#: 1.9 (D1a): at most this many lost-element lines under a pane's title (the rest in What changed)
LOST_LINES_MAX = 4


def _pct(x: Any) -> str:
    return f"{100.0 * float(x or 0.0):.0f} %"


def _el_status(j: dict) -> str:
    st = str(j.get("status") or "")
    p0, sp = float(j.get("share_original_print") or 0.0), float(j.get("share_print") or 0.0)
    from ..optimize.elements import opened_now
    if st == "kept" and opened_now(p0, sp):
        return "opened"                                 # clearly open in print now, not before (widen_bores: the chimney)
    return st


def clear_fail_words(js: Sequence[dict]) -> str:
    """"its pointed roof, closing over layer 75, would not print: the clear version fails at layers 1–65" — the layers
    the clear socket fails, as one range, and where its roof is (v1.1 F9, 10: "(layer 1)" for a roof at 75); "" when
    the clear version was not tried."""
    runs = [r for j in js for r in (j.get("clear_runs") or [])]
    lay = [int(j["clear_layer"]) for j in js if j.get("clear_layer") is not None]
    if runs:
        a, b = min(int(r[0]) for r in runs), max(int(r[1]) for r in runs)
    elif lay:
        a = b = min(lay)
    else:
        return ""
    at = f"layer {a}" if a == b else f"layers {a}–{b}"
    roof = [int(j["roof_layer"]) for j in js if j.get("roof_layer") is not None]
    where = f", closing over layer {max(roof)}," if roof else ""
    return f"its pointed roof{where} would not print: the clear version fails at {at}"


def _el_words(st: str, js: Sequence[dict]) -> str:
    """The status of one or several elements in a few words, with their numbers (open share in print, before)."""
    sp = [float(j.get("share_print") or 0.0) for j in js]
    p0 = [float(j.get("share_original_print") or 0.0) for j in js]

    def span(v):
        lo, hi = min(v), max(v)
        return _pct(lo) if round(100 * lo) == round(100 * hi) else f"{100 * lo:.0f}–{_pct(hi)}"
    # v1.1 F9 (8): a socket the candidate's own walls narrow says so, with its width before → after
    from ..optimize.elements import mouth_words
    sock = bool(js) and all(j.get("socket") for j in js)
    narrow = next((w for w in (mouth_words(j.get("mouth_um")) for j in js) if w), "") if sock else ""
    if sock and narrow and st in ("kept", "narrower"):
        return f"narrower, {narrow}; {span(sp)} open in print ({span(p0)} before)"
    if st in ("kept", "narrower", "opened", "lost"):
        word = {"kept": "kept", "narrower": "narrower", "opened": "opened", "lost": "closed"}[st]
        return f"{word}, {span(sp)} open in print ({span(p0)} before)"
    if st == "floor":                                   # 1.9 (D1c): too small to decide a design
        why = str(js[0].get("floor_why") or "") if len(js) == 1 else ""
        return f"closed, below the element floor{f' ({why})' if why else ''}: reported only"
    if st == "too_small":
        at = [float(j["stays_open_at_um"]) for j in js if j.get("stays_open_at_um")]
        return "prints closed, too small at this size" + (f" (open at about {min(at):,.0f} µm tall)" if at else "")
    if st == "closed_before":
        return f"mostly closed in print, as on the original ({span(p0)} open there)"
    if st == "roofed":
        return "filled: a flat ceiling cannot print at any size"
    if st == "widened":                                 # v1.1 fix round 3 (E1)
        after = [float(j["after_um"]) for j in js if j.get("after_um")]
        has = [float(j["has_um"]) for j in js if j.get("has_um")]
        if after and has and max(a - h for a, h in zip(after, has)) <= 0.5:      # wide enough: only its wall grew
            wall = [float(j["wall_um"]) for j in js if j.get("wall_um")]
            # v1.1 F9 (10): one the original printed closed is "opened" (0 % before), not "kept"
            from ..optimize.elements import opened_now
            verb = "opened" if all(opened_now(a, b) for a, b in zip(p0, sp)) else "kept"
            return ((f"{verb}, its wall thickened to ≥ {min(wall):.0f} µm, " if wall else f"{verb}, its wall thickened, ")
                    + f"{span(sp)} open in print ({span(p0)} before)")
        return ((f"widened to {min(after):.0f} µm, " if after else "widened, ") +
                f"{span(sp)} open in print ({span(p0)} before)")
    if st == "part_filled":                             # a room kept only in part: which layers the support filled
        from ..optimize.elements import filled_words
        if len(js) == 1 and js[0].get("filled_runs"):
            return (f"{filled_words(js[0]['filled_runs'], js[0].get('open_to'))}; {span(sp)} open in print "
                    f"({span(p0)} before)")
        return f"partly filled, {span(sp)} open in print ({span(p0)} before)"
    if st == "supported" and sock:                      # the column version of a socket
        clear = clear_fail_words(js)
        return ((f"a column stands in it and {narrow}; {span(sp)} open in print ({span(p0)} before)" if narrow else
                 f"a column stands in it ({span(sp)} open in print, {span(p0)} before)") + " — it no longer takes a pin"
                + (f"; without the column {clear}" if clear else ""))
    if st == "pointed":                                 # 1.8 (E6 stage B): a hollow kept with a pointed top
        cut = any((j.get("redesign") == "pointed cut") for j in js)
        return (("kept, its top cut to a point above" if cut else "kept, a pointed ceiling added inside")
                + f"; {span(sp)} open in print ({span(p0)} before)")
    if st == "clear":
        return ("kept clear, no column in it, its roof pointed" + (f", {narrow}" if narrow else "")
                + f"; {span(sp)} open in print ({span(p0)} before)")
    if st == "supported":
        n = sum(int(j.get("columns") or 0) for j in js)
        if len(js) == 1 and js[0].get("filled_runs"):  # the layers the support fills (its capitals, or more)
            from ..optimize.elements import filled_words
            return (f"the ceiling on {n} column{'s' if n != 1 else ''}; "
                    f"{filled_words(js[0]['filled_runs'], js[0].get('open_to'))}; {span(sp)} open in print "
                    f"({span(p0)} before)")
        return (f"kept open, the ceiling on {n} column{'s' if n != 1 else ''}, {span(sp)} open in print "
                f"({span(p0)} before)")
    if st == "filled":                                  # "filled: needs ≥ 35 µm, has 20 µm, would print open at …"
        j = js[0]
        if j.get("needs_um") is not None and j.get("has_um") is not None and not j.get("roofed"):
            at = [float(x["stays_open_at_um"]) for x in js if x.get("stays_open_at_um")]
            return (f"filled: needs ≥ {float(j['needs_um']):.0f} µm, has {float(j['has_um']):.0f} µm"
                    + (f", would print open at about {min(at):,.0f} µm tall" if at else ""))
        txt = str(j.get("text") or "")
        why = txt.split(": ", 1)[1] if ": " in txt else txt
        return f"filled: {why}" if why else "filled"
    if st == "recess":
        deep = [float(j["depth_um"]) for j in js if j.get("depth_um") is not None]
        d = f" ({min(deep):.0f} µm deep)" if deep else ""
        return f"filled — shallow{d}, like lettering"
    return st


def element_lines(c: Any, limit: int = ELEMENT_LINES_MAX) -> tuple[list[tuple[str, str, str]], int]:
    """([(severity, line, tooltip)], how many more) — what happened to each window, door, hole and bore of the original
    in this candidate's own print (`stack.meta["elements_judged"]`, optimize.elements.judge), short and with the
    numbers: "Side opening, layers 138–164: narrower, 16 % open in print (65 % before)".  Several of a kind with the
    same status share a line ("8 hollows: filled — …")."""
    judged = list(((getattr(getattr(c, "stack", None), "meta", None) or {}).get("elements_judged")) or [])
    if not judged:
        return [], 0
    groups: dict = {}
    for j in judged:
        st = _el_status(j)
        hollow = j.get("hollow") if j.get("roofed") else None
        kind = "roofed" if st == "roofed" else (str(hollow) if hollow in ("space", "recess")
                                                else str(j.get("kind") or "hole"))
        if kind == "space" and j.get("socket"):        # A blind pocket on the substrate
            kind = "socket"
        groups.setdefault((st, kind), []).append(j)
    sev = {"lost": "warn", "narrower": "warn", "part_filled": "warn", "filled": "warn", "opened": "ok", "kept": "ok",
           "widened": "ok", "supported": "ok", "clear": "ok", "pointed": "ok", "floor": "info"}
    out = []
    for (st, kind), js in sorted(groups.items(), key=lambda kv: (_EL_ORDER.index(kv[0][0]) if kv[0][0] in _EL_ORDER
                                                                 else 99, _EL_KINDS.index(kv[0][1])
                                                                 if kv[0][1] in _EL_KINDS else 9)):
        one, many = _EL_NAMES.get(kind, (kind.capitalize(), kind + "s"))
        if kind == "recess":                            # "7 recesses in the bottom: filled — shallow (4 µm deep), …"
            bottom = all(int(j.get("k0", 1)) == 0 for j in js)
            where_r = "in the bottom" if bottom else "in an underside"
            line = (f"{one} {where_r}" if len(js) == 1 else f"{len(js)} {many} {where_r}") + f": {_el_words(st, js)}"
        elif len(js) == 1:
            j = js[0]
            k0, k1 = int(j.get("k0", 0)), int(j.get("k1", 0))
            where = f"layer {k0}" if k0 == k1 else f"layers {k0}–{k1}"
            line = f"{one}, {where}: {_el_words(st, js)}"
        else:
            line = f"{len(js)} {many}: {_el_words(st, js)}"
        tip = f"{_EL_TIPS.get(kind, '')} — " + " · ".join(str(j.get("text") or "") for j in js[:6]) + \
            (f" · … {len(js) - 6} more" if len(js) > 6 else "")
        level = "warn" if (kind == "socket" and st == "supported") else sev.get(st, "info")   # (a pin no longer fits)
        out.append((level, line, tip))
    return out[:limit], max(0, len(out) - limit)


def lost_pane_lines(c: Any) -> list[tuple[str, str]]:
    """1.9 (D1a, D1e): [(line, tooltip)] — each element design `c` loses, in plain words and one short line ("Lost: bore,
    layers 0–5, 59 µm across — no design that prints keeps it"), and where a support closes a gap inside one body.
    Empty for a design that keeps every element."""
    meta = (getattr(getattr(c, "stack", None), "meta", None) or {})
    out = []
    for e in meta.get("elements_lost") or []:
        one = _EL_NAMES.get(str(e.get("kind") or "hole"), ("Element", "elements"))[0]
        k0, k1 = int(e.get("k0") or 0), int(e.get("k1") or 0)
        where = f"layer {k0}" if k0 == k1 else f"layers {k0}–{k1}"
        w = e.get("width_um")
        size = f", {float(w):.0f} µm across" if w is not None else ""
        why = "no design that prints keeps it" if e.get("unprintable") else "the design that keeps it loses another"
        out.append((f"Lost: {one.lower()}, {where}{size} — {why}", str(e.get("text") or "")))
    if meta.get("offered_lossy"):
        try:
            from ..optimize.candidates import inside_words
        except ImportError:                              # (an optimizer build without it)
            inside_words = None
        if inside_words is not None and any(
                "closed_inside_body" in (getattr(r, "params", None) or {}) for r in getattr(c, "ops", None) or []):
            out.append((f"A support closes a gap inside one body ({inside_words(c.ops)})",
                        "No design that keeps every gap open prints at this size: this one's support closes a gap "
                        "inside one body, never one between two bodies."))
    return out


def changes_rationale(c: Any) -> P.Rationale:
    """The "What changed" dropdown of a candidate: each operator's summary (rows), its details (bullets), the
    parameters and warnings (basis).  v1.1 fix round 2 (F4): no "—" placeholder and no unchanged "a → a"
    (`ui.plain.honest_text`, `kept_line`) — the real numbers, or the line is left out."""
    rows, bullets, basis = [], [], []
    from . import design as D
    for r in getattr(c, "ops", None) or []:
        name = OP_LABELS.get(getattr(r, "op", ""), getattr(r, "op", "?"))
        if getattr(r, "op", "") in D.JOINT_OPS:         # the styles this design's joints really have
            sty = D.joint_styles_text(c)
            name = f"{name} ({sty})" if sty else name
        letter = OPERATOR_NAMES.get(getattr(r, "op", ""), "")
        summ = str(getattr(r, "summary", "") or "")
        rows.append((f"{name} ({letter})" if letter else name,
                     P.honest_text(summ) or ("changed (see the details)" if summ else "no summary")))
        bullets += [t for t in (P.honest_text(str(d)) for d in (getattr(r, "details", None) or [])) if t]
        eb, ea = dict(getattr(r, "elements_before", None) or {}), dict(getattr(r, "elements_after", None) or {})
        if eb or ea:
            kl = kept_line(eb, ea)
            if kl:
                bullets.append(kl)
        bullets += [f"Note: {t}" for t in (P.honest_text(str(w)) for w in (getattr(r, "warnings", None) or [])) if t]
        params = dict(getattr(r, "params", None) or {})
        if params:
            basis.append(f"{getattr(r, 'op', '?')}: " + ", ".join(f"{k}={v}" for k, v in params.items()))
        if getattr(r, "added_mm3", 0) or getattr(r, "removed_mm3", 0):
            basis.append(f"{getattr(r, 'op', '?')}: +{float(r.added_mm3):.4g} mm³ / −{float(r.removed_mm3):.4g} mm³")
    if not rows:
        rows.append(("Operators", "none applied"))
    return P.Rationale(heading="", rows=rows, bullets=bullets, basis=basis)


# --------------------------------------------------------------------------- #
# v1.1 A7: a layer section of the design, one colour per body, the joint's gap marked
# --------------------------------------------------------------------------- #
class SectionThumb(QWidget):
    """Layer k of a design as it is printed: each body's section in its own colour, the closest two bodies come on
    that layer drawn as a line with its gap in µm — the joint is SEEN open (not a solid manta)."""

    def __init__(self, items: Sequence, gap: Optional[tuple], *, theme: str = T.DEFAULT_THEME,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.items, self.gap, self.theme = list(items or []), gap, theme
        self.setMinimumHeight(150)
        self.setToolTip("The design's own section at this layer (the optimizer's stack): bodies in their colours, the "
                        "joint's open gap marked.")

    def set_theme(self, theme: str) -> None:
        self.theme = theme
        self.update()

    def paintEvent(self, ev) -> None:
        from PySide6.QtCore import QPointF, QRectF
        from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
        from . import design as D
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pal = T.palette(self.theme)
        p.fillRect(self.rect(), QColor(pal["viewport_bottom"][:7]))
        polys = [g for _b, g in self.items if g is not None and not g.is_empty]
        if not polys:
            p.end()
            return
        import shapely
        x0, y0, x1, y1 = shapely.union_all(polys).bounds
        pad = 10.0
        w, h = max(1.0, self.width() - 2 * pad), max(1.0, self.height() - 2 * pad - 14)
        sc = min(w / max(x1 - x0, 1e-9), h / max(y1 - y0, 1e-9))
        ox, oy = pad + (w - sc * (x1 - x0)) / 2.0, pad + (h - sc * (y1 - y0)) / 2.0

        def pt(x, y):
            return QPointF(ox + (x - x0) * sc, oy + (y1 - y) * sc)
        nb = max([b for b, _g in self.items] + [0]) + 1
        cols = D.body_colors(nb, self.theme)
        for b, g in self.items:
            if g is None or g.is_empty:
                continue
            path = QPainterPath()
            for poly in getattr(g, "geoms", [g]):
                for ring in [poly.exterior, *poly.interiors]:
                    c = list(ring.coords)
                    if len(c) < 3:
                        continue
                    path.moveTo(pt(*c[0]))
                    for xy in c[1:]:
                        path.lineTo(pt(*xy))
                    path.closeSubpath()
            r, gg, bb, _a = (int(255 * v) for v in cols[max(0, b)])
            p.setPen(QPen(QColor(r, gg, bb), 1.2))
            p.setBrush(QColor(r, gg, bb, 110))
            p.drawPath(path)
        if self.gap is not None:
            (ax, ay), (bx, by), um = self.gap
            pen = QPen(QColor(pal["text"][:7]), 2.0)
            p.setPen(pen)
            p.drawLine(pt(ax, ay), pt(bx, by))
            for xy in ((ax, ay), (bx, by)):
                p.drawEllipse(pt(*xy), 3.0, 3.0)
            p.setPen(QColor(pal["text_2"][:7]))
            p.drawText(QRectF(0, self.height() - 18, self.width(), 16), Qt.AlignmentFlag.AlignCenter,
                       f"open gap {um:,.0f} µm")
        p.end()


# --------------------------------------------------------------------------- #
# one column of the compare
# --------------------------------------------------------------------------- #
class CandidatePane(QFrame):
    """A candidate (or the original): its 3D view (the heatmap or the plain shape), its scores, What changed, Use."""

    useRequested = Signal(object)
    heightRequested = Signal(float)                  # v1.6: *Make it N µm tall* (loops too small for pins)

    def __init__(self, title: str, *, candidate: Any = None, md: Optional[VD.ModelData] = None,
                 md_plain: Optional[VD.ModelData] = None, best: bool = False, theme: str = T.DEFAULT_THEME,
                 gl: bool = True, original: Optional[dict] = None, envelope_um: Optional[float] = None,
                 md_bodies: Optional[VD.ModelData] = None, read_only: bool = False,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "cand")
        self.setProperty("best", "true" if best else "false")
        self.candidate = candidate
        #: v1.3: the closest attempt of Find a size — shown, never used or exported
        self.read_only = bool(read_only)
        self.md_heat, self.md_plain = md, md_plain or md
        self.md_bodies = md_bodies
        self.links: list = []
        self.element_rows: list = []                    # v1.1 fix round 2 (F4): the design-element lines
        self.section = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)
        head = QHBoxLayout()
        head.setSpacing(6)
        self.title = label(title, "title", wrap=True)
        head.addWidget(self.title, 1)
        if best:
            from .widgets import TagLabel
            self.best_tag = TagLabel("best", "measured", "Best first: printable (0 failing layers), then the "
                                                         "design elements kept, then closest to your model as printed "
                                                         "(least outside / unprinted), then the volume match, the "
                                                         "outline and the print time")      # v1.6.0 (UI-13)
            head.addWidget(self.best_tag, 0, Qt.AlignmentFlag.AlignTop)
        self.not_printable_tag = None
        if self.read_only:
            from .widgets import StatusChip
            self.not_printable_tag = StatusChip("fail", "Not printable", word=False)
            self.not_printable_tag.setToolTip("The closest attempt: it still has failing layers (marked in the view). "
                                              "Shown to compare only — it cannot be used or exported.")
            head.addWidget(self.not_printable_tag, 0, Qt.AlignmentFlag.AlignTop)
        if candidate is not None:
            # v1.5 (S3): honest — a Preserve-design candidate keeping under half the openings is not called so
            try:
                from ..optimize.candidates import intent_label
                lab, tip = intent_label(candidate)
            except ImportError:                          # (an optimizer build without it: the plain label)
                lab, tip = INTENT_LABELS.get(getattr(candidate, "intent", ""), ""), ""
            self.intent = label(lab, "caption")
            self.intent.setToolTip(tip)
            head.addWidget(self.intent, 0, Qt.AlignmentFlag.AlignTop)
        lay.addLayout(head)
        self._pin_size_line(lay, candidate)
        self._lost_lines(lay, candidate)
        self.network_line = None
        if candidate is not None:                      # 1.9 (rows D1d, D1b, D1g): what a network design is, one line
            from ..optimize.networks import design_line
            nl = design_line(candidate)
            if nl:
                self.network_line = label(nl, "caption")
                self.network_line.setToolTip(str(((getattr(getattr(candidate, "stack", None), "meta", None) or {})
                                                  .get("network_why")) or ""))
                lay.addWidget(self.network_line)
        self.view = self._make_view(gl)
        self.set_theme(theme)
        self.view.setFixedHeight(VIEW_H)                   # every column's view the same size: the panes line up
        if callable(getattr(self.view, "set_small", None)):
            self.view.set_small(True)                      # v1.6: the height label only
        lay.addWidget(self.view)
        self.size_text = label("", "caption", wrap=True)   # v1.6 (G13): the size, in the pane's text
        self.size_text.hide()
        lay.addWidget(self.size_text)
        self.heat_btn = None
        modes = []
        if candidate is not None and md is not None and md.face_rgba is not None and self.read_only:
            modes += [("heat", "Failing layers", None, "The layers that still fail, marked"),   # v1.3
                      ("shape", "Shape", None, "The attempt's shape, plain")]
        elif candidate is not None and md is not None and md.face_rgba is not None:
            modes += [("heat", "Deviation", None, "Added material warm, removed cool"),
                      ("shape", "Shape", None, "The redesigned shape, plain")]
        if md_bodies is not None:                       # v1.1 A7: one colour per body
            modes += ([] if modes else [("shape", "Shape", None, "The redesigned shape, plain")])
            modes.append(("bodies", "Bodies", None, "Each body its own colour — the joints are the gaps between them"))
        if modes:
            first = "bodies" if md_bodies is not None else "heat"
            self.heat_btn = SegmentedControl(modes, current=first, stretch=True)
            self.heat_btn.changed.connect(self._view_mode)
            lay.addWidget(self.heat_btn)
        self.scores = QVBoxLayout()
        self.scores.setSpacing(3)
        lay.addLayout(self.scores)
        self.info = None
        self.changes = None
        self.use = None
        self.electrode = None
        if candidate is None and original:              # the original AT THIS ENVELOPE (p9): optimize's own slice
            fl, wl = int(original.get("fail_layers") or 0), int(original.get("warn_layers") or 0)
            at = f" at {envelope_um:,.0f} µm" if envelope_um else ""
            self.scores.addWidget(StatusLine("fail" if fl else ("warn" if wl else "ok"),
                                             f"As designed{at}: {fl:,} failing, {wl:,} to check", small=True))
            reasons = [P.fix_layers(t) for t in (original.get("reasons") or []) if t]
            if reasons:
                why = WhyDropdown("Why, at this size")
                why.set_rationale(P.Rationale(heading="", bullets=reasons[:6]))
                lay.addWidget(why)
                self.changes = why
        self.score_rows: list = []
        if candidate is not None:
            m = getattr(candidate, "metrics", None)
            assembled = assembled_scores(candidate)
            for sev, txt in score_lines(m):
                w = StatusLine(sev, P.split_para(txt)[0] if txt else "", small=True)
                w._text.setProperty("role", "score")
                if assembled and txt.startswith(ASSEMBLED_ROWS):      # v1.3: scored as assembled
                    w.setToolTip(ASSEMBLED_TIP)
                elif txt.startswith(DEVIATION_PREFIX):                # v1.6: the juts behind the two numbers
                    w.setToolTip(deviation_tip(m))
                self.scores.addWidget(w)
                self.score_rows.append(w)
            self._elements(candidate)
            self._joints(lay, candidate, theme)
            self.cutaway = None
            inf = ((getattr(getattr(candidate, "stack", None), "meta", None) or {}).get("infill") or {})
            if inf and not inf.get("skipped"):                # v1.3: the infill's line and its cut-away
                from ..optimize.infill import report_line
                from .cutaway import CutawayView
                lay.addWidget(label(report_line(inf), "caption"))
                self.cutaway = CutawayView(candidate.stack, theme=theme)
                lay.addWidget(self.cutaway)
            from .electrode_card import ElectrodeCard          # v1.1 (G2): compare lattices, pads and candidates
            self.electrode = ElectrodeCard(compact=True)
            lay.addWidget(self.electrode)
            if self.read_only:                               # (a design that does not print has no electrode)
                self.electrode.hide()
                self.electrode = None
            self.info = WhyDropdown("How the scores are measured")
            self.info.set_rationale(score_rationale(m))
            lay.addWidget(self.info)
            self.changes = WhyDropdown("What changed")
            self.changes.set_rationale(changes_rationale(candidate))
            lay.addWidget(self.changes)
        if candidate is not None and not self.read_only:
            self.use = Button("Use this design", "primary", icon_name="circle-check",
                              # v1.1 F9: what the button does since note 1 — nothing on disk until Export
                              tooltip="Open this design as the current result, held in memory — nothing is written "
                                      "until Export (Ctrl+E) writes its STL, .lsp, plan and summary. The original file "
                                      "is unchanged; Undo (Ctrl+Z) goes back to it.")
            self.use.clicked.connect(lambda: self.useRequested.emit(self.candidate))
            lay.addWidget(self.use)
        lay.addStretch(1)
        self._show(md_bodies if md_bodies is not None else md)

    def _pin_size_line(self, lay, c: Any) -> None:
        """v1.6 (the pin and joint changes stay): a Jointed design whose links are
        loose because the loops are too small for a pin says so under its title — "Too small for pins: the loops are
        52–59 µm across, a pin needs 90 µm. Pins fit when the model is about 380 µm tall (est.)." — and offers *Make it 380 µm tall*,
        which runs the optimizer again at that height (nothing changes until it is clicked)."""
        self.pin_line = self.b_pin_height = None
        try:
            from ..optimize.pins import pin_size_line, pin_size_of
            rec = pin_size_of(c) if c is not None else None
        except ImportError:                              # (an optimizer build without it)
            rec = None
        if not rec:
            return
        self.pin_line = StatusLine("warn", A_esc(pin_size_line(rec)), small=True)
        self.pin_line.setToolTip("Each loose link's loop is narrower at its narrowest than a pin of one drop and its "
                                 "clearance all round. The loops grow with the model, so the height is the one at which "
                                 "the narrowest loop has room (est.).")
        lay.addWidget(self.pin_line)
        h = rec.get("fit_height_um")
        if h and not self.read_only:
            self.b_pin_height = Button(f"Make it {float(h):,.0f} µm tall", "secondary", icon_name="ruler",
                                       tooltip=f"Runs the optimizer again at {float(h):,.0f} µm tall. Nothing changes "
                                               "until you click it.")
            self.b_pin_height.clicked.connect(lambda _=False, v=float(h): self.heightRequested.emit(v))
            lay.addWidget(self.b_pin_height, 0, Qt.AlignmentFlag.AlignLeft)

    def _lost_lines(self, lay, c: Any) -> None:
        """1.9 (D1a): a design offered although it loses elements says which, under its title, before anything else
        (`lost_pane_lines`)."""
        self.lost_rows: list = []
        if c is None:
            return
        try:
            lines = lost_pane_lines(c)
        except Exception:
            log.exception("lost elements")
            lines = []
        for txt, tip in lines[:LOST_LINES_MAX]:
            w = StatusLine("warn", A_esc(txt), small=True)
            w.setToolTip(tip)
            lay.addWidget(w)
            self.lost_rows.append(w)
        if len(lines) > LOST_LINES_MAX:
            lay.addWidget(label(f"+{len(lines) - LOST_LINES_MAX} more lost (What changed)", "caption"))

    def _elements(self, c: Any) -> None:
        """v1.1 fix round 2 (F4, check 1b): what happened to the original's doors, windows, holes and bores — on
        the pane itself, short, with the numbers (a candidate is judged by them first); every sentence is still in
        What changed."""
        self.element_rows: list = []
        try:
            lines, more = element_lines(c)
        except Exception:
            log.exception("element lines")
            lines, more = [], 0
        if not lines:
            return
        self.scores.addSpacing(4)
        self.scores.addWidget(overline("Design elements"))
        for sev, txt, tip in lines:
            w = StatusLine(sev, A_esc(txt), small=True)
            w.setToolTip(tip)
            self.scores.addWidget(w)
            self.element_rows.append(w)
        if more:
            self.scores.addWidget(label(f"+{more} more (What changed)", "caption"))
        self.scores.addSpacing(2)

    def _joints(self, lay, c: Any, theme: str) -> None:
        """v1.1 A7: per link "joint" or "fused — <reason>", and the section at the first joint layer (the gap)."""
        from . import design as D
        try:
            self.links = D.links_of(c)
        except Exception:
            log.exception("links")
            self.links = []
        # v1.3: one short line per link, its reasoning behind a collapsed Why, and the link map
        self.link_rows: list = []
        self.link_map = None
        parts: list = []
        try:
            from ..optimize.joints import link_lines
            rows = link_lines(c) if D.is_jointed(c) else []
            parts = D.separate_part_rows(c)            # v1.7: Separate parts lists its parts
            if parts:
                rows = []
            if not rows and self.links and not parts:  # (a report from before the per-link records: its lines)
                rows = [{"link": i + 1, "line": f"{ln.label}: {ln.text}"[:90], "why": ln.text,
                         "kind": "locked" if ln.moves else "fused"} for i, ln in enumerate(self.links)]
        except Exception:
            log.exception("link lines")
            rows = []
        if parts:
            self.scores.addSpacing(4)
            self.scores.addWidget(overline("Parts"))
        for pr_ in parts[:8]:
            w = StatusLine("info", A_esc(pr_["line"]), small=True)
            self.scores.addWidget(w)
            why = WhyDropdown("Why")
            why.set_rationale(P.Rationale(heading="", bullets=[pr_["why"] or pr_["line"]]))
            self.scores.addWidget(why)
            self.link_rows.append((w, why))
        if len(parts) > 8:
            self.scores.addWidget(label(f"+{len(parts) - 8} more (What changed)", "caption"))
        if rows:
            self.scores.addSpacing(4)
            self.scores.addWidget(overline("Links"))
        for ln in rows[:8]:
            sev = "ok" if ln["kind"] in ("pin", "locked", "hooked", "pin hinge", "to assemble") else (
                "info" if ln["kind"] == "separate" else "warn")
            w = StatusLine(sev, A_esc(ln["line"]), small=True)
            self.scores.addWidget(w)
            why = WhyDropdown("Why")
            why.set_rationale(P.Rationale(heading="", bullets=[ln["why"]]))
            self.scores.addWidget(why)
            self.link_rows.append((w, why))
        if len(rows) > 8:
            self.scores.addWidget(label(f"+{len(rows) - 8} more (What changed)", "caption"))
        if not D.is_jointed(c):
            return
        if rows:
            try:
                from .link_map import LinkMap
                self.link_map = LinkMap(c, theme=theme)
                lay.addWidget(self.link_map)
            except Exception:
                log.exception("link map")
        try:
            ks = D.joint_layers(c)
            if ks:
                k = int(ks[0][0])
                items, gap = D.layer_bodies(c, k)
                if items:
                    lay.addWidget(label(f"Layer {k:,} — where the bodies come closest", "caption"))
                    self.section = SectionThumb(items, gap, theme=theme)
                    lay.addWidget(self.section)
        except Exception:
            log.exception("joint section")

    def _make_view(self, gl: bool) -> QWidget:
        from . import view3d as V3
        if gl:
            try:
                return V3.make_model_view(self)
            except Exception as exc:                        # a broken GL stack: say so in the pane
                return V3.GLFallback("Model", f"{exc.__class__.__name__}: {exc}", self)
        return V3.GLFallback("Model", "OpenGL not available here — the scores and changes below still apply", self)

    def _show(self, md: Optional[VD.ModelData]) -> None:
        fn = getattr(self.view, "show_model", None)
        if md is not None and callable(fn):
            try:
                fn(md)
            except Exception:
                log.exception("candidate view")
        ex = list(getattr(md, "extents_um", None) or []) if md is not None else []
        if len(ex) == 3 and hasattr(self, "size_text"):  # v1.6 (G13): the size the small view leaves out
            nd = VD.nd_for(max(ex))
            self.size_text.setText(f"{VD.fmt_num(ex[0], nd)} × {VD.fmt_num(ex[1], nd)} µm, "
                                   f"{VD.fmt_num(ex[2], nd)} µm tall")
            self.size_text.show()

    def _view_mode(self, key: str) -> None:
        self._show({"heat": self.md_heat, "bodies": self.md_bodies}.get(key) or self.md_plain)

    def set_theme(self, theme: str) -> None:
        fn = getattr(self.view, "set_theme", None)
        if callable(fn):
            fn(theme)
        if getattr(self, "section", None) is not None:
            self.section.set_theme(theme)
        if getattr(self, "link_map", None) is not None:          # v1.3
            self.link_map.set_theme(theme)
        if getattr(self, "cutaway", None) is not None:      # v1.3
            self.cutaway.set_theme(theme)


# --------------------------------------------------------------------------- #
# the sheet
# --------------------------------------------------------------------------- #
def progress_adapter(cb: Callable) -> Callable:
    """The optimizer's progress → a ProgressEvent for the job (accepts a ProgressEvent, a dict, or (stage, fraction
    [, message]))."""
    from ..progress import ProgressEvent

    def fn(*args, **kw):
        ev = args[0] if args else kw
        if isinstance(ev, ProgressEvent):
            return cb(ev)
        if isinstance(ev, dict):
            return cb(ProgressEvent(stage=str(ev.get("stage", "")), message=str(ev.get("message", ev.get("stage", ""))),
                                    fraction=ev.get("fraction")))
        if len(args) >= 2:
            stage, frac = str(args[0]), args[1]
            msg = str(args[2]) if len(args) > 2 else stage
            return cb(ProgressEvent(stage=stage, message=msg, fraction=frac))
        return cb(ProgressEvent(stage=str(ev), message=str(ev)))
    return fn


def preset_profile(nozzle: Any, current_nozzle: Any = None, current_profile: Any = None):
    """v1.0 (kept for callers): the settings on screen when they are for this preset, else the preset's own.  v1.1: the
    sheet no longer calls it — the optimizer runs on the ACTIVE header profile only (`OptimizerSheet.profile()`)."""
    if current_profile is not None and str(nozzle) == str(current_nozzle):
        return current_profile
    from ..model import ProcessProfile
    return ProcessProfile.from_nozzle(nozzle)


#: the three values the user confirms, as the sheet's profile line shows them (field, label, unit, decimals)
PROFILE_FIELDS = (("arc_diameter_um", "arc diameter", "µm", 1), ("layer_height_um", "layer", "µm", 2),
                  ("critical_angle_deg", "critical", "°", 1))


def profile_line(nozzle: Any, prof: Any) -> str:
    """"300 · arc diameter 30 µm · layer 2 µm · critical 40°" — the active profile in one line (v1.1 A2)."""
    if prof is None:
        return "no profile (the preset table could not be read)"
    parts = [str(nozzle if nozzle is not None else getattr(prof, "nozzle_um", "?"))]
    for f, name, unit, _d in PROFILE_FIELDS:
        v = getattr(prof, f, None)
        if v is not None:
            parts.append(f"{name} {float(v):g}{'' if unit == '°' else ' '}{unit}")
    return " · ".join(parts)


def profile_values(prof: Any) -> tuple:
    """(nozzle, droplet, layer height, critical angle) — what "the same profile" means in the A2 test."""
    if prof is None:
        return (None, None, None, None)
    return (str(getattr(prof, "nozzle_um", "")),) + tuple(float(getattr(prof, f)) for f, *_ in PROFILE_FIELDS)


class OptimizerSheet(Sheet):
    """Optimize for AJ…: the setup (intent, envelope, preset, removal), Run in the background, the candidates."""

    useRequested = Signal(object)
    runChanged = Signal(bool)                   # v1.1 Phase 3 (G3): the worker started (True) / ended (False)
    runFinished = Signal(str, str)              # (severity, one line) — the window toasts it when the sheet is closed

    def __init__(self, host: QWidget, *, bg: Any = None, toast: Optional[Callable] = None,
                 pick_folder: Optional[Callable] = None, theme: str = T.DEFAULT_THEME,
                 active_profile: Optional[Callable[[], tuple]] = None,
                 apply_profile: Optional[Callable[[Any, dict], None]] = None,
                 ink: Optional[Callable[[], dict]] = None, ask: Optional[Callable] = None,
                 slice_options: Optional[Callable[[], dict]] = None) -> None:
        super().__init__(host, "Optimize for AJ", width=1240, tall=True,
                         subtitle=SUBTITLE_SHORT)
        self.subtitle.setToolTip(SUBTITLE)
        self.bg, self.toast, self.theme = bg, toast, theme
        #: v1.3: the settings column's fill edges / print order / widen / growth — every slice of a run uses them
        self._slice_options = slice_options
        self._size_req: Optional[dict] = None          # v1.3: the Size step's request as last carried over
        self._tested: dict = {}                        # v1.3: heights tested this session, per design / setup
        self._find: Optional[dict] = None              # v1.3: the Find-a-size run going (or last)
        #: v1.5 (S2): the last finished search per model and preset (at most FIND_MEMO_MAX), shown again on reopen
        self._find_memo: dict = {}
        #: v1.5 (S3): the sizes of the last run (`_sizes_begin`) and the size a run is making designs for
        self._sizes: Optional[dict] = None
        self._run_size: Optional[str] = None
        self.closest_pane = None
        # v1.1 A2: ONE active profile — the header's (nozzle, ProcessProfile); a change made here goes to the header
        self._active = active_profile
        self._apply_profile = apply_profile
        self._ink = ink                                 # v1.1 (G2): Settings › Ink for each pane's electrode card
        self._ask = ask                                 # v1.1 Phase 3 (G3): "cancel the running one?" (Dialogs.ask)
        self.ps = None
        self.model = None
        self.job: Any = None                            # optimize.worker.WorkerJob (or its in-process fallback)
        self.last_job: Any = None                       # the job that ended last (tests, diagnostics)
        self.candidates: list = []
        self.panes: list[CandidatePane] = []
        self._timer = QTimer(self)
        self._timer.setInterval(POLL_MS)
        self._timer.timeout.connect(self._poll)
        self.pages = CurrentStack()
        self.body.addWidget(self.pages)
        # ---------------- setup
        setup = QWidget()
        sl = QVBoxLayout(setup)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(SP["md"])
        self.source = label("", "title", wrap=True)
        sl.addWidget(self.source)
        self.reason = label("", "sentence", wrap=True)
        sl.addWidget(self.reason)
        sl.addWidget(overline("Intent"))
        self.intent = SegmentedControl([(k, INTENT_LABELS[k], None, INTENT_HELP[k]) for k in INTENTS],
                                       current="preserve", stretch=True)
        self.intent.changed.connect(self._intent_changed)
        sl.addWidget(self.intent)
        self.intent_help = label(INTENT_LINE["preserve"], "muted")
        self.intent_help.setToolTip(INTENT_HELP["preserve"])
        sl.addWidget(self.intent_help)
        sl.addWidget(overline("Target envelope"))
        # v1.3 fix round (2026-11-07): the note is the size line's tooltip, no line of its own
        self.env_note = label("The redesign is made and checked at this size.", "muted")
        self.env_note.setToolTip("The Before column shows the original at the same size.")
        self.env_note.hide()
        sl.addWidget(self.env_note)
        # v1.3: the Size step's request carried over — its mode and values, said in one line; still editable
        self.size_from = label("", "value")
        self.size_from.setToolTip("The redesign is made and checked at this size; the Before column shows the original "
                                  "at the same size. The size comes from the Size step (height, scale or box). Change "
                                  "it here for this redesign only; the Size step keeps its own.")
        self.size_from.hide()
        sl.addWidget(self.size_from)
        self.env_mode = SegmentedControl(ENV_MODES, current="height", stretch=True)
        self.env_mode.changed.connect(self._env_mode_picked)
        sl.addWidget(self.env_mode)
        self.env_pages = CurrentStack()
        hw = QWidget()
        grid = QGridLayout(hw)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(16)
        self.height = NumberField(minimum=10.0, maximum=1.0e5, step=50.0, decimals=1, unit="µm",
                                  value=DEFAULT_TARGET_HEIGHT_MM * 1000.0)
        # v1.4 (R12, 2026-11-08): no width limit unless you type one — the Size step never asks for a width, so the
        # sheet no longer shows a cap from nowhere ("Max width 8000 µm"); blank = no limit
        self.width = NumberField(minimum=100.0, maximum=1.0e6, step=500.0, decimals=1, unit="µm", optional=True,
                                 placeholder="no limit")
        grid.addWidget(ParamRow("opt_h", "Height", self.height, field_w=130,
                                help_text="The redesigned part's height — a rule of thumb (about 500 µm); yours."),
                       0, 0)
        grid.addWidget(ParamRow("opt_w", "Max width", self.width, field_w=130,
                                help_text="Optional: the widest the part may be (rule of thumb: no more than "
                                          "8,000 µm). Blank = no limit."), 0, 1)
        self.env_pages.addWidget(hw)
        sw = QWidget()
        sgl = QGridLayout(sw)
        sgl.setContentsMargins(0, 0, 0, 0)
        self.scale = NumberField(minimum=1e-6, maximum=1.0e6, step=0.001, decimals=6, unit="×", value=1.0)
        sgl.addWidget(ParamRow("opt_scale", "Scale factor", self.scale, field_w=130,
                               help_text="× the file as loaded, the same in X, Y and Z (no width limit)."), 0, 0)
        self.env_pages.addWidget(sw)
        bw = QWidget()
        bgl = QGridLayout(bw)
        bgl.setContentsMargins(0, 0, 0, 0)
        bgl.setHorizontalSpacing(16)
        self.box_x = NumberField(minimum=0.1, maximum=1.0e7, step=100.0, decimals=1, optional=True, placeholder="—",
                                 unit="µm")
        self.box_y = NumberField(minimum=0.1, maximum=1.0e7, step=100.0, decimals=1, optional=True, placeholder="—",
                                 unit="µm")
        self.box_z = NumberField(minimum=0.1, maximum=1.0e7, step=10.0, decimals=1, optional=True, placeholder="—",
                                 unit="µm")
        for i, (key, text, f) in enumerate((("opt_bx", "Max width X", self.box_x), ("opt_by", "Max depth Y", self.box_y),
                                            ("opt_bz", "Max height Z", self.box_z))):
            bgl.addWidget(ParamRow(key, text, f, field_w=110, help_text=BOX_HELP), 0, i)
        self.box_sep = QCheckBox("Scale height separately")
        self.box_sep.setToolTip("X and Y fit the box with one factor; the height is exactly the box's Z — as in the "
                                "Size step.")
        self.box_sep.toggled.connect(lambda _on: self._env_edited())
        bgl.addWidget(self.box_sep, 1, 0, 1, 3)
        self.env_pages.addWidget(bw)
        for f in (self.height, self.width, self.scale, self.box_x, self.box_y, self.box_z):
            f.valueEdited.connect(lambda _v: self._env_edited())
            f.validityChanged.connect(lambda _ok, _m: self._update_run())
        sl.addWidget(self.env_pages)
        # v1.4 (above the lattice infill option, since it applies to any geometry): Find a size belongs to the size — here, under the envelope; its progress, Stop,
        # table and *Use this size* open right below it (R01, R02)
        frow = QHBoxLayout()
        frow.setSpacing(10)
        self.find_btn = Button("Find a size", "secondary", icon_name="search",
                               tooltip="Runs the optimizer at up to 7 heights around the one asked (5, then 2 halving "
                                       "steps), each with a short time budget, and offers only a height where what "
                                       "prints keeps the model's shape. It says its typical and worst-case time "
                                       "before it starts.")
        self.find_btn.clicked.connect(self.start_find_size)
        frow.addWidget(self.find_btn, 0)
        self.find_hint = must_read(label("Tries up to 7 heights and offers one that prints and keeps the shape.",
                                         "caption"))                  # v1.6 (G12)
        self.find_hint.setToolTip(FIND_TIP)
        frow.addWidget(self.find_hint, 1)
        sl.addLayout(frow)
        sl.addWidget(self._make_find_panel())
        # v1.1 A2: the ACTIVE profile in one line + Change… (an inline editor that writes to the header)
        sl.addWidget(overline("Process profile"))
        prow = QHBoxLayout()
        prow.setSpacing(10)
        self.prof_line = label("", "value", wrap=True)
        self.prof_line.setToolTip("The header's profile: the redesign is checked with it. The header's preset and "
                                  "values — the slice, its diagnosis, this redesign, the joint coupon and the export "
                                  "all use this one profile.")
        prow.addWidget(self.prof_line, 1)
        self.prof_change = Button("Change…", "link", icon_name="sliders-horizontal",
                                  tooltip="Change the preset or its three values — the header changes with them, so "
                                          "the two can never differ.")
        self.prof_change.clicked.connect(self._toggle_profile_editor)
        prow.addWidget(self.prof_change, 0, Qt.AlignmentFlag.AlignTop)
        sl.addLayout(prow)
        self.prof_note = label("The header's profile: the redesign is checked with it.", "muted")
        self.prof_note.setToolTip("One active profile: the same preset and values as the header.")
        self.prof_note.hide()                           # v1.3 fix round (2026-11-07): the profile line's tooltip
        sl.addWidget(self.prof_note)
        self.prof_edit = QFrame()
        self.prof_edit.setProperty("role", "callout")
        pel = QGridLayout(self.prof_edit)
        pel.setContentsMargins(10, 8, 10, 8)
        pel.setHorizontalSpacing(16)
        pel.setVerticalSpacing(4)
        self.preset = QComboBox()
        self.preset.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.preset.currentIndexChanged.connect(lambda i: self.preset.setToolTip(
            str(self.preset.itemData(i, Qt.ItemDataRole.ToolTipRole) or "")))
        self.preset.setToolTip("The header's ink / nozzle preset — picking another one here changes the header too")
        self.preset.activated.connect(self._preset_picked)
        pel.addWidget(ParamRow("opt_preset", "Preset", self.preset, field_w=0), 0, 0, 1, 3)
        self.prof_fields: dict[str, NumberField] = {}
        for i, (f, name, unit, dec) in enumerate(PROFILE_FIELDS):
            fld = NumberField(minimum=0.01, maximum=1000.0 if unit != "°" else 90.0, step=1.0, decimals=dec, unit=unit)
            fld.valueEdited.connect(lambda _v, f=f: self._value_edited(f))
            self.prof_fields[f] = fld
            pel.addWidget(ParamRow(f"opt_{f}", name.capitalize(), fld, field_w=110,
                                   help_text="Writes to the header's Settings › Process."), 1, i)
        self.prof_edit.hide()
        sl.addWidget(self.prof_edit)
        # v1.3: the settings column's path settings — every slice of the run uses them
        self.slice_line = label("", "caption")
        self.slice_line.setToolTip(SLICE_TIP)
        sl.addWidget(self.slice_line)
        # 1.9 (D1a, D1f): an element that cannot print may be lost — said in place, with a before / after picture
        from .illustrations import OptionPicture
        self.lose = QCheckBox(LOSS_LABEL)
        self.lose.setChecked(True)
        self.lose.setToolTip(LOSS_TIP)
        sl.addWidget(self.lose)
        lw = QWidget()
        lwl = QVBoxLayout(lw)
        lwl.setContentsMargins(26, 0, 0, 0)
        lwl.setSpacing(3)
        self.lose_line = label(LOSS_LINE, "caption", wrap=True)
        self.lose_line.setToolTip(LOSS_TIP)
        lwl.addWidget(self.lose_line)
        self.lose_picture = OptionPicture("lose")
        lwl.addWidget(self.lose_picture)
        sl.addWidget(lw)
        self.allow = QCheckBox(TRIM_LABEL)
        self.allow.setChecked(False)
        self.allow.setToolTip(TRIM_TIP)
        sl.addWidget(self.allow)
        # the option cuts material away: said in place, with a before / after picture (an illustration)
        tw = QWidget()
        twl = QVBoxLayout(tw)
        twl.setContentsMargins(26, 0, 0, 0)
        twl.setSpacing(3)
        self.trim_line = label(TRIM_LINE, "caption", wrap=True)
        self.trim_line.setToolTip(TRIM_TIP)
        twl.addWidget(self.trim_line)
        self.trim_preserve = label(TRIM_PRESERVE_LINE, "caption", wrap=True)
        self.trim_preserve.setToolTip(INTENT_HELP["preserve"])
        twl.addWidget(self.trim_preserve)
        self.trim_picture = OptionPicture("trim")
        twl.addWidget(self.trim_picture)
        sl.addWidget(tw)
        # 1.9 (B3, follow-up W4): the work budget reaches the app — one box, off by default (the runs as before)
        self.work_budget = QCheckBox(WORK_BUDGET_TEXT)
        self.work_budget.setChecked(False)
        self.work_budget.setToolTip(WORK_BUDGET_TIP)
        sl.addWidget(self.work_budget)
        self.infill_slot = QVBoxLayout()                 # v1.3: Lattice infill — one extra candidate
        sl.addLayout(self.infill_slot)
        from .infill_controls import InfillControls
        self.infill = InfillControls()
        self.infill_slot.addWidget(self.infill)
        self.error = Banner("fail", "")
        self.error.hide()
        sl.addWidget(self.error)
        # no candidate: why — the diagnosis at this envelope — and a way on, never a dead end
        self.empty = Banner("warn", "", title="No redesign at this size")
        self.empty_lines = QVBoxLayout()
        self.empty_lines.setSpacing(4)
        self.empty_try = Button("Test it", "secondary", icon_name="ruler",
                                tooltip="Puts the height the reason names into the envelope and runs again.")
        self.empty_try.clicked.connect(self._try_height)
        self.empty.add_action(self.empty_try)
        # v1.3: the yellow box shows only tested heights; an untested estimate says so (`empty_est`)
        self.empty_est = must_read(label("", "caption"))      # v1.6 (G12)
        self.empty_est.hide()
        self.empty_find = Button("Find a size", "secondary", icon_name="search",
                                 tooltip="Real optimizer runs over a ladder of heights — only a height that gave a "
                                         "printable design is offered.")
        self.empty_find.clicked.connect(self.start_find_size)
        self.empty.add_action(self.empty_find)
        # v1.5 (S3): no redesign at the size asked — the other sizes (Design-optimized, the two between) are a click away
        self.empty_sizes = Button("Other sizes", "secondary", icon_name="scaling",
                                  tooltip="The size row: Design-optimized (where the whole design prints as designed) "
                                          "and two sizes between it and the size asked.")
        self.empty_sizes.clicked.connect(lambda: self._open_sizes("design"))
        self.empty_sizes.hide()
        self.empty.add_action(self.empty_sizes)
        # v1.1 fix round 2 (F4): when every chain stopped for time, the page offers the unlimited run too
        self.empty_unlimited = Button("Run it without the time limit", "secondary", icon_name="play",
                                      tooltip="The same model, profile and intent, with no time budget for any chain.")
        self.empty_unlimited.clicked.connect(self.start_unlimited)
        self.empty_unlimited.hide()
        self.empty.add_action(self.empty_unlimited)
        self.empty.finish_actions()
        self.empty.layout().itemAt(1).layout().insertLayout(2, self.empty_lines)
        # v1.3: one line per reason on the banner; the rest of each reason behind a collapsed Why
        self.empty_why = WhyDropdown("Why", rich_title=False)
        self.empty_why.hide()
        self._empty_rest: list = []
        self.empty.layout().itemAt(1).layout().insertWidget(3, self.empty_why)
        self.empty.layout().itemAt(1).layout().insertWidget(4, self.empty_est)
        self.empty.hide()
        # v1.6: the outcome of a run leads the sheet — under its title, above the settings (it sat
        # under the settings and the infill block, half off the sheet's bottom edge)
        sl.insertWidget(sl.indexOf(self.reason) + 1, self.empty)
        # 1.9 (D2): "What Tartnik found" at the top — read at the envelope the run will use, with the slice when it is
        # of this part at this size; the intent only recomposes the adaptation lines
        from .found_panel import FoundPanel, FoundRunner
        self.found = FoundPanel(expanded=True)
        sl.insertWidget(sl.indexOf(self.empty) + 1, self.found)
        self.found_runner = FoundRunner(self.found, self, intent=lambda: self.intent.current())
        self._found_timer = QTimer(self)
        self._found_timer.setSingleShot(True)
        self._found_timer.setInterval(FOUND_DELAY_MS)
        self._found_timer.timeout.connect(self.refresh_found)
        self._try_h: Optional[float] = None
        run_row = QHBoxLayout()
        run_row.setSpacing(8)
        self.run = Button("Run", "primary", icon_name="play", large=True,
                          tooltip="Runs the redesign operators that apply and scores 2–3 candidates (background).")
        self.run.clicked.connect(self.start)
        self.cancel = Button("Cancel", "danger", icon_name="octagon-x", tooltip="Stop the optimizer — nothing is saved.")
        self.cancel.clicked.connect(self.cancel_run)
        self.cancel.hide()
        run_row.addWidget(self.run)                      # v1.4: Run alone at the bottom
        run_row.addWidget(self.cancel)
        run_row.addStretch(1)
        sl.addLayout(run_row)
        # v1.3: the one progress bar (stage, percent, time left), fed from the worker's progress
        self._feed = ProgressFeed()
        self.bar = ProgressBar()
        sl.addWidget(self.bar)
        self.progress = label("", "value", wrap=True)      # (the stage and the time so far — the status line's words)
        self.progress.hide()
        sl.addWidget(self.progress)
        # v1.1 Phase 3 (G3): where the run happens (its own process; the window stays usable) and its last log lines
        self.proc_note = label("", "muted", wrap=True)
        self.proc_note.hide()
        sl.addWidget(self.proc_note)
        self.crash_lines = QVBoxLayout()
        self.crash_lines.setSpacing(2)
        sl.addLayout(self.crash_lines)
        sl.addStretch(1)
        setup.setMaximumWidth(860)                          # a form reads best at a line length, not the sheet's width
        self.pages.addWidget(setup)
        # ---------------- candidates
        comp = QWidget()
        cl = QVBoxLayout(comp)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(SP["md"])
        top = QHBoxLayout()
        self.back = Button("Change settings", "link", icon_name="chevron-left")
        self.back.clicked.connect(lambda: self.pages.setCurrentIndex(0))
        top.addWidget(self.back)
        top.addStretch(1)
        self.summary = label("", "muted")
        top.addWidget(self.summary)
        cl.addLayout(top)
        self.cmp_note = label("", "muted", wrap=True)      # v1.1 Phase 3 (G3): an in-process run says so here too
        self.cmp_note.hide()
        cl.addWidget(self.cmp_note)
        # v1.4 (R10): Lattice infill asked for and no infill design came back — one line why (never silent)
        self.infill_note = StatusLine("info", "", small=True)
        self.infill_note.hide()
        cl.addWidget(self.infill_note)
        # 1.9 (row D1d): the thin-bar network the run found — one line, the numbers in its tooltip
        self.network_note = StatusLine("info", "", small=True)
        self.network_note.hide()
        cl.addWidget(self.network_note)
        # v1.3: Find a size found nothing — a large warning over the closest attempt
        self.cmp_warn = QFrame()
        self.cmp_warn.setProperty("role", "banner")
        set_prop(self.cmp_warn, "status", "fail")
        wl = QVBoxLayout(self.cmp_warn)
        wl.setContentsMargins(14, 10, 14, 10)
        wl.setSpacing(4)
        self.cmp_warn_title = label("No printable size found", "heading")
        wl.addWidget(self.cmp_warn_title)
        self.cmp_warn_cause = label("", "heading", wrap=True)
        self.cmp_warn_cause.setProperty("uiText", "caption")   # v1.3: a sentence (the wording), one line
        wl.addWidget(self.cmp_warn_cause)
        self.cmp_warn_advice = label("", "sentence", wrap=True)
        wl.addWidget(self.cmp_warn_advice)
        self.cmp_warn.hide()
        cl.addWidget(self.cmp_warn)
        cl.addWidget(self._make_size_row())              # v1.5 (S3): True to scale · 2 between · Design-optimized
        self.grid_w = QWidget()
        self.grid = QGridLayout(self.grid_w)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(10)
        cl.addWidget(self.grid_w, 1)
        self.pages.addWidget(comp)
        self.pages.setCurrentIndex(0)
        # v1.4 (R03): *Use* for every design in a footer that never scrolls away (the panes' own *Use this design*
        # sits under their scores, below the fold at 1366 × 768)
        foot = self.use_footer()
        self.use_note = label("Opens as the current result; nothing is saved until Export.", "caption")
        foot.addWidget(self.use_note, 1)
        self.use_btns: list = []
        self._use_btn_row = QHBoxLayout()
        self._use_btn_row.setSpacing(8)
        foot.addLayout(self._use_btn_row)
        self.foot_frame.hide()
        self.pages.currentChanged.connect(lambda _i: self._refresh_use_footer())

    # ------------------------------------------------------------------ setup
    def set_source(self, ps: Any, *, model: Any = None, nozzle: Any = None, reason: str = "",
                   reasons: Sequence = (), size: Optional[dict] = None) -> None:
        """The slice to redesign (the window's STL result), its model as loaded, and the slice's diagnosis (`reasons`,
        candidates.diagnose — shown only when no candidate comes back and the envelope's own cannot be read).
        v1.3: ``size`` = the Size step's request (`stl_panel.ModelSizeCard.size_request`) — the sheet opens
        with its mode and values (`set_size_request`).
        v1.5 (S2): a different model (its hash) or preset clears *Find a size* — the search (a running one stops), its
        table, pick, *Use this size*, *Show closest* and caption — and the settings page comes back
        (`reset_find`); a search finished earlier this session on this model and preset shows again (`_restore_find`)."""
        key = self._find_key(ps, model)
        if self._find is not None and self._find.get("key") != key:
            self.reset_find()
        if self.job is not None and self.job.running:
            return
        if self._sizes is not None and self._sizes.get("key") != getattr(ps, "key", None):
            self._sizes_clear()                        # v1.5 (S3): another model's sizes are not this one's
        self.ps, self.model = ps, model
        if size:
            self.set_size_request(size)
        self._slice_reasons = list(reasons or [])
        name = getattr(model, "disp", None) or getattr(ps.plan, "name", "")
        c = H.status_counts(ps.statuses or [])
        n = int(ps.plan.n_layers)
        h_um = self.sliced_height_um(ps)
        at = f"sliced at {h_um:,.0f} µm" if h_um else "as sliced"
        full = (f"{name} — {at}: {c.get('fail', 0):,} of {n:,} layers fail" if c.get("fail") else
                f"{name} — {at}: {n:,} layers")
        at_s = f"{h_um:,.0f} µm" if h_um else "as sliced"          # v1.3: a title of ≤ 6 words
        self.source.setText(f"{name} · {at_s} · {c.get('fail', 0):,} of {n:,} layers fail" if c.get("fail") else
                            f"{name} · {at_s} · {n:,} layers")
        self.source.setToolTip(full)
        if reason and reason.startswith("Layer"):
            reason = f"At that size — {reason}"                  # "At that size — Layers 35–36: …"
        elif reason:
            reason = f"At that size, {reason[0].lower() + reason[1:]}"
        from .adapters import ui_marks, um_text
        set_line(self.reason, ui_marks(reason) if reason else "")     # v1.3 (H3): one line, "(est.)"
        self.reason.setVisible(bool(reason))
        self.empty.hide()
        self._nozzle = nozzle
        self._current_prof = ps.plan.profile
        self.preset.blockSignals(True)
        self.preset.clear()
        opts = H.nozzle_options()
        for i, o in enumerate(opts):
            full = um_text(H.nozzle_label(o))
            short = full.split(" (", 1)[0]          # the box: the name; the rest is its tooltip (p3); "µm" (2026-11-07)
            self.preset.addItem(f"{o} · {short}" if str(o) not in short else short, o)
            self.preset.setItemData(i, full, Qt.ItemDataRole.ToolTipRole)
        self.preset.blockSignals(False)
        self.preset.setMinimumWidth(self.preset.minimumSizeHint().width())     # never narrower than its label
        self.refresh_profile()
        self.refresh_slice_line()
        self.error.hide()
        self.pages.setCurrentIndex(0 if not self.candidates or getattr(self, "_cand_key", None) != ps.key else 1)
        self._env_edited(user=False)
        if self._find is None:
            self._restore_find()
        self.refresh_found()                           # 1.9 (D2): the list at the envelope, at once

    # ------------------------------------------------------------------ v1.1 A2: the one active profile
    def profile(self) -> tuple:
        """(nozzle, ProcessProfile) the redesign uses: the header's (the window's `active_profile`); without a window
        (tests of the sheet alone) the slice's own."""
        if callable(self._active):
            try:
                return self._active()
            except Exception:
                log.exception("active profile")
        prof = getattr(self, "_current_prof", None)
        return (getattr(prof, "nozzle_um", None), prof)

    def refresh_profile(self) -> None:
        """The header changed (or the sheet opened): the line, the preset box and the three fields follow it."""
        nozzle, prof = self.profile()
        self.prof_line.setText(profile_line(nozzle, prof))
        i = next((j for j in range(self.preset.count()) if str(self.preset.itemData(j)) == str(nozzle)), -1)
        if i >= 0 and i != self.preset.currentIndex():
            self.preset.blockSignals(True)
            self.preset.setCurrentIndex(i)
            self.preset.blockSignals(False)
            self.preset.setToolTip(str(self.preset.itemData(i, Qt.ItemDataRole.ToolTipRole) or ""))
        for f, fld in self.prof_fields.items():
            v = getattr(prof, f, None) if prof is not None else None
            if not fld.hasFocus() and v is not None:
                fld.blockSignals(True)
                fld.setValue(float(v))
                fld.blockSignals(False)
        if hasattr(self, "slice_line"):
            self.refresh_slice_line()
        f = getattr(self, "_find", None)
        if f is not None and f.get("key") is not None and self.ps is not None and f["key"] != self._find_key():
            self.reset_find()                          # v1.5 (S2): another preset or its values: the search starts clean
        self._update_run()
        timer = getattr(self, "_found_timer", None)
        if timer is not None and self.ps is not None:   # 1.9 (D2): the list follows the profile
            timer.start()

    def _toggle_profile_editor(self) -> None:
        on = not self.prof_edit.isVisible()
        self.prof_edit.setVisible(on)
        self.prof_change.setText("Done" if on else "Change…")
        self.refresh_profile()

    def _preset_picked(self, i: int) -> None:
        n = self.preset.itemData(i)
        nozzle, _prof = self.profile()
        if callable(self._apply_profile) and str(n) != str(nozzle):
            self._apply_profile(n, {})
        self.refresh_profile()

    def _value_edited(self, f: str) -> None:
        fld = self.prof_fields[f]
        if not fld.isValid() or fld.value() is None:
            return
        nozzle, _prof = self.profile()
        if callable(self._apply_profile):
            self._apply_profile(nozzle, {f: float(fld.value())})
        self.prof_line.setText(profile_line(*self.profile()))

    @staticmethod
    def sliced_height_um(ps: Any) -> Optional[float]:
        """The height the slice on screen was made at (µm): its mesh's z extent, else layers × layer height."""
        mesh = getattr(ps, "mesh", None)
        try:
            if mesh is not None:
                return float(mesh.extents[2]) * 1000.0
        except Exception:
            pass
        try:
            return float(ps.plan.n_layers) * float(ps.plan.profile.layer_height_um)
        except Exception:
            return None

    def _intent_changed(self, key: str) -> None:
        runner = getattr(self, "found_runner", None)
        if runner is not None:                           # 1.9 (D2): the adaptation lines follow the intent
            runner.set_intent(key)
        self.intent_help.setText(INTENT_LINE.get(key, ""))
        self.intent_help.setToolTip(INTENT_HELP.get(key, ""))
        line = getattr(self, "trim_preserve", None)
        if line is not None:                             # the trimmed design's Preserve line, under Preserve only
            line.setVisible(key == "preserve")

    def _env_fields(self) -> list:
        mode = self.env_mode.current()
        return {"height": [self.height, self.width], "scale": [self.scale],
                "box": [self.box_x, self.box_y, self.box_z]}.get(mode, [self.height, self.width])

    def _update_run(self) -> None:
        bad = next((f.message() for f in self._env_fields() if not f.isValid()), None)
        if bad is None and self.env_mode.current() == "box" and all(
                f.value() is None for f in (self.box_x, self.box_y, self.box_z)):
            bad = "Give at least one box limit (X, Y or Z)."
        if bad is None and self.profile()[1] is None:
            bad = "No active profile — the preset table could not be read (see the header)."
        running = self.job is not None and self.job.running
        self.run.setEnabled(not bad and not running and self.ps is not None)
        self.run.setToolTip(bad or ("The optimizer is running." if running else
                                    "Runs the redesign operators that apply and scores 2–3 candidates (background)."))
        if hasattr(self, "find_btn"):
            ok = not bad and not running and self.ps is not None and self._extents() is not None
            self.find_btn.setEnabled(ok)
            self.empty_find.setEnabled(ok)

    # ------------------------------------------------------------------ v1.3: the size carried over
    def _extents(self) -> Optional[list]:
        """The model's extents as loaded (mm), else None."""
        mesh = getattr(self.model, "mesh", None)
        try:
            return [float(v) for v in mesh.extents] if mesh is not None else None
        except Exception:
            return None

    def request(self) -> dict:
        """The envelope on screen as a size request (`find_size` form): {"mode", "height_um", "max_width_um",
        "scale", "box_um", "separate"}."""
        mode = self.env_mode.current()
        req = {"mode": mode}
        if mode == "box":
            req["box_um"] = [f.value() for f in (self.box_x, self.box_y, self.box_z)]
            req["separate"] = bool(self.box_sep.isChecked())
        elif mode == "scale":
            req["scale"] = float(self.scale.value() or 1.0)
        else:
            req["height_um"] = float(self.height.value() or DEFAULT_TARGET_HEIGHT_MM * 1000.0)
            w = self.width.value()                      # v1.4 (R12): blank = no width limit
            req["max_width_um"] = float(w) if w else None
        return req

    def envelope_height_um(self, req: Optional[dict] = None) -> Optional[float]:
        """The height (µm) the envelope gives this model (a box as the Size step fits it)."""
        from ..optimize.find_size import request_height_um
        req = req or self.request()
        ex = self._extents()
        if ex is None:
            return float(req["height_um"]) if req.get("mode", "height") == "height" else None
        prof = self.profile()[1]
        return request_height_um(ex, req, float(getattr(prof, "layer_height_um", 2.0) or 2.0))

    def set_size_request(self, req: dict) -> None:
        """The Size step's request (a box set for a model, say 4 mm × 4 mm × 150 µm, carries over to *Optimize for
        AJ*): its mode and values into the
        envelope — applied when it changed since it was last carried over, so an edit made here stays while the Size
        step is unchanged."""
        req = dict(req or {})
        if not req or req == self._size_req:
            return
        self._size_req = dict(req)
        mode = str(req.get("mode") or "height")
        sha = getattr(self.model, "sha", None)
        if mode == "scale" and req.get("sha") and sha and req["sha"] != sha:
            mode = "height"                            # (a scale of another mesh — an unsaved design: its height)
        fields = (self.height, self.width, self.scale, self.box_x, self.box_y, self.box_z)
        for f in fields:
            f.blockSignals(True)
        self.box_sep.blockSignals(True)
        try:
            if mode == "box":
                b = (list(req.get("box_um") or []) + [None] * 3)[:3]
                for f, v in zip((self.box_x, self.box_y, self.box_z), b):
                    f.setValue(None if v is None else round(float(v), 1))
                self.box_sep.setChecked(bool(req.get("separate")))
            elif mode == "scale" and req.get("scale"):
                self.scale.setValue(float(req["scale"]))
            else:
                mode = "height"
                if req.get("height_um"):
                    self.height.setValue(round(float(req["height_um"]), 1))
                need = req.get("width_um")           # the part's width at that height: the max width never caps it
                if self.width.value() is not None and need and float(need) > float(self.width.value()):
                    self.width.setValue(float(math.ceil(float(need))))
        finally:
            for f in fields:
                f.blockSignals(False)
            self.box_sep.blockSignals(False)
        self.env_mode.blockSignals(True)
        self.env_mode.set_current(mode)
        self.env_mode.blockSignals(False)
        self.env_pages.setCurrentIndex(ENV_INDEX[mode])
        self._carried = self.request()
        self._env_edited(user=False)

    def _env_mode_picked(self, key: str) -> None:
        self.env_pages.setCurrentIndex(ENV_INDEX.get(key, 0))
        self._env_edited()

    def _env_edited(self, user: bool = True) -> None:
        """The header line follows the envelope: "4 × 4 mm · 150 µm tall (from the Size step)" while it is the Size
        step's, "(edited here)" after a change here."""
        req = self.request()
        carried = getattr(self, "_carried", None)
        line = size_line(req, self.envelope_height_um(req))
        if carried is not None:
            same = carried == req
            self.size_from.setText(f"{line} " + ("(from the Size step)" if same else "(edited here)"))
            self.size_from.show()
        else:
            self.size_from.hide()
        self._update_run()
        timer = getattr(self, "_found_timer", None)
        if timer is not None:                            # 1.9 (D2): the list follows the envelope
            timer.start()

    # ------------------------------------------------------------------ 1.9 (D2): what Tartnik found
    def found_size(self) -> dict:
        """The envelope as the run passes it (`run_params`), as `found.stack_for` keywords."""
        prm = run_params(self.params())
        return {"target_height_mm": prm.get("target_height_mm"), "max_width_mm": prm.get("max_width_mm"),
                "box_mm": prm.get("box_mm"), "separate_z": bool(prm.get("separate_z") or False)}

    def refresh_found(self) -> None:
        """Read the list at the envelope on screen (background), with the slice when it is of this part at this
        size."""
        self._found_timer.stop()
        ps, prof = self.ps, self.profile()[1]
        mesh = getattr(self.model, "mesh", None)
        source = mesh if mesh is not None else getattr(ps, "result", None)
        if ps is None or prof is None or source is None or any(not f.isValid() for f in self._env_fields()):
            self.found_runner.clear()
            return
        try:
            size = self.found_size()
        except Exception:                                # an envelope the run would refuse: nothing to read
            self.found_runner.clear()
            return
        if size.get("box_mm") is not None and all(v is None for v in size["box_mm"]):
            self.found_runner.clear()
            return
        ident = getattr(self.model, "sha", None) or getattr(ps, "key", None)
        h = self.envelope_height_um()
        from .found_panel import too_large, too_large_text
        n = (h / float(prof.layer_height_um)) if (h and getattr(prof, "layer_height_um", None)) else None
        if too_large(n):                                 # never cut thousands of layers just to list them
            self.found_runner.hold(too_large_text(int(round(n))))
            return
        where = f"The envelope ({h:,.0f} µm tall)." if h else "The envelope."
        self.found_runner.request(ident, source, prof, size, result=getattr(ps, "result", None),
                                  reasons=getattr(self, "_slice_reasons", None) or None, where=where)

    def slice_options(self) -> dict:
        """The settings column's slice options (fill edges, print order, widen, growth) for the run."""
        if callable(self._slice_options):
            try:
                return {k: v for k, v in dict(self._slice_options() or {}).items() if v is not None}
            except Exception:
                log.exception("slice options")
        return {}

    def refresh_slice_line(self) -> None:
        o = self.slice_options()
        if not o:
            self.slice_line.hide()
            return
        bits = slice_bits(o)
        # v1.3 fix round (2026-11-07): one short line that says the settings carried over, + only what is not the
        # default; the whole list is the tooltip
        changed = [bits[k][:1].lower() + bits[k][1:] for k in bits if o.get(k) != SLICE_DEFAULTS.get(k)]
        self.slice_line.setText(" · ".join(["Slice settings from Settings"] + changed))
        self.slice_line.setToolTip(f"{' · '.join(bits.values())}. {SLICE_TIP}")
        self.slice_line.show()

    def params(self) -> dict:
        """The run's parameters: the intent, the envelope (a box: ``box_mm`` + ``separate_z``; its height as
        ``target_height_mm`` for the words), removal, the preset, the lattice infill and the settings column's slice options."""
        req = self.request()
        prm = dict(intent=self.intent.current(), allow_removal=self.allow.isChecked(), preset=self.profile()[0])
        prm["allow_loss"] = self.lose.isChecked()       # 1.9 (D1f)
        mode = req["mode"]
        if mode == "box":
            prm["box_mm"] = tuple(None if v is None else float(v) / 1000.0 for v in req["box_um"])
            prm["separate_z"] = bool(req["separate"])
            h = self.envelope_height_um(req)
            prm["target_height_mm"] = (h / 1000.0) if h else None
            prm["max_width_mm"] = None
        elif mode == "scale":
            prm["scale"] = float(req["scale"])
            h = self.envelope_height_um(req)
            prm["target_height_mm"] = (h / 1000.0) if h else None
            prm["max_width_mm"] = None
        else:
            prm["target_height_mm"] = float(req["height_um"]) / 1000.0
            prm["max_width_mm"] = (float(req["max_width_um"]) / 1000.0 if req.get("max_width_um") else None)
        inf = self.infill.value()                        # v1.3: Lattice infill (None = Off)
        if inf:
            prm["infill"] = inf
        so = self.slice_options()
        if so:
            prm["slice_options"] = so
        if self.work_budget.isChecked():                 # 1.9 (B3): only when on (off: the parameters as before)
            prm["budget"] = "work"
        return prm

    # ------------------------------------------------------------------ run
    def start(self, *, chain_budget_s: Any = None, unlimited: bool = False, size: Optional[str] = None) -> None:
        """Run the optimizer in its own process (v1.1 Phase 3, G3 — `optimize.worker`); a run already going asks to be
        cancelled first.  v1.1 fix round (F2): ``unlimited=True`` (*Run it without the time limit*) re-runs the LAST
        run's model, profile and intent with ``chain_budget_s`` (None = no time limit).
        v1.5 (S3): ``size`` = a key of the size row: the designs at that size (its own envelope, `_size_prm`); the
        progress shows in the size row and the result is kept for that size."""
        if self.ps is None:
            return
        if self.job is not None and self.job.running and not self._replace_running():
            return
        last = getattr(self, "_run_prm", None)
        same = bool(unlimited and last and getattr(self, "_run_prof", None) is not None
                    and getattr(self, "_run_source", None) is not None)
        size = size if (size and self._sizes is not None and not same) else None
        prm = dict(last) if same else (self._size_prm(size) if size else self.params())
        prof = self._run_prof if same else self.profile()[1]   # v1.1 A2: the header's profile, never a preset's defaults
        if prof is None:
            self._update_run()
            return
        mesh = getattr(self.model, "mesh", None)
        source = self._run_source if same else (mesh if mesh is not None else self.ps.result)
        from pathlib import Path as _P
        stem = _P(getattr(self.model, "disp", "") or "").stem or getattr(self.ps.plan, "name", "") or None
        from ..optimize import worker as Wk
        self._run_key = (self.ps.key, tuple(sorted((k, str(v)) for k, v in prm.items())))
        self._run_prof = prof
        self._run_prm = dict(prm)
        self._run_source = source
        run_prm = run_params(prm)
        self._run_unlimited = bool(unlimited)
        other = self.other_outcome(prm, prof)                   # v1.1 (after F1): never a circular suggestion
        if other:
            run_prm["other_outcome"] = other
        if unlimited:
            run_prm["chain_budget_s"] = chain_budget_s          # passed through optimize.worker (F1's keyword)
        self.job = Wk.start(source, prof, run_prm, stem, label=f"optimize {getattr(self.ps.plan, 'name', '')}",
                            adapter=progress_adapter, test_hook=getattr(self, "_test_hook", ""))
        self.error.hide()
        self.empty.hide()
        clear_layout(self.crash_lines)
        self.run.hide()
        self.cancel.show()
        self.cancel.setEnabled(True)
        self._feed = ProgressFeed()                    # v1.3: the one progress bar
        self.bar.follow(self._feed, "Starting the optimizer")
        self.progress.setText("Starting the optimizer…")
        note = getattr(self.job, "note", "") or ""
        self._run_note = note
        if unlimited:                                  # v1.3: its one line says what this run means first
            note = UNLIMITED_NOTE + (" " + note if note else "")
        set_line(self.proc_note, note or "Runs in its own process — the window stays usable: close this sheet and "
                                         "keep working; Optimize for AJ… (Ctrl+Shift+O) brings it back.")
        self.proc_note.show()
        self._run_size = size if not same else getattr(self, "_run_size", None)
        if self._run_size:                             # v1.5 (S3): the size row shows this run's progress
            self.size_bar.follow(self._feed, f"Making the designs at {self._size_times(self._run_size)}")
            self.size_msg.hide()
        self._set_running(True)
        self._update_run()
        self._timer.start()
        self.runChanged.emit(True)

    # v1.1 (after F1): each intent's last outcome per design + profile + size, for the other intent's run
    def _outcome_key(self, prm: dict, prof: Any) -> tuple:
        key = getattr(self.ps, "key", None) if self.ps is not None else None
        rest = tuple(sorted((k, str(v)) for k, v in prm.items() if k not in ("intent", "chain_budget_s")))
        return (repr(key), repr(prof), rest)

    def other_outcome(self, prm: dict, prof: Any) -> Optional[dict]:
        """The other intent's `Candidates.outcome` from this session's last run of the same design / profile / size."""
        other = "solid" if prm.get("intent") == "preserve" else "preserve"
        got = (getattr(self, "_outcomes", None) or {}).get(self._outcome_key(prm, prof), {}).get(other)
        return dict(got) if got else None

    def _keep_outcome(self, out: Any) -> None:
        raw = out.get("raw") if isinstance(out, dict) else out
        oc = getattr(raw, "outcome", None)
        prm, prof = getattr(self, "_run_prm", None), getattr(self, "_run_prof", None)
        if not isinstance(oc, dict) or not oc.get("intent") or prm is None:
            return
        if not hasattr(self, "_outcomes"):
            self._outcomes = {}
        self._outcomes.setdefault(self._outcome_key(prm, prof), {})[str(oc["intent"])] = dict(oc)

    def _replace_running(self) -> bool:
        """A second run while one is going: ask to cancel the first (Dialogs.ask); True = it was cancelled."""
        ask = self._ask
        ans = "keep"
        if callable(ask):
            ans = ask("The optimizer is running", "An optimizer run is still going. Cancel it and start the new one?",
                      [("restart", "Cancel it and start"), ("keep", "Keep the running one")])
        if ans != "restart":
            return False
        job = self.job
        job.cancel()
        t0 = time.monotonic()
        while job.running and time.monotonic() - t0 < 6.0:          # terminate + kill: well under 3 s
            from PySide6.QtCore import QCoreApplication
            QCoreApplication.processEvents()
            time.sleep(0.01)
        self._timer.stop()
        self._finish(job, quiet=True)
        return not job.running

    def _set_running(self, on: bool) -> None:
        """While the worker runs the sheet's own controls are disabled — Cancel stays (G3); the rest of the window
        works as usual."""
        for w in (self.intent, self.height, self.width, self.prof_change, self.preset, self.allow, self.lose,
                  self.work_budget,
                  self.back,
                  self.empty_try, self.empty_unlimited, *self.prof_fields.values(), self.env_mode, self.scale,
                  self.box_x, self.box_y, self.box_z, self.box_sep, self.find_btn, self.empty_find, self.find_use,
                  self.size_pick, self.size_make, self.size_scale, self.size_fp, self.empty_sizes):
            w.setEnabled(not on)
        if not on:
            self._size_enable()
        for pane in self.panes:
            b = getattr(pane, "use", None)
            if b is not None:
                b.setEnabled(not on)
                b.setToolTip("The optimizer is running — Cancel it, or wait for the new designs." if on else
                             "Make this the current design, in memory — nothing is written until Export.")
        for b in getattr(self, "use_btns", []):          # v1.4 (R03): the footer's Use buttons follow
            b.setEnabled(not on)

    def running(self) -> bool:
        return self.job is not None and self.job.running

    # ------------------------------------------------------------------ v1.4 (R03): Use, always in view
    def _fill_use_footer(self) -> None:
        clear_layout(self._use_btn_row)
        self.use_btns = []
        for pane in self.panes:
            if getattr(pane, "use", None) is None or pane.candidate is None:
                continue
            letter = str(pane.title.text()).split(" · ", 1)[0].strip() or "this"
            best = pane.property("best") == "true"
            b = Button(f"Use {letter}", "primary" if best else "secondary", icon_name="circle-check",
                       tooltip=f"Use design {pane.title.text()}" + (" (best first)" if best else "") + " — "
                               + str(pane.use.toolTip()))
            b.clicked.connect(pane.use.click)
            b.setEnabled(pane.use.isEnabled())
            self._use_btn_row.addWidget(b)
            self.use_btns.append(b)
        self._refresh_use_footer()

    def _refresh_use_footer(self) -> None:
        on = bool(getattr(self, "use_btns", None)) and self.pages.currentIndex() == 1
        self.foot_frame.setVisible(on)
        if self.isVisible():
            self._place()

    def cancel_run(self) -> None:
        if self.job is not None and self.job.running:
            self.job.cancel()
            self.cancel.setEnabled(False)
            self.progress.setText("Cancelling…")

    def status_line(self) -> str:
        """The run in one line for the window's status bar while the sheet is closed ("optimizing · 42% · 31 s")."""
        job = self.job
        if job is None or not job.running:
            return ""
        f = self._find
        if f is not None and f.get("active"):          # v1.3
            return (f"finding a size · run {len(f['search'].rows) + 1} of up to {f['search'].planned()} · "
                    f"{J.fmt_duration(time.monotonic() - f['t0'])}")
        snap = job.snapshot()
        frac = snap.get("fraction")
        pct = f" · {float(frac):.0%}" if frac is not None else ""
        return f"optimizing{pct} · {J.fmt_duration(snap.get('elapsed_s'))}" + (" · cancelling" if snap.get(
            "cancelling") else "")

    def _poll(self) -> None:
        job = self.job
        if job is None:
            self._timer.stop()
            return
        snap = job.snapshot()
        frac = snap.get("fraction")
        line = snap.get("message") or snap.get("stage") or "working"
        self.progress.setText(f"{line} · {J.fmt_duration(snap.get('elapsed_s'))}"
                              + (" — cancelling…" if snap.get("cancelling") else ""))
        find = self._find if (self._find is not None and self._find.get("active")) else None
        if find is not None and self._window_model_changed(find):
            self.reset_find()                          # v1.5 (S2): another file was opened: the search stops
            return
        if find is not None and job.running and not find.get("capped") and not find.get("stop") \
                and float(snap.get("elapsed_s") or 0.0) >= self._try_cap_s():
            find["capped"] = True                      # v1.5 (S1): the try's wall-time cap — not settled
            job.cancel()
        if find is not None:                            # v1.3: the whole search on one bar
            done = len(find["search"].rows)
            planned = max(1, find["search"].planned())
            f = (done + (float(frac) if frac is not None else 0.0)) / planned
            self._find_feed(min(0.99, f), f"{find['h']:,.0f} µm · run {done + 1} of up to {planned}")
        elif frac is not None:
            self._feed(float(frac), str(line)[:90])
        if not job.running:
            self._timer.stop()
            if find is not None:
                self._finish_probe(job)
            else:
                self._finish(job)

    def _finish(self, job: Any, quiet: bool = False) -> None:
        if self.job is job:
            self.job = None
        self.last_job = job
        if self._run_size:
            self.size_bar.finish()
            if job.status != "done":                   # v1.5 (S3): a size's run cancelled or crashed: said on its row
                self.size_msg.set("info" if job.status == "cancelled" else "fail",
                                  "Cancelled — nothing made at this size" if job.status == "cancelled" else
                                  "The run stopped unexpectedly — nothing made at this size")
                self.size_msg.show()
                self._run_size = None
        self.run.show()
        self.cancel.hide()
        self.bar.finish()
        self.progress.hide()
        self._set_running(False)
        self._update_run()
        note = getattr(job, "note", "") or ""
        # v1.3 fix round (2026-11-07): where a finished run ran is a detail — the candidates line's tooltip; the setup
        # page keeps its line only when the run did not finish
        self._run_note = note
        set_line(self.proc_note, note)
        self.proc_note.setVisible(bool(note) and job.status != "done")
        set_line(self.cmp_note, note)
        self.cmp_note.hide()
        clear_layout(self.crash_lines)
        status = job.status
        sev, line = "info", ""
        if status == "done":
            from ..optimize import worker as Wk
            out = job.result
            self._keep_outcome(out)
            res = self._wrap(out)
            if isinstance(out, dict):
                Wk.carry_diagnosis(out)
            self._note_tested(getattr(self, "_run_prm", None), not (isinstance(res, NoCandidate) or not res))
            size = self._run_size if self._sizes is not None else None
            empty = isinstance(res, NoCandidate) or not res
            if size:                                   # v1.5 (S3): the designs of one size of the size row
                self._sizes["results"][size] = res if not empty else (
                    res if isinstance(res, NoCandidate) else NoCandidate(None, {}))
                self._show_size(size)
                n = 0 if empty else len(res)
                sev, line = ("warn", "The optimizer finished — no redesign prints at that size.") if empty else \
                    ("ok", f"The optimizer finished — {n} design{'s' if n != 1 else ''} at that size.")
            elif empty:
                self.show_no_candidate(res if isinstance(res, NoCandidate) else NoCandidate(None, {}))
                self._sizes_begin(res)
                sev, line = "warn", "The optimizer finished — no redesign prints at this size (Optimize for AJ… says why)."
                raw_ = out.get("raw") if isinstance(out, dict) else None
                if getattr(raw_, "elements_unchecked", ""):
                    # v1.8 (E5b): the elements could not be found — a defect of the program, never "no redesign prints"
                    sev, line = "fail", ("The optimizer finished — no design could be checked for the model's holes, "
                                         "bores and rooms, a defect of the program (Optimize for AJ… says which error).")
                elif getattr(raw_, "defects_only", False):
                    # v1.8 (E5c): every design lost to a check that could not be completed (facts, not words)
                    sev, line = "fail", ("The optimizer finished — no design could be checked, a defect of the program "
                                         "(Optimize for AJ… says which check).")
                elif getattr(raw_, "check_defects", None):
                    # v1.8 (E5c): some designs lost to a defect, the others to another reason: both said
                    sev, line = "fail", ("The optimizer finished — no redesign at this size, and some designs could "
                                         "not be checked, a defect of the program (Optimize for AJ… says why).")
            else:
                self.show_candidates(res, key=self.ps.key if self.ps is not None else None)
                self._sizes_begin(res)
                n = len(self.candidates)
                sev, line = "ok", f"The optimizer finished — {n} design{'s' if n != 1 else ''} to compare."
            fr = list(getattr(out.get("raw") if isinstance(out, dict) else None, "failed_routes", None) or [])
            if fr:                                     # routes that raised are counted, never only logged
                from ..optimize.candidates import failed_routes_text
                line += " " + failed_routes_text(fr)
        elif status == "cancelled" and self._show_early(job):
            # the designs scored before the cancel, offered with the plain label (the ranking is not final)
            sev, line = "info", self._early_line
        elif status == "cancelled" and str(getattr(job, "elements_unchecked", "") or ""):
            # 1.9: stopped before any design was scored, and none could be: the model's holes, bores and rooms were
            # not found (a defect of the program) — said as the command line's stop says it
            why = P.app_text(str(job.elements_unchecked))
            self.error.set("fail", "Cancelled — no design could be checked (a defect of the program); nothing was "
                                   "saved.")
            self.error.show()
            for para in P.split_para(why):
                self.crash_lines.addWidget(label(para, "muted", wrap=True))
            sev, line = "fail", ("Optimizer cancelled before any design was scored — nothing was saved; no design "
                                 "could be checked for the model's holes, bores and rooms, a defect of the program.")
        elif status == "cancelled":
            self.error.set("info", "Optimizer cancelled — nothing was saved." if getattr(job, "in_process", False) else
                           "Cancelled — the optimizer process was ended; nothing was saved or shown.")
            self.error.show()
            sev, line = "info", "Optimizer cancelled — nothing was saved."
        elif status == "crashed":                   # the worker died (an exception, a crash, memory): the app is fine
            msg = job.error or "The optimizer stopped unexpectedly — the app is fine; try a smaller size or the other intent."
            head, rest = split_line(msg)                # v1.3: one line; the rest is the banner's tooltip
            self.error.set("fail", A_esc(head))
            self.error.setToolTip(msg if rest else "")
            self.error.show()
            tail = job.log_tail(6) if hasattr(job, "log_tail") else []
            if tail:
                self.crash_lines.addWidget(label("The optimizer's last lines:", "muted"))
                for ln in tail:
                    w = label(ln, "code", wrap=True)
                    self.crash_lines.addWidget(w)
            sev, line = "fail", msg
        else:
            self.error.set("fail", A_esc(f"The optimizer failed: {job.error}"))
            self.error.show()
            sev, line = "fail", f"The optimizer failed: {job.error}"
        self._run_size = None
        if not quiet:
            self.runChanged.emit(False)
            self.runFinished.emit(sev, line)

    def _show_early(self, job: Any) -> bool:
        """a cancelled run that had scored a printable design shows it (`job.early`), labelled "Stopped early
        — N designs scored, the ranking is not final."; False when there is none (the plain cancel line then)."""
        early = getattr(job, "early", None)
        if not isinstance(early, dict) or self._run_size:
            return False
        res = self._wrap(early)
        if isinstance(res, NoCandidate) or not res:
            return False
        self.show_candidates(res, key=self.ps.key if self.ps is not None else None)
        note = str((getattr(early.get("raw"), "notes", None) or ["stopped early"])[0])
        self._early_line = note[:1].upper() + note[1:] + "."
        self.error.set("info", self._early_line)
        self.error.show()
        set_line(self.cmp_note, self._early_line)    # (the designs' page says it too)
        self.cmp_note.show()
        return True

    def _wrap(self, out: Any) -> Any:
        """The run's result as the sheet shows it: `Shown` (the 0-FAIL candidates, best first, + the run and the held
        ones) or `NoCandidate` (v1.1 0-FAIL gate: no optimized geometry may FAIL)."""
        if isinstance(out, (Shown, NoCandidate)):
            return out
        if not isinstance(out, dict):                # a v1.0-style list
            raw = list(out or [])
            fl = [candidate_fail_layers(c) for c in raw]
            out = {"raw": out, "fail_layers": fl, "env_reasons": None}
        raw = out.get("raw")
        raw = raw if raw is not None else []                # an EMPTY Candidates is falsy: keep it (its why)
        fl = list(out.get("fail_layers") or [candidate_fail_layers(c) for c in raw])
        items = list(raw)
        # 1.9: a design whose FAIL layers could not be counted (None) is never shown as printing: it is held back
        cands = [c for c, n in zip(items, fl) if n is not None and int(n) == 0]
        prm = getattr(self, "_run_prm", None) or self.params()
        if cands:
            return Shown(cands, run=raw, held=[held_record(c) for c, n in zip(items, fl) if n is None or int(n) != 0])
        return NoCandidate(out.get("env_reasons"), prm, run=raw,
                           dropped=[getattr(c, "name", "?") for c, n in zip(items, fl) if n is not None],
                           uncounted=[getattr(c, "name", "?") for c, n in zip(items, fl) if n is None])

    def show_no_candidate(self, nc: "NoCandidate") -> None:
        """No candidate: say why at THIS envelope (the diagnosis of the original sliced at it; else the
        slice's own, said so) and offer the height that keeps the detail — never "no operator" as a dead end."""
        clear_layout(self.empty_lines)
        self._empty_rest = []
        prm = self.params()
        env = f"{(prm.get('target_height_mm') or 0.0) * 1000:,.0f} µm tall"
        reasons = nc.reasons
        where = f"At {env}"
        if reasons is None:
            reasons, where = self._slice_reasons, "At the sliced size"
        details = [r for r in reasons or () if getattr(r, "code", "") == "DETAIL"]
        shown = details or [r for r in reasons or () if getattr(r, "severity", "") in ("fail", "warn")]
        run_reasons = list(getattr(nc, "run_reasons", None) or [])
        said: list = []                                # v1.1 fix round (F2): each sentence once
        if getattr(nc, "network_line", ""):            # 1.9 (row D1d): the thin-bar network found, and its merges
            self._empty_line((nc.network_line, "muted"))
            for para in P.split_para(nc.network_note) if nc.network_note else []:
                self._empty_rest.append(para)
        # v1.1 fix round 2 (F4): every line as tall as its wrapped text (WrapLabel), never clipped
        if run_reasons:                                # (v1.1): why nothing reached 0 FAIL, what would work
            for txt in run_reasons[:3]:
                txt = new_sentences(P.fix_layers(txt), said)
                txt = mark_estimates(txt, self.tested_at)     # v1.3: only tested heights are offered
                for para in P.split_para(txt) if txt else []:
                    self._empty_line(para)
        if getattr(nc, "dropped", None):
            n = len(nc.dropped)
            self._empty_line((f"{n} design{'s' if n != 1 else ''} still had failing layers, so "
                              f"{'it is' if n == 1 else 'they are'} not shown (an optimized design never fails).",
                              "muted"))
        if getattr(nc, "uncounted", None):                # 1.9: a count that could not be made is said, never 0
            n = len(nc.uncounted)
            self._empty_line((f"The failing layers of {n} design{'s' if n != 1 else ''} could not be counted, so "
                              f"{'it is' if n == 1 else 'they are'} not shown.", "muted"))
        timed = any(str(sk.get("reason")) == "time" for sk in nc.skipped if isinstance(sk, dict))
        budget_only = bool(nc.skipped) and all(
            str(sk.get("reason")) in ("time", "memory", "not_applied", "run_time", "base_only")
            for sk in nc.skipped if isinstance(sk, dict))
        held = getattr(nc, "dropped", None) or getattr(nc, "uncounted", None)     # (1.9: uncounted ones too)
        if (run_reasons or held) and budget_only and timed:
            self.empty.set("warn", "", title="No redesign within the time limit")
        elif (run_reasons or held) and not shown:
            self.empty.set("warn", "", title="No redesign prints at this size")
        elif shown:
            for r in shown[:3]:
                txt = P.fix_layers((getattr(r, "detail", None) or {}).get("plain") or r.code)
                if txt.lower().startswith("at this size") and where.startswith("At"):
                    txt = where + txt[len("at this size"):]           # "At 500 µm tall the scalloped edge …"
                else:
                    txt = f"{where}: {txt}"
                txt = new_sentences(txt, said)                       # v1.1 fix round (F2): not said twice
                for para in P.split_para(txt) if txt else []:
                    self._empty_line(para)
                where = "Also"
            if not (budget_only and timed and run_reasons):
                self.empty.set("warn", "", title="No better redesign at this size")
        else:
            self._empty_line(f"{where} the design already prints as it is — there is nothing to redesign.")
            self.empty.set("ok", "", title="Nothing to redesign")
        if getattr(nc, "unchecked", "") or getattr(nc, "defects_only", False):   # v1.8 (E5b, E5c): a defect, said
            self.empty.set("fail", "", title="No design could be checked (a defect of the program)")
        # v1.1 fix round 2 (F4, check 1c): the height the reason NAMES ("a larger size (about 590 µm tall)") is the
        # Try button's — Benchy at 300 / preserve named 590 µm and had no button; else a DETAIL height as before
        self._try_h = None
        tgt = (prm.get("target_height_mm") or 0.0) * 1000.0
        named = [h for h in [nc.size_um] + [named_height(t) for t in run_reasons + list(nc.suggestions)]
                 if h is not None and h > tgt + 1]
        if named:
            self._try_h = float(named[0])
        for r in details if self._try_h is None else ():
            d = getattr(r, "detail", None) or {}
            # (v1.1 A6) may list every printable height (`heights_mm`); the smallest above the envelope wins
            cands = [d.get("height_for_min_mm")] + list(d.get("heights_mm") or [])
            hs = sorted(float(h) * 1000.0 for h in cands if h)
            hs = [h for h in hs if h > tgt + 1]
            if hs:
                self._try_h = hs[0]
                break
        # v1.3 (a suggested height that had failed was offered again): the yellow box shows a height as tested or
        # as an estimate — never an untested height as if it would print; a height tested and failing is not offered
        t = self.tested_at(self._try_h) if self._try_h is not None else None
        self._try_tested = t
        self.empty_try.setVisible(self._try_h is not None and t is not False)
        self.empty_est.setVisible(self._try_h is not None)
        if self._try_h is not None:
            h = f"{self._try_h:,.0f} µm tall"
            if t is None:
                self.empty_est.setText(f"About {h} may print: estimate — not tested")
                self.empty_try.setText("Test it")
                self.empty_try.setToolTip(f"Runs the optimizer at {h} — the height becomes tested either way.")
            elif t:
                self.empty_est.setText(f"{h}: tested — a design prints there")
                self.empty_try.setText("Use this size")
                self.empty_try.setToolTip(f"Runs the optimizer at {h} with the full time budget.")
            else:
                self.empty_est.setText(f"{h}: tested — it fails there too")
        self.empty_find.setVisible(True)
        # v1.1 fix round 2 (F4): a chain stopped for time → Run it without the time limit, here too
        from ..optimize.worker import accepts_chain_budget
        offer = timed and accepts_chain_budget()
        self.empty_unlimited.setVisible(offer)
        if offer:
            self._empty_line((UNLIMITED_NOTE, "muted"))
        self.empty_why.set_rationale(P.Rationale(heading="", bullets=list(self._empty_rest)))
        self.empty_why.setVisible(bool(self._empty_rest))
        self.empty.show()
        if hasattr(self, "scroll"):
            self._scroll_top()                          # v1.6 (G10): the outcome, at the top, is in view

    def _empty_line(self, args) -> None:
        """One reason on the no-candidate banner: its first line (≤ 100 characters) shown, the rest to the Why."""
        text, role = (args if isinstance(args, tuple) else (args, None))
        head, rest = split_line(text)
        self.empty_lines.addWidget(WrapLabel(head, role) if role else WrapLabel(head))
        if rest:
            self._empty_rest.append(rest)

    def _try_height(self) -> None:
        if self._try_h is None:
            return
        self.set_envelope_height(self._try_h)
        self._update_run()
        self.empty.hide()
        self.start()

    def set_envelope_height(self, h_um: float) -> None:
        """Put a height into the envelope in its own mode: the height field, the box's Z, or the scale that gives it."""
        mode = self.env_mode.current()
        if mode == "box":
            self.box_z.setValue(round(float(h_um), 1))
        elif mode == "scale" and self._extents():
            self.scale.setValue(float(h_um) / 1000.0 / self._extents()[2])
        else:
            self.height.setValue(round(float(h_um), 1))
        self._env_edited()

    # ------------------------------------------------------------------ v1.3: tested heights
    def _tested_key(self, prm: Optional[dict]) -> tuple:
        """Heights tested for the same design, profile, intent, removal and envelope shape (its height aside)."""
        prm = dict(prm or {})
        rest = {k: v for k, v in prm.items() if v is not None and k not in (
            "target_height_mm", "chain_budget_s", "probe", "probe_height_um", "other_outcome", "scale",
            "infill")}                                  # v1.4: the infill never decides whether a height prints
        if rest.get("box_mm") is not None:
            rest["box_mm"] = tuple(list(rest["box_mm"])[:2])         # (its Z is the height)
        prof = getattr(self, "_run_prof", None) or self.profile()[1]
        return (repr(getattr(self.ps, "key", None)), profile_values(prof),
                tuple(sorted((k, str(v)) for k, v in rest.items())))

    def _note_tested(self, prm: Optional[dict], ok: bool) -> None:
        h = (prm or {}).get("probe_height_um") or ((prm or {}).get("target_height_mm") or 0.0) * 1000.0
        if not h:
            return
        rec = self._tested.setdefault(self._tested_key(prm), {})
        rec[round(float(h), 1)] = bool(ok) or bool(rec.get(round(float(h), 1)))

    def tested_at(self, h_um: Optional[float]) -> Optional[bool]:
        """True / False when this height was tested with the envelope on screen (a run, or Find a size): a design
        printed there or none did; None when it was never tested."""
        if h_um is None:
            return None
        rec = self._tested.get(self._tested_key(self.params()), {})
        lu = float(getattr(self.profile()[1], "layer_height_um", 2.0) or 2.0)
        hits = [ok for h, ok in rec.items() if abs(h - float(h_um)) <= 0.5 * lu]
        if not hits:
            return None
        return any(hits)

    # ------------------------------------------------------------------ v1.3: Find a size
    def _make_find_panel(self) -> QWidget:
        """The Find-a-size panel: its progress bar with Stop, the table (height → result), the pick and *Use this
        size*.  Hidden until a search starts."""
        box = QFrame()
        box.setProperty("role", "callout")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)
        lay.addWidget(overline("Find a size"))
        self.find_note = label("", "caption")
        self.find_note.setToolTip(FIND_TIP)
        lay.addWidget(self.find_note)
        self._find_feed = ProgressFeed()
        self.find_bar = ProgressBar(stoppable=True)
        self.find_bar.stopRequested.connect(self.stop_find_size)
        lay.addWidget(self.find_bar)
        self.find_table = QTableWidget(0, 2)
        self.find_table.setHorizontalHeaderLabels(["Height", "Result"])
        self.find_table.verticalHeader().setVisible(False)
        self.find_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.find_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.find_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.find_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.find_table.setMinimumHeight(120)
        self.find_table.setToolTip("Every height tried — only these are tested; hover a row for what failed there.")
        lay.addWidget(self.find_table)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.find_pick = StatusLine("info", "", small=True)
        row.addWidget(self.find_pick, 1)
        self.find_use = Button("Use this size", "primary", icon_name="circle-check",
                               tooltip="Puts the picked height into the envelope and runs the optimizer there with the "
                                       "full time budget.")
        self.find_use.clicked.connect(self.use_found_size)
        self.find_use.hide()
        row.addWidget(self.find_use, 0)
        self.find_show = Button("Show closest", "secondary", icon_name="eye",
                                tooltip="The closest attempt, read-only — not printable, never used or exported.")
        self.find_show.clicked.connect(self._show_find_closest)
        self.find_show.hide()
        row.addWidget(self.find_show, 0)
        lay.addLayout(row)
        self.find_panel = box
        box.hide()
        return box

    def start_find_size(self) -> None:
        """*Find a size* (module `optimize.find_size`): real optimizer runs over a ladder of heights inside the
        envelope, one at a time in the worker, each with a short chain budget; then a bisection at the fail / pass
        boundary.  Offers only a height that gave a printable design."""
        from ..optimize import find_size as FS
        from ..optimize.candidates import PROBE_CHAIN_BUDGET_S
        if self.ps is None or (self.job is not None and self.job.running):
            return
        prof = self.profile()[1]
        ex = self._extents()
        if prof is None or ex is None:
            self._update_run()
            return
        req = self.request()
        lu = float(prof.layer_height_um)
        # v1.5 (S1): the asked height × 0.1 / 0.5 / 1 / 1.5 / 2 (a box: 10 % of its height up to it), nearest first
        asked, heights = FS.size_heights(ex, req, lu)
        if not asked or not heights:
            return
        search = FS.SizeSearch(asked, heights=heights, layer_um=lu)
        # 1.9 (B3): before it runs, its typical and its worst-case time (`find_size.search_time`), asked once
        times = FS.search_time(search, contours_per_layer=self._find_contours_per_layer())
        if not self._confirm_find(times):
            return
        prm = self.params()
        mesh = getattr(self.model, "mesh", None)
        from pathlib import Path as _P
        self._find = {"times": times, "search": search, "req": req, "prm": prm, "prof": prof, "extents": ex,
                      "asked": asked,
                      "source": mesh if mesh is not None else self.ps.result, "budget": PROBE_CHAIN_BUDGET_S,
                      "stem": _P(getattr(self.model, "disp", "") or "").stem or getattr(self.ps.plan, "name", "") or None,
                      "closest": None, "closest_h": None, "active": True, "stop": False, "t0": time.monotonic(),
                      "h": None, "key": self._find_key(), "shape_ref": None, "capped": False}
        self._run_prof = prof
        self.pages.setCurrentIndex(0)
        self.empty.hide()
        self.error.hide()
        self.cmp_warn.hide()
        self.find_panel.show()
        self.find_use.hide()
        self.find_show.hide()
        self.find_pick.set("info", "")
        self.find_pick.hide()                           # v1.4: no lone icon while nothing is picked yet
        self.find_table.setRowCount(0)
        # v1.4 (R25): one time figure in view — the per-redesign budget is the tooltip; the bar shows the time so far
        self.find_note.setText(f"Up to {search.planned()} heights from {search.heights[0]:,.0f} to "
                               f"{search.heights[-1]:,.0f} µm")
        self.find_note.setToolTip(f"{FIND_TIP} Each redesign of a run stops after {PROBE_CHAIN_BUDGET_S:.0f} s.")
        self._find_feed = ProgressFeed()
        self.find_bar.follow(self._find_feed, "Finding a size")
        self.find_bar.stop.setEnabled(True)
        self.run.setEnabled(False)
        self._set_running(True)
        self.runChanged.emit(True)
        self.reveal(self.find_panel)                    # v1.4 (R02): the bar and Stop in view as it starts
        self._find_next()

    def _find_contours_per_layer(self) -> Optional[float]:
        """1.9 (B3): the contours per layer of the slice on screen (its work counts: the same on every computer) — how
        much each layer of this model costs, for the typical time; None when the slice has no counts."""
        res = getattr(self.ps, "result", None)
        w = getattr(res, "work", None)
        plan = getattr(res, "plan", None) or getattr(self.ps, "plan", None)
        try:
            n = len(plan.layers)
            c = int(getattr(w, "contours_classified", 0) or 0)
        except Exception:
            return None
        return (c / n) if (n > 0 and c > 0) else None

    def find_time(self) -> Optional[dict]:
        """1.9 (B3): Find a size's time for the envelope on screen, before it runs (`find_size.search_time`), or None
        when the envelope cannot be read."""
        from ..optimize import find_size as FS
        prof = self.profile()[1]
        ex = self._extents()
        if self.ps is None or prof is None or ex is None:
            return None
        lu = float(prof.layer_height_um)
        asked, heights = FS.size_heights(ex, self.request(), lu)
        if not asked or not heights:
            return None
        return FS.search_time(FS.SizeSearch(asked, heights=heights, layer_um=lu),
                              contours_per_layer=self._find_contours_per_layer())

    def _confirm_find(self, times: dict) -> bool:
        """1.9 (B3): ask before Find a size runs, with its typical and worst-case time (`find_size.time_question`);
        True = run.  The question goes through the window's question (Dialogs.ask); any answer but Cancel runs it, so
        a sheet without a window (on its own) or a window whose dialogs have no question (a test's stub, which answers
        its default) runs at once — the pattern that keeps the tests non-modal."""
        ask = self._ask
        if not callable(ask):
            return True
        from ..optimize import find_size as FS
        title, text = FS.time_question(times)
        return ask(title, text, [("find", "Find a size"), ("cancel", "Cancel")]) != "cancel"

    def _find_next(self) -> None:
        f = self._find
        if f is None:
            return
        h = None if f.get("stop") else f["search"].next_height()
        if h is None:
            self._find_done()
            return
        from ..optimize import find_size as FS
        from ..optimize import worker as Wk
        f["h"] = h
        req = FS.request_at(f["req"], h, f["extents"])
        prm = dict(f["prm"])
        prm.update({k: None for k in ("box_mm", "target_height_mm", "max_width_mm")})
        prm.pop("separate_z", None)
        prm.pop("infill", None)                         # v1.4: a size is found for the shape, not its infill
        prm.update(FS.optimize_kwargs(req, f["extents"]))
        run_prm = run_params(prm)
        run_prm.update(probe=True, probe_height_um=float(h), chain_budget_s=f["budget"])
        f["run_prm"] = dict(prm, probe_height_um=float(h))
        f["capped"] = False
        # v1.5 (S1): the probe runs find_size.optimize (the optimizer + the outline match); the optimizer replaced in
        # this process (a test's stand-in) keeps the run in this process, as for a plain run
        _target, why = Wk.resolve_target(Wk.MODULE)
        self.job = Wk.start(FS.ProbeSource(f["source"], f.get("shape_ref")), f["prof"], run_prm, f["stem"],
                            label=f"find a size {h:,.0f} µm", adapter=progress_adapter, module=FS.PROBE_MODULE,
                            force_in_process=why if _target is None else "",
                            test_hook=getattr(self, "_test_hook", ""))
        self._timer.start()

    def _finish_probe(self, job: Any) -> None:
        """One height came back: its row into the search and the table, the closest attempt kept, then the next."""
        from ..optimize import find_size as FS
        f = self._find
        if self.job is job:
            self.job = None
        self.last_job = job
        if f is None:
            return
        h = float(f["h"])
        if job.status == "done" and isinstance(job.result, dict) and job.result.get("probe"):
            row = dict(job.result["probe"])
            row["height_um"] = h
            ref = row.pop("shape_ref", None)            # v1.5 (S1): made once, used by every later height
            if ref is not None and f.get("shape_ref") is None:
                f["shape_ref"] = ref
            cl = job.result.get("closest")
            if cl is not None and not row.get("ok"):
                n = int(getattr(getattr(cl, "metrics", None), "fail_layers", 0) or 0)
                best = f.get("closest")
                nb = int(getattr(getattr(best, "metrics", None), "fail_layers", 0) or 0) if best is not None else None
                if best is None or n < nb or (n == nb and abs(h - f["asked"]) < abs(f["closest_h"] - f["asked"])):
                    f["closest"], f["closest_h"] = cl, h
            self._note_tested(f["run_prm"], bool(row.get("ok")))
        elif job.status == "cancelled" and f.get("capped") and not f.get("stop"):
            row = FS.unsettled_row(h, self._try_cap_s())   # v1.5 (S1): ended at the cap — tried, not settled
            f["capped"] = False
        elif job.status == "cancelled" or f.get("stop"):
            row = FS.stopped_row(h)
            f["stop"] = True
        else:                                           # the worker crashed: this height is not known
            row = FS.stopped_row(h)
            row.update(text="Run stopped unexpectedly", tip=f"{h:,.0f} µm: {getattr(job, 'error', '') or 'the run ended'}"
                                                            " — not tested.")
        f["search"].add(row)
        self._fill_find_table()
        if f.get("stop"):
            f["search"].stop()
            self._find_done()
            return
        self._find_next()

    def stop_find_size(self) -> None:
        """*Stop*: the running height's process ends (terminate, then kill within 2 s); what was tested stays."""
        f = self._find
        if f is None or not f.get("active"):
            return
        f["stop"] = True
        self.find_bar.stop.setEnabled(False)
        if self.job is not None and self.job.running:
            self.job.cancel()
        else:
            self._find_done()

    def _fill_find_table(self) -> None:
        f = self._find
        if f is None:
            return
        s = f["search"]
        pick = s.pick()
        self.find_table.setRowCount(len(s.rows))
        for i, r in enumerate(s.rows):
            mark = " · pick" if (pick is not None and r is pick) else ""
            a = QTableWidgetItem(f"{r['height_um']:,.0f} µm{mark}")
            b = QTableWidgetItem(str(r.get("text") or ""))
            for it in (a, b):
                it.setToolTip(str(r.get("tip") or ""))
                if mark:
                    fnt = it.font()
                    fnt.setBold(True)
                    it.setFont(fnt)
            self.find_table.setItem(i, 0, a)
            self.find_table.setItem(i, 1, b)
        self.find_table.resizeRowsToContents()
        # every row in view, no inner scroll (at most LADDER_N + BISECT_MAX = 8 rows; 2026-11-07: the Eiffel's 354 µm
        # pick sat below the fold of a 120 px table)
        t = self.find_table
        h = (t.horizontalHeader().height() + sum(t.rowHeight(i) for i in range(t.rowCount())) + 2 * t.frameWidth() + 2)
        t.setMinimumHeight(max(120, h))
        t.setMaximumHeight(max(120, h))

    def _find_done(self) -> None:
        """The search ended (all heights, or Stop): the pick and *Use this size* — or, when nothing printed, the
        closest attempt read-only under the large warning."""
        f = self._find
        if f is None:
            return
        f["active"] = False
        self._timer.stop()
        self.find_bar.finish()
        self._set_running(False)
        self._update_run()
        s = f["search"]
        f["seconds"] = time.monotonic() - f["t0"]
        sev, line = self._show_find_result(f)
        if s.pick() is None and s.failed_rows():
            self.show_closest(f.get("closest"), s)
        self._remember_find(f)                          # v1.5 (S2): shown again when this model is reopened
        if self.pages.currentIndex() == 0:
            self.reveal(self.find_use if self.find_use.isVisibleTo(self) else self.find_pick)
        self.runChanged.emit(False)
        self.runFinished.emit(sev, line)

    def _show_find_result(self, f: dict, *, earlier: bool = False) -> tuple[str, str]:
        """The panel for a finished search: the table, the pick (and *Use this size*) or why none, the caption with
        the time it took — (severity, one line for the window).  ``earlier``: a search shown again (S2)."""
        s = f["search"]
        self.find_panel.show()
        self._fill_find_table()
        pick = s.pick()
        self.find_pick.show()
        if pick is not None:
            kept = (pick.get("shape") or {}).get("kept")
            how = f", shape kept {FS_pct(kept)}" if kept is not None else ""
            # v1.6: the pick prefers the pass that prints least outside the model (Find a size's `pick`) — the
            # line says which reason chose it, and a pass past a warning limit is shown as a warning
            why = (f"closest to the {f['asked']:,.0f} µm asked" if s.pick_is_nearest() else
                   "prints least outside your model (est.)")
            warn = str(pick.get("warn") or "")
            self.find_pick.set("warn" if warn else "ok",
                               A_esc(f"Printable at {pick['height_um']:,.0f} µm{how} — {why}"))
            self.find_pick.setToolTip(str(pick.get("tip") or ""))         # (the row's tip names the warning)
            self.find_use.show()
            self.find_use.setEnabled(True)
            self.find_show.hide()
            sev, line = "ok", f"Find a size: printable at {pick['height_um']:,.0f} µm."
        else:
            stopped = s.stopped and not s.failed_rows()
            self.find_pick.set("warn" if stopped else "fail",
                               "Stopped — no height tested yet" if stopped else
                               "No height tried prints and keeps the shape")
            self.find_pick.setToolTip("")
            self.find_use.hide()
            self.find_show.setVisible(bool(s.failed_rows()) and earlier)
            sev, line = "warn", "Find a size: no height tried prints and keeps the shape."
        # v1.4 (R25): the caption says how long the search took (the one time figure); R02: the result in view
        n = len(s.rows)
        self.find_note.setText(f"{n} height{'s' if n != 1 else ''} tried in {J.fmt_duration(f.get('seconds'))}"
                               + (" · earlier this session" if earlier else ""))
        self.find_note.setToolTip(FIND_TIP)
        return sev, line

    # ------------------------------------------------------------------ v1.5 (S2): a clean start per model
    def _find_key(self, ps: Any = None, model: Any = None) -> tuple:
        """What a search belongs to: the model (its hash; else the slice's key), the preset and its values."""
        ps = self.ps if ps is None else ps
        model = self.model if model is None else model
        sha = getattr(model, "sha", None) or repr(getattr(ps, "key", None))
        nozzle, prof = self.profile()
        return (str(sha), str(nozzle), profile_values(prof))

    def _try_cap_s(self) -> float:
        from ..optimize import find_size as FS
        return float(FS.TRY_CAP_S)

    def _window_model_changed(self, f: dict) -> bool:
        """The window opened another file while the search runs (its model is no longer the searched one, nor a
        design made from it)."""
        try:
            w = self.window()
        except RuntimeError:
            return False
        m = getattr(w, "model", None) if w is not None and w is not self else None
        if m is None or not hasattr(m, "sha"):
            return False
        shas = {str(getattr(m, "sha", "")), str(getattr(getattr(m, "origin", None), "sha", ""))}
        return str((f.get("key") or ("",))[0]) not in shas

    def reset_find(self) -> None:
        """v1.5 (S2): *Find a size* starts clean — a running search stops (its process ends), and the table, the
        pick, *Use this size*, *Show closest* with the closest attempt and its warning, and the caption are cleared;
        the model the search held is let go; the settings page comes back."""
        f = self._find
        if f is None:
            return
        running = bool(f.get("active"))
        f["stop"] = True
        f["active"] = False
        if running:
            job = self.job
            if job is not None and job.running:
                job.cancel()                           # (its process ends on its own; its result is never read)
            self.job = None
            self._timer.stop()
            self.find_bar.finish()
            self._set_running(False)
        self._find = None
        self.find_table.setRowCount(0)
        self.find_table.setMinimumHeight(120)
        self.find_table.setMaximumHeight(16777215)
        self.find_pick.set("info", "")
        self.find_pick.setToolTip("")
        self.find_pick.hide()
        self.find_use.hide()
        self.find_show.hide()
        self.find_note.setText("")
        self.find_panel.hide()
        if self.closest_pane is not None:              # the closest attempt and its warning were the search's
            for pane in self.panes + list(getattr(self, "missing_panes", [])):
                pane.hide()
                pane.deleteLater()
            self.panes, self.missing_panes = [], []
            clear_layout(self.grid)
            self.closest_pane = None
            self.summary.setText("")
            self._fill_use_footer()
        self.cmp_warn.hide()
        self.pages.setCurrentIndex(0)
        self._update_run()
        if running:
            self.runChanged.emit(False)

    def _remember_find(self, f: dict) -> None:
        """Keep a finished search for its model and preset (the newest `FIND_MEMO_MAX`), without the model itself."""
        if f.get("key") is None:
            return
        keep = {k: v for k, v in f.items() if k not in ("source", "shape_ref")}
        keep["active"] = False
        self._find_memo.pop(f["key"], None)
        self._find_memo[f["key"]] = keep
        while len(self._find_memo) > FIND_MEMO_MAX:
            self._find_memo.pop(next(iter(self._find_memo)))

    def _restore_find(self) -> None:
        """The search finished earlier this session on this model and preset, for the envelope on screen: its table,
        pick and *Use this size* again (said so in the caption)."""
        if self.ps is None:
            return
        old = self._find_memo.get(self._find_key())
        if old is None or old.get("req") != self.request():
            return
        mesh = getattr(self.model, "mesh", None)
        f = dict(old, source=mesh if mesh is not None else self.ps.result, shape_ref=None, active=False, stop=False)
        self._find = f
        self._show_find_result(f, earlier=True)

    def _show_find_closest(self) -> None:
        """*Show closest*: the compare page with the closest attempt (made again when the page no longer holds it)."""
        f = self._find
        if f is not None and self.closest_pane is None and f["search"].failed_rows():
            self.show_closest(f.get("closest"), f["search"])
            return
        self.pages.setCurrentIndex(1)

    def _scroll_top(self) -> None:
        bar = self.scroll.verticalScrollBar()
        bar.setValue(0)
        QTimer.singleShot(0, lambda: bar.setValue(0))

    def reveal(self, w: QWidget) -> None:
        """v1.4 (R02): scroll the sheet so `w` is in view (now and once the layout has settled)."""
        def go() -> None:
            try:
                if w.isVisibleTo(self):
                    self.scroll.ensureWidgetVisible(w, 0, 24)
            except RuntimeError:
                pass
        go()
        QTimer.singleShot(0, go)
        QTimer.singleShot(60, go)

    def use_found_size(self) -> None:
        """*Use this size*: the pick into the envelope (its own mode), then a full run there (the full budget)."""
        f = self._find
        if f is not None and f.get("key") is not None and f["key"] != self._find_key():
            self.reset_find()                          # v1.5 (S2): never another model's or preset's pick
            return
        pick = f["search"].pick() if f is not None else None
        if pick is None:
            return
        self.set_envelope_height(float(pick["height_um"]))
        self.pages.setCurrentIndex(0)
        self.start()

    def show_closest(self, cand: Any, search: Any) -> None:
        """Nothing printed at any height tried: the closest attempt — the redesign with the fewest
        failing layers — READ-ONLY on the compare page, marked not printable, its failing layers marked in the view,
        with no *Use* and no *Export*; above it a large warning naming the likely cause."""
        l1, l2 = search.warning_lines()
        full1 = l1
        if len(l1) > 100:                              # v1.3: one line — the feature's size to the tooltip
            l1 = re.sub(r"\s*\([^()]*\)(?=\.?$)", "", l1)
        self.cmp_warn_cause.setText(l1)
        self.cmp_warn_cause.setToolTip(full1 if l1 != full1 else "")
        self.cmp_warn_advice.setText(l2)
        c = search.cause()
        tip = (f"The feature that failed at the most heights ({c['heights']} of {c['of']}), named at "
               f"{c['height_um']:,.0f} µm; numbered from the bottom." if c else "")
        self.cmp_warn.setToolTip(tip)
        self.cmp_warn.show()
        for pane in self.panes + list(getattr(self, "missing_panes", [])):
            pane.hide()
            pane.deleteLater()
        self.panes, self.missing_panes = [], []
        self.candidates = []                            # (nothing on this page can be used)
        self._cand_key = None
        clear_layout(self.grid)
        self.closest_pane = None
        gl = self._gl()
        h = float((self._find or {}).get("closest_h") or 0.0)
        if cand is not None:
            meta = (getattr(cand.stack, "meta", None) or {}).get("closest_attempt") or {}
            layers = list(meta.get("fail_layers") or [])
            prof = (self._find or {}).get("prof") or self.profile()[1]
            md = md_plain = None
            if getattr(cand, "mesh", None) is not None or self.bg is None:   # (else meshed in the background below)
                try:
                    md, md_plain = closest_views(cand, layers, prof, self.theme)
                except Exception:
                    log.exception("closest attempt view")
            title = f"Closest attempt · {h:,.0f} µm" if h else "Closest attempt"
            pane = CandidatePane(title, candidate=cand, md=md, md_plain=md_plain, theme=self.theme, gl=gl,
                                 read_only=True)
            pane.title.setToolTip(f"{getattr(cand, 'name', '')}: {len(layers):,} failing layers — not printable")
            self.closest_pane = pane
            self.panes.append(pane)
            self.grid.addWidget(pane, 0, 0, Qt.AlignmentFlag.AlignTop)
            if md is None and self.bg is not None:

                def done(views, pane=pane) -> None:
                    try:
                        pane.md_heat, pane.md_plain = views
                        pane._show(views[0])
                    except RuntimeError:                  # the pane was rebuilt meanwhile
                        pass
                self.bg.submit("closest_view", closest_views, cand, layers, prof, self.theme, on_done=done)
        n = len(search.rows)
        self.size_row.hide()                            # v1.5 (S3): the sizes belong to a run, not to the search
        self.summary.setText(f"Find a size · {n} height{'s' if n != 1 else ''} tried · none printable")
        self.summary.setToolTip(getattr(self, "_run_note", "") or "")
        self.find_show.show()
        self.infill_note.hide()
        self._fill_use_footer()                         # (a read-only attempt: no Use — the footer hides)
        self.pages.setCurrentIndex(1)
        self._place()
        self._scroll_top()

    # ------------------------------------------------------------------ v1.5 (S3): sizes for any model
    def _make_size_row(self) -> QWidget:
        """The compare page's size row: *True to scale* (the size asked, its designs),
        two sizes between (an even spread; set by a scale or a footprint) and *Design-optimized* (the smallest
        footprint at which the whole geometry prints as designed).  Each size's designs are made only when asked."""
        box = QFrame()
        box.setProperty("role", "callout")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)
        lay.addWidget(overline("Size"))
        self.size_pick = SegmentedControl([(k, SIZE_LABELS[k], None, SIZE_TIPS[k]) for k in ("true", "mid1", "mid2",
                                                                                            "design")],
                                          current="true", stretch=True)
        self.size_pick.changed.connect(self._size_picked)
        lay.addWidget(self.size_pick)
        row = QHBoxLayout()
        row.setSpacing(10)
        self.size_line = must_read(label("", "caption"))      # v1.6 (G12): the size you pick
        row.addWidget(self.size_line, 1)
        self.size_make = Button("Make designs", "primary", icon_name="play",
                                tooltip="Runs the optimizer at this size — its designs appear here; the size asked "
                                        "keeps its own.")
        self.size_make.clicked.connect(self._size_make)
        self.size_make.hide()
        row.addWidget(self.size_make, 0)
        lay.addLayout(row)
        self.size_edit = QWidget()
        el = QHBoxLayout(self.size_edit)
        el.setContentsMargins(0, 0, 0, 0)
        el.setSpacing(16)
        self.size_scale = NumberField(minimum=0.001, maximum=1.0e4, step=0.1, decimals=3, unit="×")
        self.size_fp = NumberField(minimum=1.0, maximum=1.0e7, step=100.0, decimals=0, unit="µm")
        el.addWidget(ParamRow("opt_size_scale", "Scale", self.size_scale, field_w=120,
                              help_text="× the size asked (its X and Y; the height too unless it is scaled "
                                        "separately)."))
        el.addWidget(ParamRow("opt_size_fp", "Footprint", self.size_fp, field_w=130,
                              help_text="The widest side of the part at this size, in µm."))
        el.addStretch(1)
        self.size_scale.valueEdited.connect(lambda _v: self._size_edited("scale"))
        self.size_fp.valueEdited.connect(lambda _v: self._size_edited("fp"))
        self.size_edit.hide()
        lay.addWidget(self.size_edit)
        self.size_msg = StatusLine("info", "", small=True)
        self.size_msg.hide()
        lay.addWidget(self.size_msg)
        self.size_bar = ProgressBar(stoppable=True)
        self.size_bar.stopRequested.connect(self._size_stop)
        lay.addWidget(self.size_bar)
        box.hide()
        self.size_row = box
        return box

    def _size_lu(self) -> float:
        prof = getattr(self, "_run_prof", None) or self.profile()[1]
        return float(getattr(prof, "layer_height_um", 2.0) or 2.0)

    def _sizes_begin(self, res: Any) -> None:
        """A run at the size asked finished: its designs are *True to scale*; the Design-optimized size is searched in
        the background (`find_size.designed_size`) and the two sizes between follow from it."""
        from ..optimize import find_size as FS
        ex = self._extents()
        prm = dict(getattr(self, "_run_prm", None) or self.params())
        if ex is None or self.ps is None:
            self._sizes_clear()
            return
        lu = self._size_lu()
        try:
            f0, _fz = FS.run_factors(ex, prm, lu)
        except Exception:
            log.exception("sizes: the run's factor")
            self._sizes_clear()
            return
        sz = {"key": self.ps.key, "base_prm": prm, "extents": list(ex), "f": {"true": f0, "mid1": None, "mid2": None,
                                                                             "design": None},
              "results": {"true": res}, "search": None, "why": "", "edited": set(), "current": "true",
              "searching": True}
        self._sizes = sz
        self.size_pick.set_current("true")
        self._size_labels()
        self._size_info("true")
        self.size_row.show()
        self.empty_sizes.setVisible(isinstance(res, NoCandidate) or not res)
        mesh = getattr(self.model, "mesh", None)
        prof = getattr(self, "_run_prof", None) or self.profile()[1]
        if mesh is None:
            sz["searching"] = False
            sz["why"] = "No mesh to measure (a generated design)."
            self._size_labels()
            return

        def done(out, sz=sz) -> None:
            if self._sizes is sz:
                self._sizes_found(out)

        def failed(exc, sz=sz) -> None:
            if self._sizes is sz:
                log.warning("sizes: the design-optimized search failed: %s", exc)
                self._sizes_found({"why": f"The search failed ({exc.__class__.__name__})."})
        if self.bg is None:
            try:
                done(FS.designed_size(mesh, prof, base_prm=prm, layer_um=lu))
            except Exception as exc:
                failed(exc)
        else:
            self.bg.submit("sizes", FS.designed_size, mesh, prof, base_prm=prm, layer_um=lu, on_done=done,
                           on_error=failed)

    def _sizes_found(self, out: dict) -> None:
        """The Design-optimized search came back: its factor, the two between (unless the user set them)."""
        sz = self._sizes
        if sz is None:
            return
        sz["searching"] = False
        sz["search"] = out
        sz["why"] = str(out.get("why") or "")
        if out.get("extents"):
            sz["extents"] = list(out["extents"])
        if out.get("f_true"):
            sz["f"]["true"] = float(out["f_true"])
        if out.get("f_design"):
            sz["f"]["design"] = float(out["f_design"])
            mids = out.get("mids") or (None, None)
            for k, v in zip(("mid1", "mid2"), mids):
                if k not in sz["edited"] and v is not None:
                    sz["f"][k] = float(v)
        self._size_labels()
        self._size_info(sz.get("current", "true"))

    def _sizes_clear(self) -> None:
        self._sizes = None
        self._run_size = None
        if hasattr(self, "size_row"):
            self.size_row.hide()
            self.size_bar.finish()
            self.empty_sizes.hide()

    def _size_times(self, key: str) -> str:
        """"×1.94" — the size as a factor of the size asked."""
        sz = self._sizes
        f = (sz or {}).get("f", {}).get(key) if sz else None
        f0 = (sz or {}).get("f", {}).get("true") if sz else None
        if not f or not f0:
            return "×1" if key == "true" else "this size"
        return f"×{f / f0:.3g}"

    def _size_dims(self, key: str) -> tuple[Optional[float], Optional[float], Optional[float]]:
        """(X, Y, height) mm of a size."""
        from ..optimize import find_size as FS
        sz = self._sizes
        f = sz["f"].get(key) if sz else None
        if not f:
            return None, None, None
        ex = sz["extents"]
        if FS.separate_height(sz["base_prm"]):
            _f0, fz = FS.run_factors(ex, sz["base_prm"], self._size_lu())
            h = ex[2] * fz
        else:
            h = ex[2] * f
        return ex[0] * f, ex[1] * f, h

    def _size_labels(self) -> None:
        """The segments' words and tooltips, and which can be picked yet."""
        sz = self._sizes
        if sz is None:
            return
        same = bool((sz.get("search") or {}).get("same"))
        for k in ("mid1", "mid2"):
            b = self.size_pick.button(k)
            b.setText(self._size_times(k) if sz["f"].get(k) else SIZE_LABELS[k])
        rep = (sz.get("search") or {}).get("report")
        d = self.size_pick.button("design")
        if sz["f"].get("design") and rep is not None:
            x, y, _h = self._size_dims("design")
            d.setToolTip(f"{self._size_times('design')} · {_mm(x)} × {_mm(y)} — every bar at least "
                         f"{rep.line_um:.0f} µm (one line) and every gap at least {rep.clearance_um:.0f} µm (the "
                         "clearance), est.; checked by a real slice when opened."
                         + (" The size asked already prints as designed." if same else ""))
        else:
            d.setToolTip(SIZE_TIPS["design"] + (f" {sz['why']}" if sz.get("why") else
                                                (" Finding it…" if sz.get("searching") else "")))
        # v1.6: the size asked already prints as designed — four buttons would be one choice ("×1",
        # "×1"): the row says so in one line instead
        self.size_pick.setVisible(not same)
        self._size_enable()

    def _size_enable(self) -> None:
        sz = getattr(self, "_sizes", None)
        if sz is None or not hasattr(self, "size_pick"):
            return
        busy = self.running()
        same = bool((sz.get("search") or {}).get("same"))
        for k in ("mid1", "mid2"):
            self.size_pick.button(k).setEnabled(not busy and bool(sz["f"].get(k)) and not same)
        self.size_pick.button("design").setEnabled(not busy and bool(sz["f"].get("design")))
        self.size_pick.button("true").setEnabled(not busy)

    def _size_prm(self, key: str) -> dict:
        """The run parameters of a size (`find_size.size_prm`: X / Y × its factor, the height with them unless it is
        scaled separately)."""
        from ..optimize import find_size as FS
        sz = self._sizes
        if key == "true" or sz is None:
            return dict(sz["base_prm"]) if sz else self.params()
        return FS.size_prm(sz["base_prm"], sz["extents"], float(sz["f"][key]), self._size_lu())

    def _size_info(self, key: str) -> None:
        """The caption under the segments: the size's footprint and height, in one line."""
        sz = self._sizes
        if sz is None:
            return
        x, y, h = self._size_dims(key)
        if bool((sz.get("search") or {}).get("same")):          # v1.6 (G1): one line, no segments
            # what "as designed" means here: every bar and gap is at least one line / the clearance wide — not that
            # the size has no failing layer (the Before column says that)
            self.size_line.setText("Every bar and gap is wide enough at this size — no other size to try (est.)")
            return
        if x is None:
            txt = "Finding the design-optimized size…" if sz.get("searching") else (sz.get("why") or "")
        else:
            dims = f"{_mm(x)} × {_mm(y)} · {_um_text(h * 1000.0)} tall"
            txt = {"true": f"{dims} · the size asked",
                   "design": f"{self._size_times('design')} · {dims} · as designed (est.)"}.get(
                key, f"{self._size_times(key)} of the size asked · {dims}")
        self.size_line.setText(txt)

    def _open_sizes(self, key: str = "true") -> None:
        """The size row from the no-redesign banner: the compare page at that size."""
        if self._sizes is None:
            return
        self.pages.setCurrentIndex(1)
        self.size_row.show()
        self.cmp_warn.hide()
        self.size_pick.set_current(key)
        self._show_size(key)

    def _size_picked(self, key: str) -> None:
        if self._sizes is not None:
            self._show_size(key)

    def _clear_panes(self) -> None:
        for pane in self.panes + list(getattr(self, "missing_panes", [])):
            pane.hide()
            pane.deleteLater()
        self.panes, self.missing_panes = [], []
        self.candidates = []
        self._cand_key = None
        clear_layout(self.grid)
        self.closest_pane = None
        self.infill_note.hide()
        self._fill_use_footer()

    def _show_size(self, key: str) -> None:
        """One size of the row: its designs when made; else what it takes to make them (*Make designs*, or for
        Design-optimized its check slice, started here)."""
        sz = self._sizes
        if sz is None:
            return
        sz["current"] = key
        self.size_pick.set_current(key)
        self._size_info(key)
        self.size_edit.setVisible(key in ("mid1", "mid2"))
        if key in ("mid1", "mid2"):
            self._size_fields(key)
        self.size_make.hide()
        self.size_msg.hide()
        res = sz["results"].get(key)
        prm = self._size_prm(key) if (key == "true" or sz["f"].get(key)) else None
        if key == "design" and isinstance(res, dict):
            chk = res.get("check") or {}
            if res.get("error"):
                self._clear_panes()
                self.size_msg.set("fail", A_esc(f"The check slice stopped: {res['error']}"[:100]))
                self.size_msg.show()
            else:
                from ..optimize import find_size as FS
                line = FS.check_line(chk, self._size_times("design"))
                cand = chk.get("candidate")
                if cand is not None:
                    self.show_candidates(Shown([cand]), key=self.ps.key if self.ps is not None else None,
                                         prm=res.get("prm"))
                else:
                    self._clear_panes()
                    self.size_make.show()
                self.size_msg.set("ok" if chk.get("as_designed") else "warn", A_esc(line))
                self.size_msg.show()
            self._size_done_layout()
            return
        if isinstance(res, (Shown, list)) and len(res):
            self.show_candidates(res, key=self.ps.key if self.ps is not None else None, prm=prm)
            self._size_done_layout()
            return
        self._clear_panes()
        if res is not None:                             # a run that gave nothing printable at this size
            self.size_msg.set("warn", "No redesign prints at this size" if key != "true" else
                              "No redesign prints at the size asked — pick another size above")
            self.size_msg.setToolTip(" ".join(str(t) for t in (getattr(res, "run_reasons", None) or [])[:2]))
            self.size_msg.show()
            if key != "true":
                self.size_make.show()
        elif key == "design":
            self._size_check()
            if sz["results"].get("design") is not None:  # (already done here: no background runner)
                return
        elif key in ("mid1", "mid2"):
            self.size_msg.set("info", "Not made yet — Make designs runs the optimizer at this size")
            self.size_msg.show()
            self.size_make.show()
        self.summary.setText(f"Size {self._size_times(key)}")
        self._size_done_layout()

    def _size_done_layout(self) -> None:
        self.size_row.show()
        self.pages.setCurrentIndex(1)
        self._refresh_use_footer()
        self._size_enable()
        if self.isVisible():
            self._place()

    def _size_fields(self, key: str) -> None:
        sz = self._sizes
        f, f0 = sz["f"].get(key), sz["f"].get("true")
        for fld in (self.size_scale, self.size_fp):
            fld.blockSignals(True)
        try:
            if f and f0:
                self.size_scale.setValue(round(f / f0, 3))
                self.size_fp.setValue(round(max(sz["extents"][0], sz["extents"][1]) * f * 1000.0))
        finally:
            for fld in (self.size_scale, self.size_fp):
                fld.blockSignals(False)

    def _size_edited(self, which: str) -> None:
        """A size between, set by its scale (× the size asked) or its footprint (the widest side, µm): the other
        field, the segment and the caption follow; its designs, if any, no longer match it and are let go."""
        sz = self._sizes
        key = (sz or {}).get("current")
        if sz is None or key not in ("mid1", "mid2"):
            return
        f0 = sz["f"].get("true")
        w = max(sz["extents"][0], sz["extents"][1])
        if which == "scale" and self.size_scale.value() and f0:
            f = float(self.size_scale.value()) * f0
        elif which == "fp" and self.size_fp.value() and w > 0:
            f = float(self.size_fp.value()) / 1000.0 / w
        else:
            return
        if f <= 0:
            return
        sz["f"][key] = f
        sz["edited"].add(key)
        sz["results"].pop(key, None)
        self._size_fields(key)
        self._size_labels()
        self._show_size(key)

    def _size_make(self) -> None:
        """*Make designs*: the optimizer at the size picked (its progress in the row)."""
        sz = self._sizes
        key = (sz or {}).get("current")
        if sz is None or key in (None, "true") or not sz["f"].get(key):
            return
        self.start(size=key)

    def _size_stop(self) -> None:
        if self._run_size:
            self.cancel_run()

    def _size_check(self) -> None:
        """*Design-optimized*: one real slice of the model as it is at that size (`find_size.designed_check`), in the
        background — it confirms the size and, when nothing fails, is the design offered there."""
        from ..optimize import find_size as FS
        sz = self._sizes
        mesh = getattr(self.model, "mesh", None)
        if sz is None or not sz["f"].get("design") or mesh is None or sz.get("checking"):
            return
        prm = self._size_prm("design")
        prof = getattr(self, "_run_prof", None) or self.profile()[1]
        from pathlib import Path as _P
        stem = _P(getattr(self.model, "disp", "") or "").stem or getattr(self.ps.plan, "name", "") or "design"
        sz["checking"] = True
        self.size_bar.busy(f"Checking the design at {self._size_times('design')}")

        def done(out, sz=sz, prm=prm) -> None:
            sz["checking"] = False
            sz["results"]["design"] = {"check": out, "prm": prm}
            if self._sizes is sz:
                self.size_bar.finish()
                if sz.get("current") == "design":
                    self._show_size("design")

        def failed(exc, sz=sz, prm=prm) -> None:
            sz["checking"] = False
            sz["results"]["design"] = {"error": f"{exc.__class__.__name__}: {exc}", "prm": prm}
            if self._sizes is sz:
                self.size_bar.finish()
                if sz.get("current") == "design":
                    self._show_size("design")
        if self.bg is None:
            try:
                done(FS.designed_check(mesh, prof, prm, name=stem))
            except Exception as exc:
                log.exception("design-optimized check")
                failed(exc)
        else:
            self.bg.submit("size_check", FS.designed_check, mesh, prof, prm, name=stem, on_done=done,
                           on_error=failed)

    # ------------------------------------------------------------------ compare
    def _gl(self) -> bool:
        from . import view3d as V3
        return bool(V3.gl_status().ok)

    def original_display(self, prm: dict) -> tuple:
        """(mesh, scale) of the original at the run's envelope for the Before view: a box with the height scaled
        separately is a scaled copy (×1), else the mesh as loaded with one factor (v1.3)."""
        mesh = getattr(self.model, "mesh", None)
        if mesh is None:
            return None, 1.0
        if prm.get("box_mm") is not None:
            from ..optimize.stack import box_fit
            try:
                lu = float(getattr(self.profile()[1], "layer_height_um", 2.0) or 2.0)
                fit = box_fit([float(v) for v in mesh.extents], prm["box_mm"], lu, separate_z=bool(prm.get("separate_z")))
                if fit.z_scale is None:
                    return mesh, float(fit.scale)
                m = mesh.copy()
                m.apply_transform(np.diag([fit.scale, fit.scale, fit.z_scale, 1.0]))
                return m, 1.0
            except Exception:
                log.exception("before view at the box")
        th = prm.get("target_height_mm")
        if not th:
            return mesh, 1.0
        return mesh, self.original_scale(float(th), prm.get("max_width_mm"))

    def original_scale(self, target_height_mm: float, max_width_mm: Optional[float]) -> float:
        """The original as loaded × this = the same envelope as the candidates (display only)."""
        mesh = getattr(self.model, "mesh", None)
        if mesh is None:
            return 1.0
        ex = np.asarray(mesh.extents, dtype=float)
        s = target_height_mm / ex[2] if ex[2] > 0 else 1.0
        w = max(ex[0], ex[1]) * s
        if max_width_mm and w > max_width_mm:
            s *= max_width_mm / w
        return float(s)

    def show_candidates(self, cands: Sequence, key: Any = None, *, prm: Optional[dict] = None) -> None:
        """2–3 candidates (best first) beside the original: before / after 3D, the heatmap, scores, What changed.
        v1.5 (S3): ``prm`` = the run's envelope when it is not the one on screen (a size of the size row)."""
        held = list(getattr(cands, "held", None) or [])
        run = getattr(cands, "run", None)
        # v1.1: an articulated model gets BOTH approaches — Jointed and Solid body — side by
        # side in the first row, even when one ranks lower; the absent one says why (never hidden behind "more")
        best = list(cands)[0] if len(cands) else None
        order, pair, missing = pair_order(list(cands), held, run)
        self._note_halves(pair)                          # v1.1 fix round 2 (F4): for another profile's missing pane
        self.candidates = order
        self._cand_key = key
        for pane in self.panes + list(getattr(self, "missing_panes", [])):
            pane.hide()
            pane.deleteLater()
        self.panes = []
        self.missing_panes: list = []
        slots: list = []
        clear_layout(self.grid)
        gl = self._gl()
        prm = dict(prm) if prm is not None else self.params()
        mesh = getattr(self.model, "mesh", None)
        cols = min(4, 1 + len(self.candidates) + len(missing))
        if mesh is not None:
            m_b, s = self.original_display(prm)
            summ = dict((getattr(self.candidates[0], "stack", None) and
                         (self.candidates[0].stack.meta or {}).get("original_result_summary")) or {})
            th = prm.get("target_height_mm")
            before = CandidatePane("Before — as designed", md=VD.model_data(m_b, None, s, "original"),
                                   theme=self.theme, gl=gl, original=summ or None,
                                   envelope_um=th * 1000.0 if th else None)
            self.panes.append(before)
            self.grid.addWidget(before, 0, 0, Qt.AlignmentFlag.AlignTop)
        start = len(self.panes)
        for i, c in enumerate(self.candidates):
            cm = getattr(c, "mesh", None)
            md = md_plain = md_bodies = None
            cap = pane_title(c)                          # the caption under the 3D view = the pane's own title
            if cm is not None:
                try:
                    md = heat_model_data(cm, getattr(c, "heat", None), name=cap, theme=self.theme)
                    md_plain = VD.model_data(cm, None, 1.0, cap)
                    md_bodies = bodies_model_data(cm, cap, self.theme)
                except Exception:
                    log.exception("candidate mesh")
            pane = CandidatePane(f"{chr(65 + i)} · {pane_title(c)}", candidate=c, md=md, md_plain=md_plain,
                                 best=c is best, theme=self.theme, gl=gl, md_bodies=md_bodies)
            if pane_title(c) != c.name:
                pane.title.setToolTip(f"{c.name} — {pane_title(c)}")
            pane.useRequested.connect(self.useRequested)
            pane.heightRequested.connect(self.try_height)    # v1.6: loops too small for pins → that height, run again
            self.panes.append(pane)
            slots.append(pane)
            for kind, why in missing:                    # the absent half of the pair sits right beside its partner
                if (kind == "solid" and c is pair[0]) or (kind == "jointed" and c is pair[1]):
                    mp = self._missing_pane(kind, why, run)
                    self.missing_panes.append(mp)
                    slots.append(mp)
        self.refresh_electrode()
        placed = {mp.kind for mp in self.missing_panes}
        lead = [self._missing_pane(k, why, run) for k, why in missing if k not in placed]   # neither half: both said
        self.missing_panes = lead + self.missing_panes
        slots = lead + slots
        for j, w in enumerate(slots):
            self.grid.addWidget(w, (start + j) // cols, (start + j) % cols, Qt.AlignmentFlag.AlignTop)
        self.summary.setText(sheet_summary(len(self.candidates), pair, missing, prm))
        note = getattr(self, "_run_note", "") or ""
        self.summary.setToolTip(sheet_summary_tip(len(self.candidates), pair, missing, prm) + (f"\n\n{note}" if note
                                                                                              else ""))
        self.cmp_warn.hide()                           # (v1.3: Find a size's warning belongs to its closest attempt)
        self.closest_pane = None
        note = infill_note(prm, self.candidates, run)   # v1.4 (R10)
        self.infill_note.set("info", A_esc(note[0]) if note else "")
        self.infill_note.setToolTip(note[1] if note else "")
        self.infill_note.setVisible(bool(note))
        self.show_network(run)                          # 1.9 (row D1d)
        self.size_row.setVisible(self._sizes is not None)   # v1.5 (S3)
        self._fill_use_footer()
        self.pages.setCurrentIndex(1)
        self._refresh_use_footer()
        self._place()
        self._scroll_top()                               # v1.4 (R03): the page opens at its header, not mid-way

    def show_network(self, run: Any) -> None:
        """1.9 (row D1d): the thin-bar network the run found, one line (≤ 100 characters) over the designs; its numbers
        and the run's note on how much of it merges in the tooltip.  Hidden when the run found none."""
        line, tip = network_lines(run)
        self.network_note.set("info", A_esc(line) if line else "")
        self.network_note.setToolTip(tip)
        self.network_note.setVisible(bool(line))

    def _missing_pane(self, kind: str, why: str, run: Any) -> "MissingPane":
        """The absent half's pane; its *Run it without the time limit* starts the unlimited run (v1.1 fix round, F2).
        v1.1 fix round 2 (F4): a way forward only when one was computed — the height the optimizer found for what
        still failed (`result.skipped[...]["height_um"]`), or another profile on which this session made that half."""
        sk = missing_skip(kind, run) or {}
        h = sk.get("height_um")
        tgt = float((getattr(self, "_run_prm", None) or self.params()).get("target_height_mm") or 0.0) * 1000.0
        h = float(h) if isinstance(h, (int, float)) and h > tgt + 1 else None
        mp = MissingPane(kind, why, time_limited=missing_for_time(kind, run), height_um=h,
                         other_profiles=self._made_on_other_profiles(kind),
                         tested=self.tested_at(h) if h is not None else None)
        mp.unlimitedRequested.connect(self.start_unlimited)
        mp.tryHeightRequested.connect(self.try_height)
        return mp

    # v1.1 fix round 2 (F4): which half of an articulated pair each profile gave, per design and envelope (this session)
    def _halves_key(self) -> tuple:
        prm = getattr(self, "_run_prm", None) or self.params()
        return (repr(getattr(self.ps, "key", None)),
                tuple(sorted((k, str(v)) for k, v in prm.items() if k not in ("intent", "preset", "chain_budget_s"))))

    def _note_halves(self, pair: tuple) -> None:
        prof = getattr(self, "_run_prof", None)
        if prof is None or (pair[0] is None and pair[1] is None):
            return
        if not hasattr(self, "_halves"):
            self._halves = {}
        rec = self._halves.setdefault(self._halves_key(), {})
        cur = rec.setdefault(profile_line((getattr(self, "_run_prm", None) or {}).get("preset"), prof), set())
        cur.update(k for k, c in (("jointed", pair[0]), ("solid", pair[1])) if c is not None)

    def _made_on_other_profiles(self, kind: str) -> list:
        prof = getattr(self, "_run_prof", None)
        if prof is None:
            return []
        me = profile_line((getattr(self, "_run_prm", None) or {}).get("preset"), prof)
        rec = (getattr(self, "_halves", None) or {}).get(self._halves_key(), {})
        return [pl for pl, kinds in rec.items() if pl != me and kind in kinds]

    def try_height(self, height_um: float) -> None:
        """A computed height into the envelope, and run again (the missing half's *Try N µm tall*)."""
        self.pages.setCurrentIndex(0)
        self._try_h = float(height_um)
        self._try_height()

    def start_unlimited(self) -> None:
        """*Run it without the time limit*: the same model / profile / intent, `chain_budget_s=None` (F1) — the setup
        page comes back for the progress and Cancel, with the note that it may take several minutes."""
        self.pages.setCurrentIndex(0)
        self.start(chain_budget_s=None, unlimited=True)

    def refresh_electrode(self) -> None:
        """Each candidate pane's electrode card: `electrode.electrode_metrics(candidate, the run's profile, ink=…)` in
        the background (cached per candidate and ink)."""
        from .electrode_card import compute, ink_key
        ink = dict(self._ink() or {}) if callable(self._ink) else {}
        key = ink_key(ink)
        prof = getattr(self, "_run_prof", None) or self.profile()[1]
        # v1.6: the electrode block is for electrodes — shown when an ink is set (Settings › Ink);
        # without one a mushroom or a boat has no electrode to compare (the card still computes, out of sight)
        has_ink = any(k != "name" for k in ink)
        for pane in self.panes:
            c, card = pane.candidate, getattr(pane, "electrode", None)
            if card is not None:
                card.setVisible(has_ink)
            if c is None or card is None or prof is None:
                continue
            cache = getattr(c, "_g_electrode", None)
            if not isinstance(cache, dict):
                cache = {}
                try:
                    c._g_electrode = cache
                except Exception:
                    pass
            if key in cache:
                card.set_metrics(cache[key])
                continue
            card.set_pending()
            if self.bg is None:
                cache[key] = compute(c, prof, ink)
                card.set_metrics(cache[key])
                continue

            def done(m, card=card, cache=cache, key=key) -> None:
                cache[key] = m
                try:
                    card.set_metrics(m)
                except RuntimeError:                      # the pane was rebuilt meanwhile
                    pass
            self.bg.submit(f"electrode_{id(c)}", compute, c, prof, ink, on_done=done)

    def retheme(self, theme: str) -> None:
        self.theme = theme
        for p in self.panes:
            p.set_theme(theme)
        super().retheme(theme)


def FS_pct(x: Any) -> str:
    """A share in whole percent, as Find a size's table says it ("89 %")."""
    from ..optimize.find_size import pct_text
    return pct_text(x)


def run_params(prm: dict) -> dict:
    """The sheet's parameters as the worker passes them to `optimize` (v1.3: + the box, the height scaled separately
    and the slice options when set)."""
    out = {k: prm.get(k) for k in ("intent", "target_height_mm", "max_width_mm", "allow_removal")}
    # v1.4 (R10, found 2026-11-08): + the Lattice infill — 1.3 dropped it here, so the worker never ran the infill
    # design the sheet asked for (and nothing said why)
    for k in ("box_mm", "separate_z", "slice_options", "infill"):
        if prm.get(k) not in (None, {}):
            out[k] = prm[k]
    if prm.get("budget") not in (None, "time"):         # 1.9 (B3, W4): the work budget, only when the sheet sets it
        out["budget"] = prm["budget"]
    if prm.get("allow_loss") is False:                  # 1.9 (D1f): on unless the sheet turns it off
        out["allow_loss"] = False
    return out


class Shown(list):
    """The candidates the sheet shows (0 FAIL, best first) + the optimizer's own result (`run`: its notes) and the ones
    held back by the 0-FAIL gate (`held`: [{"kind", "name", "label", "fail_layers"}])."""

    def __init__(self, items=(), *, run: Any = None, held: Sequence = ()) -> None:
        super().__init__(items)
        self.run = run
        self.held = list(held or [])


def pair_kind(c: Any) -> Optional[str]:
    """"jointed" / "solid" for the two outputs of an articulated STL, else None."""
    from . import design as D
    if D.is_jointed(c):
        return "jointed"
    if D.is_solid_body(c):
        return "solid"
    return None


def held_record(c: Any) -> dict:
    from . import design as D
    return {"kind": pair_kind(c), "name": str(getattr(c, "name", "?")), "label": D.design_label(c) or "",
            "fail_layers": candidate_fail_layers(c)}


def network_lines(run: Any) -> tuple[str, str]:
    """(one line, tooltip) for the thin-bar network a run found (`Candidates.network`), ("", "") when none."""
    net = getattr(run, "network", None)
    if not isinstance(net, dict) or not net.get("found"):
        return "", ""
    from ..optimize.networks import network_line, network_tip
    note = next((str(n) for n in (getattr(run, "notes", None) or []) if str(n).startswith("The model is a thin-bar "
                                                                                       "network")), "")
    tip = network_tip(net) + (f"\n\n{note}" if note else "")
    return network_line(net), P.app_text(tip)


def pane_title(c: Any) -> str:
    """A candidate's title (and the caption under its 3D view): "Jointed (N of M links move)" / "Solid body (links
    fused)" for an articulated pair (G5's own label when it gives one), else the candidate's name."""
    from . import design as D
    return D.design_label(c) or str(getattr(c, "name", "") or "")


#: chain names the optimizer's run notes use for each half of the pair (today's master: G4 / G5) — to quote its note
_PAIR_NOTE_WORDS = {"solid": ("low-poly", "lowpoly", "solid body", "fused"), "jointed": ("chevron", "joint")}


#: `result.skipped[...]["output"]` for each half of the pair (v1.1 fix round)
_SKIP_OUTPUT = {"jointed": ("jointed",), "solid": ("solid_body", "solid")}
#: words of a run note that say a chain stopped for its TIME budget (today's master, before F1's `skipped`)
_TIME_WORDS = ("time budget", "over its time", "timed out", "time limit")


def _sentence_key(text: str) -> str:
    """A sentence for comparison: lower case, only letters / digits, without a leading "At 500 µm tall" / "At this
    size" / "Also"."""
    import re
    t = re.sub(r"[^0-9a-zµ²≈]+", " ", str(text).lower()).strip()
    t = re.sub(r"^(also\s+)?(at\s+(this\s+size|[0-9][0-9 ]*\s*µm\s+tall)\s*)?", "", t).strip()
    return t


def new_sentences(text: str, said: list) -> str:
    """The sentences of `text` that `said` does not already hold (each compared as `_sentence_key`, also inside a
    longer sentence said before), appended to `said` — v1.1 fix round (F2: the trash bin's no-candidate
    panel told the scalloped edge and the heights twice: once in the run's own reason, once in the diagnosis)."""
    import re
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9“\"(])", str(text or "")) if p.strip()]
    blob = " | ".join(said)
    out = []
    for p in parts:
        k = _sentence_key(p)
        if k and (k in blob):
            continue
        out.append(p)
        said.append(k)
        blob = " | ".join(said)
    # what was said before may hold this sentence inside a longer one: keep the whole text's keys too
    if out:
        said.append(_sentence_key(" ".join(out)))
    return " ".join(out)


def missing_skip(kind: str, run: Any) -> Optional[dict]:
    """The structured record of why this half of the pair is missing (`run.skipped`: {"output", "chain",
    "reason", "seconds", "budget_s", "text"}), or None — feature-detected: absent before F1's merge."""
    for d in getattr(run, "skipped", None) or []:
        if isinstance(d, dict) and str(d.get("output") or "") in _SKIP_OUTPUT[kind]:
            return d
    return None


def missing_reason(kind: str, held: Sequence, run: Any) -> str:
    """`_missing_reason`, with no CLI flag in it (`ui.plain.app_text`)."""
    return P.app_text(_missing_reason(kind, held, run))


def _missing_reason(kind: str, held: Sequence, run: Any) -> str:
    """Why the jointed / solid-body half of an articulated pair is not on the sheet — `skipped` text when
    the run gives one (v1.1 fix round, F2), else the 0-FAIL gate, else the run's own note about it, else plainly that
    the run returned none.  Never "at this size" when the cause is the time budget (a blind test saw "Not offered at this size:
    Chevron joints: stopped — over its time budget (180 s)")."""
    what = "solid-body" if kind == "solid" else "jointed"
    sk = missing_skip(kind, run)
    if sk is not None and str(sk.get("text") or "").strip():
        t = str(sk["text"]).strip()
        if str(sk.get("reason")) == "time":
            return t
        # v1.1 fix round 2 (F4): "Not offered: Low-poly body: not offered — …" said it twice — the
        # chain's own "<name>: not offered —" / "<name>: stopped … —" becomes the line's one lead
        import re
        m = re.match(r"^(?P<chain>[^:—]{1,80}):\s*(?P<what>not offered|stopped\b[^—]*?)\s*—\s*(?P<body>.+)$", t)
        if m:
            w = m.group("what").strip()
            return (f"Not offered: {m.group('body')}" if w == "not offered" else
                    f"Stopped{w[len('stopped'):]} — {m.group('body')}")
        return t if "size" in t.lower() else f"Not offered: {t}"
    h = next((x for x in held if x.get("kind") == kind), None)
    if h is not None:
        if h.get("fail_layers") is None:                # 1.9: the count could not be made — said, never 0
            return ("Not shown: its failing layers could not be counted — an optimized design is shown only when "
                    "none of its layers fail.")
        n = int(h.get("fail_layers") or 0)
        return (f"Not shown: its slice still had {n:,} failing layer{'s' if n != 1 else ''} — an optimized design "
                "is never shown with a failing layer.")
    for note in getattr(run, "notes", None) or []:
        t = str(note)
        if any(w in t.lower() for w in _PAIR_NOTE_WORDS[kind]):
            if any(w in t.lower() for w in _TIME_WORDS):
                return f"Not offered: it ran out of time — {t}"
            return f"Not offered at this size: {t}"
    return (f"Not offered at this size: the optimizer returned no {what} version (a design is shown only when none "
            "of its layers fail).")


def infill_note(prm: dict, cands: Sequence, run: Any) -> Optional[tuple[str, str]]:
    """v1.4 (R10): *Lattice infill* was asked for and no infill design is on the sheet — (one line ≤ 100 characters,
    the whole reason for its tooltip), else None.  The reason is the optimizer's own (`run.skipped`, chain "Lattice
    infill"), else its run note, else plainly that none came back."""
    if not (prm or {}).get("infill"):
        return None
    for c in cands or ():
        meta = getattr(getattr(c, "stack", None), "meta", None) or {}
        inf = meta.get("infill") or {}
        if inf and not inf.get("skipped"):
            return None
    why = ""
    for sk in getattr(run, "skipped", None) or []:
        if str(sk.get("reason")) == "infill" or str(sk.get("chain")) == "Lattice infill":
            why = str(sk.get("text") or "")
            break
    if not why:
        why = next((str(n) for n in (getattr(run, "notes", None) or []) if str(n).startswith("Lattice infill")), "")
    body = re.sub(r"^[^:—]{1,60}:\s*not offered\s*—\s*", "", why).strip()
    body = (body[:1].upper() + body[1:]) if body else ""
    tip = ((body + ". ") if body else "") + ("A lattice needs room for one whole cell inside the skin; thicker bodies, a "
                                             "taller size or a lower density give it room. The other designs are "
                                             "unchanged.")
    line = f"No lattice infill: {body[:1].lower() + body[1:]}" if body else "No lattice infill fits this design."
    if len(line) > 100:
        line = line[:98].rsplit(" ", 1)[0] + " …"
    return P.app_text(ui_marks_safe(line)), P.app_text(ui_marks_safe(tip))


def ui_marks_safe(text: str) -> str:
    from .adapters import ui_marks
    return ui_marks(text)


def missing_for_time(kind: str, run: Any) -> bool:
    """This half is missing because its chain ran out of TIME (F1's `skipped` reason "time") — the pane then offers
    *Run it without the time limit* (only when this build's optimize() takes `chain_budget_s`)."""
    sk = missing_skip(kind, run)
    return sk is not None and str(sk.get("reason") or "") == "time"


def sheet_summary(n: int, pair: tuple, missing: Sequence, prm: dict) -> str:
    """The compare page's header: the candidates SHOWN, and for an articulated model which half is missing (v1.1 fix
    round, F2 — a blind test saw "1 candidate · jointed and solid body side by side" with one of them absent).  v1.3: one
    line ≤ 100 characters — the intent, the width and the box are in `sheet_summary_tip`."""
    art = pair[0] is not None or pair[1] is not None or bool(missing)
    bits = [f"{n} candidate{'s' if n != 1 else ''}", "best first"]
    if art:
        kinds = {k for k, _ in missing}
        if kinds == {"jointed", "solid"}:
            bits.append("jointed and solid body missing")
        elif kinds:
            bits.append("the jointed version is missing" if "jointed" in kinds else "the solid body is missing")
    th = prm.get("target_height_mm")
    if th:
        bits.append(f"{th * 1000:,.0f} µm tall")
    return " · ".join(b for b in bits if b)


def sheet_summary_tip(n: int, pair: tuple, missing: Sequence, prm: dict) -> str:
    """The compare header's tooltip: the whole story — side by side or which half is missing (its pane says why),
    the intent and the envelope."""
    art = pair[0] is not None or pair[1] is not None or bool(missing)
    bits = [f"{n} candidate{'s' if n != 1 else ''}", "best first"]
    if art:
        kinds = {k for k, _ in missing}
        if not kinds:
            bits.append("jointed and solid body side by side")
        elif kinds == {"jointed", "solid"}:
            bits.append("neither the jointed nor the solid body came back (each pane says why)")
        else:
            gone = "jointed version" if "jointed" in kinds else "solid body"
            here = "solid body" if "jointed" in kinds else "jointed version"
            bits.append(f"the {here} only — the {gone} is missing (its pane says why)")
    bits.append(f"{INTENT_LABELS.get(prm.get('intent'), '')}")
    th, mw = prm.get("target_height_mm"), prm.get("max_width_mm")
    if prm.get("box_mm") is not None:                  # v1.3
        b = list(prm["box_mm"])
        bits.append(size_line({"mode": "box", "box_um": [None if v is None else v * 1000.0 for v in b],
                               "separate": prm.get("separate_z")}, th * 1000.0 if th else None))
    elif th and mw:
        bits.append(f"{th * 1000:,.0f} µm tall, ≤ {mw * 1000:,.0f} µm wide")
    elif th:
        bits.append(f"{th * 1000:,.0f} µm tall")
    return " · ".join(b for b in bits if b)


def pair_order(cands: list, held: Sequence = (), run: Any = None) -> tuple[list, tuple, list]:
    """(the candidates in display order, (jointed, solid), [(missing kind, why)]): the two outputs of an articulated
    STL first — both of them, in their rank order — then the others; the absent half of the pair named with why."""
    from . import design as D
    j, s = D.articulated_pair(cands)
    articulated = (j is not None or s is not None or bool(getattr(run, "articulated", False))
                   or any(x.get("kind") for x in held))
    if not articulated:
        return list(cands), (None, None), []
    first = [c for c in cands if c is j or c is s]
    order = first + [c for c in cands if c not in first]
    missing = [(k, missing_reason(k, held, run)) for k, c in (("jointed", j), ("solid", s)) if c is None]
    return order, (j, s), missing


#: the note beside *Run it without the time limit* (v1.1 fix round, F2)
UNLIMITED_NOTE = ("Without the time limit this half may take several minutes (the memory limit still holds); "
                  "Cancel stops it as usual.")


class MissingPane(QFrame):
    """The half of an articulated pair the run did not give (both options are always offered): its title and
    why — so it is never silently missing from the sheet.  v1.1 fix round (F2): when the cause is the time budget
    (`skipped`), *Run it without the time limit* re-runs the same model / profile / intent with
    `chain_budget_s=None` (hidden while this build's optimize() lacks that keyword)."""

    unlimitedRequested = Signal()
    tryHeightRequested = Signal(float)              # v1.1 fix round 2 (F4): the height the optimizer computed

    def __init__(self, kind: str, why: str, parent: Optional[QWidget] = None, *, time_limited: bool = False,
                 height_um: Optional[float] = None, other_profiles: Sequence[str] = (),
                 tested: Optional[bool] = None) -> None:
        super().__init__(parent)
        from . import design as D
        from ..optimize.worker import accepts_chain_budget
        self.kind, self.why = kind, why
        self.height_um = height_um
        self.setProperty("role", "cand")
        self.setProperty("best", "false")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)
        self.title = label(D.PAIR_TITLES[kind], "title", wrap=True)
        lay.addWidget(self.title)
        # v1.1 fix round 2 (F4, check 3): truthful next to a missing half — always TRIED both ways, here this one
        # could not be made (was: "always gets both approaches")
        what = "solid body" if kind == "solid" else "jointed version"
        self.lead = WrapLabel(f"An articulated model is always tried both ways — with open joints and with the links "
                              f"fused; here the {what} could not be made:", "muted")
        lay.addWidget(self.lead)
        self.line = StatusLine("warn", A_esc(why), small=True)
        lay.addWidget(self.line)
        self.unlimited = None
        self.unlimited_note = None
        if time_limited and accepts_chain_budget():
            self.unlimited = Button("Run it without the time limit", "secondary", icon_name="play")
            self.unlimited.setToolTip("The same model, profile and intent, with no time budget for any chain.")
            self.unlimited.clicked.connect(self.unlimitedRequested)
            lay.addWidget(self.unlimited, 0, Qt.AlignmentFlag.AlignLeft)
            self.unlimited_note = label(UNLIMITED_NOTE, "muted", wrap=True)
            lay.addWidget(self.unlimited_note)
        # a way forward only when the app computed one (never a promise it did not check)
        self.try_btn = None
        self.way = None
        ways = []
        # v1.3: a computed height is said as tested or as an estimate; one tested and failing is not offered
        self.tested = tested
        if height_um and tested is None:
            ways.append(f"What still failed may print at about {height_um:,.0f} µm tall — estimate, not tested (the "
                        "leaning columns would then be wide enough to print as walls).")
        elif height_um and tested:
            ways.append(f"At {height_um:,.0f} µm tall a design printed (tested).")
        elif height_um:
            ways.append(f"At {height_um:,.0f} µm tall it was tested and fails too — Find a size tries a ladder of "
                        "heights.")
        for pl in other_profiles:
            ways.append(f"On {pl} the {what} was made (this session, 0 failing layers) — change the header's "
                        "profile to get it.")
        if ways:
            self.way = WrapLabel(" ".join(ways), "muted")
            lay.addWidget(self.way)
        if height_um and tested is not False:
            self.try_btn = Button("Test it" if tested is None else "Use this size", "secondary", icon_name="ruler",
                                  tooltip=f"Puts {height_um:,.0f} µm into the envelope and runs both approaches again.")
            self.try_btn.clicked.connect(lambda: self.tryHeightRequested.emit(float(self.height_um)))
            lay.addWidget(self.try_btn, 0, Qt.AlignmentFlag.AlignLeft)
        lay.addStretch(1)


class NoCandidate:
    """The optimizer returned no candidate: the diagnosis of the original at the envelope (or None), the run's
    parameters, and (v1.1) what the run itself said — the plain reasons (`run.reasons`: why nothing reached
    0 FAIL and what would work) and notes (`run.notes`), plus the names of candidates the sheet held back because they
    still had FAIL layers (`dropped`)."""

    def __init__(self, reasons, params: dict, *, run: Any = None, dropped: Sequence = (),
                 uncounted: Sequence = ()) -> None:
        self.reasons = reasons
        self.params = dict(params or {})
        self.run_reasons = [plain_reason(r) for r in (getattr(run, "reasons", None) or []) if plain_reason(r)]
        self.notes = [P.app_text(str(n)) for n in (getattr(run, "notes", None) or []) if str(n).strip()]
        self.dropped = list(dropped or [])
        #: 1.9: the names of designs held back because their FAIL layers could not be counted
        self.uncounted = list(uncounted or [])
        # v1.1 fix round 2 (F4): what would work, the chains that did not finish, the height the reason names
        self.suggestions = [P.app_text(str(x)) for x in (getattr(run, "suggestions", None) or []) if str(x).strip()]
        self.skipped = [d for d in (getattr(run, "skipped", None) or []) if isinstance(d, dict)]
        #: v1.8 (E5b): the run's sentence when the model's design elements could not be found (a defect), else ""
        self.unchecked = P.app_text(str(getattr(run, "elements_unchecked", "") or ""))
        #: v1.8 (E5c): no design, and a defect of the program is the whole reason (a fact of the run)
        self.defects_only = bool(getattr(run, "defects_only", False))
        h = getattr(run, "size_um", None)
        self.size_um = float(h) if isinstance(h, (int, float)) and h > 0 else None
        #: 1.9 (row D1d): the thin-bar network the run found (one line, and the run's note on its merges), else ""
        self.network_line, tip = network_lines(run)
        self.network_note = next((P.app_text(str(n)) for n in (getattr(run, "notes", None) or [])
                                  if str(n).startswith("The model is a thin-bar network")), "")

    def __bool__(self) -> bool:
        return False


def named_height(text: str) -> Optional[float]:
    """The height (µm) an optimizer sentence names as what could work ("a larger size (about 590 µm tall)"), else
    None — `optimize.candidates.named_height_um` (v1.1 fix round 2, F4)."""
    import re
    m = re.search(r"larger size \(about ([\d,]+(?:\.\d+)?) µm tall\)", str(text or ""))
    return float(m.group(1).replace(",", "")) if m else None


def plain_reason(r: Any) -> str:
    """A reason the optimizer gave as text: a string, or a `contracts.Reason` (its detail's plain sentence) — with no
    CLI flag in it (`ui.plain.app_text`, v1.1 fix round F2)."""
    if isinstance(r, str):
        return P.app_text(r.strip())
    d = getattr(r, "detail", None) or {}
    return P.app_text(str(d.get("plain") or getattr(r, "plain", "") or "").strip())


def candidate_fail_layers(c: Any) -> Optional[int]:
    """FAIL layers in the candidate's OWN slice: `Candidate.metrics.fail_layers`, else counted from its result
    (v1.1 Phase 3: the Qt-free `optimize.worker.fail_layers_of`, which the worker process runs too); None when they
    could not be counted."""
    from ..optimize.worker import fail_layers_of
    return fail_layers_of(c)


def envelope_reasons(C: Any, source: Any, profile: Any, prm: dict):
    """`candidates.diagnose` of the original scaled to the envelope (stack_from_mesh → slice_sections), or None when
    that cannot be read (a build without them, an error) — the sheet then says the slice's own size.  v1.1 Phase 3:
    `optimize.worker.envelope_reasons` (the worker process computes it when no candidate reaches 0 FAIL)."""
    from ..optimize.worker import envelope_reasons as _env
    return _env(C, source, profile, prm)


def A_esc(text: Any) -> str:
    import html
    return html.escape(str(text), quote=False)


__all__ = ["OptimizerSheet", "CandidatePane", "MissingPane", "Shown", "pair_order", "pane_title", "sheet_summary",
           "missing_reason", "missing_skip", "missing_for_time", "UNLIMITED_NOTE", "SectionThumb", "bodies_model_data", "heat_model_data", "heat_vertex_rgba", "heat_scale_um", "score_lines",
           "score_basis", "score_rationale", "material_text", "changes_rationale", "progress_adapter", "preset_profile",
           "INTENT_HELP", "OP_LABELS", "ELEMENT_LABELS", "element_label", "NoCandidate", "envelope_reasons"]
