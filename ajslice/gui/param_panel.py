"""
ajslice.gui.param_panel — the *Structure* card of the Parametric source (v0.8).

The Streamlit `mode_parametric` / `_coupon_form` / `_coupon_panel`, same fields, defaults and ranges: 2D pad (spiral),
wavy wall, pillar grid (lean angles → `pillar_grid(col_angles_deg=…)`), calibration coupon (ladders, gap comb, angle
sweep — centred on the preset's lean step when it has one, as `gen coupon`), its measurement sheet CSV and feature map
PNG, and the fit (a filled sheet → `calibration.fit` → result lines → `calibration.preset_table` JSON).

`generate(...)` is the work the window runs in the background: the generator, `validate_name`, the CALIB_BOX setting,
`run_all_checks`, `H.plan_summary_for`, `H.plan_status_for` — the Streamlit calls in the Streamlit order.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QPixmap
from PySide6.QtWidgets import QComboBox, QFrame, QLabel, QLineEdit, QVBoxLayout, QWidget

from ..rules.constraints import validate_name
from ..services import helpers as H
from . import adapters as A
from . import tokens as T
from .widgets import (Banner, Button, Card, CollapsibleSection, CurrentStack, NumberField, ParamRow,
                      SegmentedControl, StatusLine, clear_layout, label, must_read, overline, set_prop)

SP = T.SPACE
#: the Streamlit radio labels (the parametric plan key carries them; "Calibration coupon" picks the coupon note)
KIND_LABELS = {"pad": "2D pad (spiral)", "wavy": "Wavy wall", "grid": "Pillar grid", "coupon": "Calibration coupon",
               "joint": "Joint coupon", "lattice": "Lattice"}
KIND_ITEMS = [("pad", "Pad", None, "2D pad (spiral)"), ("wavy", "Wavy", None, "Wavy wall"),
              ("grid", "Grid", None, "Pillar grid (critical-angle sweep)"),
              ("coupon", "Coupon", None, "Calibration coupon for your ink"),
              ("joint", "Joint", None, "Joint coupon: chevron joints and plain gaps (print-in-place articulation)"),
              # v1.1 Phase 2 (G2): the parametric build section includes lattice structures —
              # gui/lattice_page.py
              ("lattice", "Lattice", None, "Lattice structures: pillar-strut micro-lattice, truss, cellular walls — "
                                           "struts at the critical angle or more")]
KINDS = [k for k, *_ in KIND_ITEMS]
#: the pad's spiral pitch (v1.0: a battery pad ends up a fully dense 2D circle)
PITCH_ITEMS = [("auto", "Auto (dense)", "The pitch that prints a dense pad: the preset's measured pad pitch, else the "
                                        "bead width × (1 − overlap) [ASSUMED] — generators.pad_2d(pitch=\"auto\")"),
               ("group", "Group style · 100 µm", "The group's pad PRG style: 100 µm per turn (the golden reference) — "
                                                 "leaves gaps between turns at one layer"),
               ("value", "Value", "A pitch you type (µm per turn)")]


class PitchMode(QComboBox):
    """The pad's pitch: Auto (dense) · Group style 100 µm · Value (`current()` / `set_current()` like a segmented
    control; an item this build cannot make is disabled with its reason)."""

    changed = Signal(str)

    def __init__(self, current: str = "auto", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        for i, (k, text, tip) in enumerate(PITCH_ITEMS):
            self.addItem(text, k)
            self.setItemData(i, tip, Qt.ItemDataRole.ToolTipRole)
        self.set_current(current)
        self.currentIndexChanged.connect(lambda _i: self.changed.emit(self.current()))

    def current(self) -> str:
        return str(self.currentData())

    def set_current(self, key: str, emit: bool = False) -> None:
        i = self.findData(key)
        if i >= 0:
            self.blockSignals(not emit)
            self.setCurrentIndex(i)
            self.blockSignals(False)
            self.setToolTip(PITCH_ITEMS[i][2])

    def set_available(self, key: str, ok: bool, why: str = "") -> None:
        from PySide6.QtGui import QStandardItemModel
        i = self.findData(key)
        m = self.model()
        if i >= 0 and isinstance(m, QStandardItemModel):
            it = m.item(i)
            it.setEnabled(bool(ok))
            if not ok:
                it.setToolTip(why)
JOINT_DEFAULTS = dict(angles_deg=(55, 60, 70, 80), gaps_um=(40, 60, 80, 100, 120), struts=(1, 2, 3))
#: the joint coupon's preset, like `ajslice gen joint-coupon` (docs/PLAN_v1.0.md §2: "the optimizer and the joint
#: coupon use [300-LFP] by default")
JOINT_PRESET = "300-LFP"
JOINT_LAYOUTS = [("sweep", "Sweep — one factor at a time", "One factor at a time around the middle joint (the "
                                                            "default)"),
                 ("grid", "Grid — every combination", "Every angle × gap × strut combination — several hours")]


_POOL = None


def _estimate_pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ajslice-joint-estimate")
    return _POOL


def joint_presets() -> list[str]:
    """The preset ids the joint coupon can be built on (the preset table's keys, 300-LFP first)."""
    from ..model import NOZZLE_PRESETS
    ids = [str(k) for k in NOZZLE_PRESETS]
    return sorted(ids, key=lambda k: (k != JOINT_PRESET, ids.index(k)))


def joint_profile(preset: Optional[str], prof):
    """The profile the joint coupon is built on: the header's own profile (with what you typed) when `preset` is the
    header's preset, else that preset's own values (`ProcessProfile.from_nozzle`, as the CLI does)."""
    from ..model import NOZZLE_PRESETS, ProcessProfile
    if not preset or prof is None or str(getattr(prof, "nozzle_um", "")) == str(preset):
        return prof
    key = next((k for k in NOZZLE_PRESETS if str(k) == str(preset)), None)
    return prof if key is None else ProcessProfile.from_nozzle(key)


def joint_estimate(preset: Optional[str], prof, angles: str, gaps: str, struts: str, tongue: int) -> dict:
    """Both layouts' print-time estimates (background; ours) — the same total as the result's print-time tile
    (deposition + travel + shutter cycles): {"sweep": "≈ 61 min", "grid": "≈ 7.5 h"}."""
    jc = joint_module()
    out: dict = {}
    if jc is None:
        return out
    pr = joint_profile(preset, prof)
    cnt = lambda txt: len([x for x in txt.split(",") if x.strip()])
    flt = lambda txt, what: H.parse_float_list(txt, cnt(txt), 1.0, what)
    try:
        a, g = tuple(flt(angles, "arch angles")), tuple(flt(gaps, "gaps"))
        st = tuple(int(round(v)) for v in flt(struts, "struts"))
    except Exception:
        return out
    from ..lisp.order import plan_travel
    from ..pipeline import print_time_block
    for lay, _l, _t in JOINT_LAYOUTS:
        try:
            plan, _f = jc.joint_coupon(pr, angles_deg=a, gaps_um=g, struts=st, layout=lay,
                                       tongue_layers=int(tongue), controls=True)
            # the total the result shows (deposition + travel + shutter cycles), not the deposition alone
            pt = print_time_block(plan, travel=plan_travel(plan))
            sec = pt.get("total_seconds") or pt.get("seconds")
        except Exception:
            sec = None
        if sec:
            out[lay] = f"≈ {sec / 60:.0f} min" if sec < 5400 else f"≈ {sec / 3600:.1f} h"
    return out


def generator_takes(fn, kw: str) -> bool:
    """Whether a generator accepts the keyword `kw` (v1.0 core keywords — absent in a build without them)."""
    import inspect
    try:
        return kw in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def pad_pitch_modes() -> dict:
    """{mode: available?} — "auto" needs `pad_2d(pitch=…)`; "group" and "value" always work."""
    from ..generators import pad_2d
    return {"auto": generator_takes(pad_2d, "pitch"), "group": True, "value": True}


def wavy_trim_available() -> bool:
    from ..generators import wavy_wall
    return generator_takes(wavy_wall, "trim")


#: v1.1 A5 — the per-layer rotation of a multi-layer pad (`generators.pad_2d`): the keyword names it may
#: have, and the default when its signature gives none (the arc rotates each layer because of the
#: nozzle's shutter, so that no peak builds up; the golden angle so no two layers share a start, [ASSUMED])
ROTATE_KWS = ("rotate_deg", "rotation_deg", "rotation")
ROTATE_DEFAULT_DEG = 137.5
ROTATE_WHY = "Offsets each layer's start so seams don't stack."     # v1.3 fix round (2026-11-07): plainer


def pad_rotate_kw() -> Optional[str]:
    """The keyword `pad_2d` takes for the per-layer rotation, or None in a build without it (the row is hidden)."""
    from ..generators import pad_2d
    return next((k for k in ROTATE_KWS if generator_takes(pad_2d, k)), None)


def pad_rotate_default() -> float:
    """The generator's own default rotation (its signature, else `generators.PAD_ROTATE_DEG`), else 137.5°."""
    import inspect
    from .. import generators as G
    kw = pad_rotate_kw()
    if kw is not None:
        try:
            d = inspect.signature(G.pad_2d).parameters[kw].default
            if isinstance(d, (int, float)) and not isinstance(d, bool):
                return float(d)
        except (TypeError, ValueError, KeyError):
            pass
    for name in ("PAD_ROTATE_DEG", "PAD_ROTATION_DEG", "GOLDEN_ANGLE_DEG"):
        v = getattr(G, name, None)
        if isinstance(v, (int, float)):
            return float(v)
    return ROTATE_DEFAULT_DEG


def height_line(layers: int, prof) -> str:
    """"≈ 16 µm tall at 2 µm per layer" (the layer-height estimate, [ASSUMED] as in the settings)."""
    if prof is None:
        return ""
    h = float(prof.layer_height_um)
    return f"≈ {int(layers) * h:,.4g} µm tall at {h:g} µm per layer"


def layers_for_height(height_um: float, prof) -> int:
    """The layer count for a height (rounded, at least 1)."""
    h = float(prof.layer_height_um) if prof is not None else 1.0
    return max(1, int(round(float(height_um) / h)))


def shape_estimate(kind: str, params: dict, prof, layers: int) -> dict:
    """The card's live line (background, ~0.4–1 s for a 4 mm pad): the generator's own default name, the features,
    the print time (deposition + travel + shutter cycles, as the result's tile; ours) and, for a pad, the coverage of
    its first layer."""
    out: dict = {}
    if prof is None or kind not in ("pad", "wavy"):
        return out
    try:
        plan = build_shape(kind, dict(params, name=None), prof, int(layers))
        if kind in BASE_PAD_KINDS:                    # 1.9: the base pad counts in the line when it is chosen
            apply_base_pad(plan, params, prof)
    except Exception as exc:
        return dict(error=f"{exc.__class__.__name__}: {exc}")
    out["name"] = plan.name
    out["features"] = int(plan.predicted_features())
    try:
        from ..lisp.order import plan_travel
        from ..pipeline import print_time_block
        pt = print_time_block(plan, travel=plan_travel(plan))
        out["seconds"] = pt.get("total_seconds") or pt.get("seconds")
    except Exception:
        pass
    if kind == "pad" and plan.n_layers:
        cov = layer_coverage_info(plan, 0)
        if cov is not None:
            if getattr(plan, "pad_pitch_info", None):
                cov["pitch"] = dict(plan.pad_pitch_info)
            out["coverage"] = cov
    return out


def fmt_minutes(sec: Optional[float]) -> str:
    if not sec:
        return ""
    return f"≈ {sec / 60:,.0f} min" if sec < 5400 else f"≈ {sec / 3600:,.1f} h"


def build_shape(kind: str, params: dict, prof, passes: int):
    """The pad / wavy wall generator call (the card's parameters; v1.1 A5: `passes` = the card's Layers, the pad's
    per-layer rotation when this build has it)."""
    from ..generators import pad_2d, wavy_wall
    name = params.get("name")
    if kind == "pad":
        extra = {}
        rk = pad_rotate_kw()
        if rk is not None and params.get("rotate") is not None:
            extra[rk] = float(params["rotate"])
        mode = params.get("pitch_mode", "value")
        if mode == "auto" and generator_takes(pad_2d, "pitch"):
            return pad_2d(params["d"], passes, prof, pitch="auto", name=name, **extra)
        if mode == "group":
            return (pad_2d(params["d"], passes, prof, pitch="group", name=name, **extra)
                    if generator_takes(pad_2d, "pitch") else
                    pad_2d(params["d"], passes, prof, pitch_mm=0.100, name=name, **extra))
        return pad_2d(params["d"], passes, prof, pitch_mm=params["pitch"] / 1000.0, name=name, **extra)
    kw = dict(trim=bool(params.get("trim", True))) if generator_takes(wavy_wall, "trim") else {}
    return wavy_wall(params["d"], passes, prof, y_spacing_mm=params["ys"] / 1000.0,
                     x_step_mm=params["xs"] / 1000.0, name=name, **kw)


def coupon_pitch_key() -> Optional[str]:
    """The calibration DEFAULTS key of coupon v1.0's pad PITCH row, when this build has it."""
    import re as _re
    from ..calibration import DEFAULTS
    if isinstance(DEFAULTS.get("pitch_um"), (tuple, list)):        # coupon v1.0: the Q row, µm
        return "pitch_um"
    for k in DEFAULTS:
        if k not in ("pad_pitch_mm", "pitch_layers") and _re.search(r"pitch", k) and \
                isinstance(DEFAULTS[k], (tuple, list)):
            return k
    return None


def joint_module():
    """`ajslice.joint_coupon` or None when this build has no joint coupon."""
    try:
        import importlib
        return importlib.import_module("ajslice.joint_coupon")
    except ModuleNotFoundError:
        return None


def layer_coverage_info(plan, k: int = 0) -> Optional[dict]:
    """{coverage, largest_gap_um} of layer k (preview.coverage), or {"error": why} when this build has
    no coverage model."""
    try:
        from ..preview.coverage import layer_coverage
        lc = layer_coverage(plan, k)
        return dict(coverage=float(lc.coverage), largest_gap_um=float(lc.largest_gap_um or 0.0), k=k)
    except NotImplementedError:
        return dict(error="coverage not available in this build")
    except Exception as exc:                              # display only: never breaks a generate
        return dict(error=f"coverage failed ({exc.__class__.__name__}: {exc})")
# v1.6.0 (UI review UI-21): the 1.6 rows named; the print time is the status bar's, computed from the coupon itself
COUPON_HELP = ("Calibration coupon for your ink: single lines (line width), a wall ladder (height per layer, read at "
               "10 / 25 / 50 layers), a pillar ladder (height per drop, diameter), a pad ladder (pad thickness per "
               "layer), two gap combs (clearance; one 50 layers tall), an angle sweep (critical angle, lean step per "
               "drop), ledges (the largest one-layer jut that stands) and an Arc row (the Arc's printed width), "
               "grouped by height so the head travels little. Its print time shows in the status bar when it is "
               "generated (est.). Measure with SEM / Keyence, fill the measurement sheet, then Fit below — the rates "
               "come from the tallest structure of each type.")
JOINT_EXPECTED = ("Expected on the joint coupon: the narrow gaps close and the flatter arches sag — the coupon is made to find "
                  "the smallest gap that stays open and the longest arch that stands.")
#: the coupon's revision box: (revision, item, its tooltip) — revision 1 is today's coupon and the default
COUPON_REVISION_ITEMS = [(1, "1 — today's coupon", "The coupon as before."),
                         (2, "2 — new rows", "Short strokes, thicker faint rows, lean steps with an upright column per "
                                             "row.")]
COUPON_REVISION_TIP = "1 is today's coupon; 2 adds short strokes, thicker faint rows and lean steps per layer."
COUPON_EXPECTED = ("Expected on the coupon: the angle columns below your critical angle FAIL (ANGLE) or past the lean "
                   "step (STEP), and the gap comb's narrow pairs sit closer than the clearance — the coupon is made to "
                   "find those limits.")


def _j(v) -> str:
    return ", ".join(f"{x:g}" for x in v)


class MapThumb(QLabel):
    """The coupon's feature map, small: a click (or Enter / Space with focus) opens it enlarged."""

    clicked = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def mouseReleaseEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton and self.rect().contains(ev.position().toPoint()):
            self.clicked.emit()
            return
        super().mouseReleaseEvent(ev)

    def keyPressEvent(self, ev: QKeyEvent) -> None:
        if ev.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit()
            return
        super().keyPressEvent(ev)


def _on(bg: QColor) -> str:
    """A caption colour that reads on `bg` (the map's own background)."""
    return T.palette("dark" if bg.lightnessF() < 0.5 else "light")["text_2"]


def coupon_sweep(prof) -> tuple:
    from ..calibration import DEFAULTS, sweep_around_step
    return sweep_around_step(prof) if prof.max_lean_step_um else DEFAULTS["angles_deg"]


#: the shapes whose command-line generators take the reference set (pad, wavy wall, pillar grid)
REFSET_KINDS = ("pad", "wavy", "grid")
#: 1.9: the shapes a base pad is offered under (the command line's --base-pad: the wavy wall and the pillar grid; the
#: lattice page has its own, the lattice generator's base_pad)
BASE_PAD_KINDS = ("wavy", "grid")
#: the base pad's switch and layer rows (shown on the wavy and grid pages; off until chosen)
BASE_PAD_HELP = ("A dense circular pad printed under the design (the current-collector contact): the smallest circle "
                 "around everything the design prints, one line width wider, filled with the dense spiral, each layer "
                 "turned. The design starts on top of it.")
BASE_PAD_LAYERS_HELP = "Layers of the base pad; the design is lifted by them."


def base_pad_layers(params: dict) -> int:
    """The base pad's layers the page asks for (0 = no pad): `pad_layers` when `base_pad` is on, the command line's
    default (`generators.BASE_PAD_LAYERS_DEFAULT`) when no count is given."""
    if not params.get("base_pad"):
        return 0
    from ..generators import BASE_PAD_LAYERS_DEFAULT
    return int(params.get("pad_layers") or BASE_PAD_LAYERS_DEFAULT)


def apply_base_pad(plan, params: dict, prof) -> Optional[dict]:
    """1.9: the base pad under a wavy wall or a pillar grid when the page's switch is on — `generators.add_base_pad`,
    as the command line's --base-pad N: the pad's layers at the bottom, every layer of the design lifted by them (the
    plan gains the pad's layers). Returns its info, or None when the switch is off (the plan is not touched)."""
    n = base_pad_layers(params)
    if not n:
        return None
    from ..generators import add_base_pad
    return add_base_pad(plan, prof, layers=n)


def generate(kind: str, params: dict, prof, passes: int, cal: Optional[float], *, cancel_token=None,
             reference_set: bool = False) -> dict:
    """Build + check a parametric plan (background).  Raises ValueError with the Streamlit message on bad input.
    v1.1 (G2): a lattice is `lattice.lattice` + its own self-check `lattice.check_lattice` (lattice_page).
    `reference_set` (pad, wavy wall, grid): the reference pillar and wall (`refset.attach`) after the checks, before
    the summary, as the command line's export does."""
    from ..generators import pillar_grid
    from ..rules.constraints import run_all_checks
    if kind == "lattice":
        from .lattice_page import generate_lattice
        return generate_lattice(params["family"], dict(params.get("values") or {}), prof, cal, params.get("name"),
                                cancel_token=cancel_token)
    cp = None
    try:
        if kind in ("pad", "wavy"):                 # v1.1 A5: the card's Layers (= Settings › Passes, mirrored)
            plan = build_shape(kind, params, prof, int(params.get("layers") or passes))
        elif kind == "joint":
            jc = joint_module()
            if jc is None:
                raise RuntimeError("the joint coupon is not in this build (ajslice.joint_coupon is missing)")
            cnt = lambda txt: len([x for x in txt.split(",") if x.strip()])
            flt = lambda txt, what: H.parse_float_list(txt, cnt(txt), 1.0, what)
            jprof = joint_profile(params.get("preset"), prof)
            extra = {}
            if generator_takes(jc.joint_coupon, "layout"):
                extra["layout"] = params.get("layout") or "sweep"
            if generator_takes(jc.joint_coupon, "tongue_layers") and params.get("tongue"):
                extra["tongue_layers"] = int(params["tongue"])
            plan, feats = jc.joint_coupon(jprof, angles_deg=tuple(flt(params["angles"], "arch angles")),
                                          gaps_um=tuple(flt(params["gaps"], "gaps")),
                                          struts=tuple(int(round(v)) for v in flt(params["struts"], "struts")),
                                          name=params["name"], **extra)
            cp = dict(name=plan.name, csv=_call_feats(jc, "joint_sheet_csv", plan, feats),
                      map=_call_feats(jc, "joint_map_png", plan, feats), n=len(feats), joint=True,
                      preset=str(jprof.nozzle_um))
        elif kind == "coupon":
            from ..calibration import coupon, map_png, sheet_csv
            cnt = lambda txt: len([x for x in txt.split(",") if x.strip()])
            ints = lambda txt, what: [int(round(v)) for v in H.parse_float_list(txt, cnt(txt), 1.0, what)]
            flt = lambda txt, what: H.parse_float_list(txt, cnt(txt), 1.0, what)
            extra = {}
            pk = coupon_pitch_key()
            if pk and params.get("pitches"):
                extra[pk] = tuple(flt(params["pitches"], "pad pitches"))
            rev2 = int(params.get("revision") or 1) == 2          # coupon revision 2: lean steps, not angles
            if rev2:
                extra["revision"] = 2
            plan, feats = coupon(prof, name=params["name"], wall_layers=ints(params["walls"], "wall layers"),
                                 pillar_drops=ints(params["pillars"], "drops"),
                                 pad_layers=ints(params["pads"], "pad layers"), gap_um=flt(params["gaps"], "gaps"),
                                 angles_deg=None if rev2 else flt(params["angles"], "angles"), **extra)
            cp = dict(name=plan.name, csv=sheet_csv(feats), map=map_png(plan, feats), n=len(feats) - 1)
        else:
            n = len([a for a in params["angles"].split(",") if a.strip()])
            ang = H.parse_float_list(params["angles"], n, 90.0, "angles")
            plan = pillar_grid(prof, int(params["layers"]), params["gap"] / 1000.0, int(params["rows"]),
                               col_angles_deg=ang, name=params["name"])
        if kind in BASE_PAD_KINDS:                # 1.9: the base pad under it when chosen (off: nothing happens)
            apply_base_pad(plan, params, prof)
    except Exception as exc:
        raise ValueError(f"{exc.__class__.__name__}: {exc}") from exc
    probs = validate_name(plan.name)
    if probs:
        raise ValueError("; ".join(probs))
    plan.cal_box_mm = cal                         # the settings checkbox decides for every structure (grids too)
    run_all_checks(plan)
    ref = bool(reference_set) and kind in REFSET_KINDS
    if ref:                                       # after the checks (they never judge it), before the summary
        from ..refset import attach as attach_reference_set
        attach_reference_set(plan)
    summary, lean = H.plan_summary_for(plan)
    status = H.plan_status_for(plan)
    key = ("param", KIND_LABELS[kind], plan.name, plan.n_layers, len(plan.columns), len(plan.paths),
           H.profile_key(prof), int(params.get("layers") or passes), cal) + (
               (params.get("pitch_mode"), params.get("pitch"), params.get("rotate")) if kind == "pad" else
                                                (params.get("trim"),) if kind == "wavy" else
                                                (params.get("preset"), params.get("layout"), params.get("tongue"))
                                                if kind == "joint" else ()) + (("reference set",) if ref else ())
    if kind in BASE_PAD_KINDS and base_pad_layers(params):
        key += (("base pad", base_pad_layers(params)),)
    cov = layer_coverage_info(plan, 0) if kind == "pad" and plan.n_layers else None
    if cov is not None and getattr(plan, "pad_pitch_info", None):
        cov["pitch"] = dict(plan.pad_pitch_info)      # the auto pitch the generator chose
    return dict(plan=plan, summary=summary, lean=lean, status=status, key=key, coupon=cp, kind=kind, coverage=cov)


def _call_feats(mod, name: str, plan, feats):
    """`mod.name(feats)` or `mod.name(plan, feats)` (whichever the joint-coupon module takes)."""
    import inspect
    fn = getattr(mod, name)
    try:
        n = len([p for p in inspect.signature(fn).parameters.values()
                 if p.default is inspect.Parameter.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])
    except (TypeError, ValueError):
        n = 1
    return fn(plan, feats) if n >= 2 else fn(feats)


class StructureCard(Card):
    """Structure kind + its fields; the coupon's sheet / map and the fit."""

    changed = Signal()
    presetRequested = Signal(object)       # v1.1 A2: the joint page's preset box asks the header to change
    layersChanged = Signal(int)            # v1.1 A5: the card's Layers (Settings › Passes mirrors it)
    imagesRequested = Signal(str)          # v1.1 Phase 2 (G2): Calibrate from images… ("auto" | "joint")
    fitted = Signal(str)                   # v1.1 G4: a fit succeeded ("coupon" | "joint") → a new preset version

    def __init__(self, *, save: Callable[..., Any], open_file: Callable[..., Optional[Path]],
                 toast: Callable[..., Any], parent: Optional[QWidget] = None) -> None:
        super().__init__(f"Structure · {KIND_LABELS['pad']}", parent=parent)
        self._save, self._open, self._toast = save, open_file, toast
        self.kind = SegmentedControl(KIND_ITEMS, current="pad", stretch=True, shrink=True, proportional=True)
        self.kind.setProperty("dense", "true")              # five kinds in a 300 px card (v1.0: + Joint)
        self.kind.changed.connect(self._kind_picked)
        self.body.addWidget(self.kind)
        self.stack = CurrentStack()
        self.body.addWidget(self.stack)
        self._names: dict[str, QLineEdit] = {}
        self._name_auto: dict[str, bool] = {}
        self._passes = 1
        self._prof = None
        self._est_lbl: dict = {}
        self._shape_est: dict = {}
        self._shape_future = None
        self._shape_key = None

        def page() -> tuple[QWidget, QVBoxLayout]:
            w = QWidget()
            lay = QVBoxLayout(w)
            lay.setContentsMargins(0, 4, 0, 0)
            lay.setSpacing(4)
            self.stack.addWidget(w)
            return w, lay

        def num(lay, key, text, lo, hi, val, step, unit, dec=2, integer=False, help_text=""):
            f = NumberField(minimum=lo, maximum=hi, step=step, decimals=dec, integer=integer, unit=unit, value=val)
            f.valueEdited.connect(lambda _v: self._edited())
            lay.addWidget(ParamRow(key, text, f, field_w=120, help_text=help_text))
            return f

        def text(lay, key, label_text, val, help_text="", w=0):
            e = QLineEdit(val)
            e.setToolTip(help_text)
            e.textEdited.connect(lambda _t: self._edited())
            lay.addWidget(ParamRow(key, label_text, e, field_w=w, help_text=help_text))
            return e

        def name(lay, kind, val):
            e = QLineEdit(val)
            e.textEdited.connect(lambda _t, k=kind: self._name_typed(k))
            lay.addWidget(ParamRow(f"{kind}_name", "Name", e, field_w=0,
                                   help_text="The AutoCAD command and the file names: no spaces, no leading digit."))
            self._names[kind] = e
            self._name_auto[kind] = True
            return e

        # pad
        _, pl = page()
        self.pad_d = num(pl, "pad_d", "Diameter", 0.1, 50.0, 4.0, 0.5, "mm")
        self.pad_layers, self.pad_height, self.pad_tall = self._layer_rows(pl, "pad")
        # v1.1 A5: the per-layer rotation (hidden in a build whose pad_2d has none)
        self._rot_kw = pad_rotate_kw()
        self.pad_rot = NumberField(minimum=0.0, maximum=360.0, step=0.5, decimals=1, unit="°",
                                   value=pad_rotate_default())
        self.pad_rot.valueEdited.connect(lambda _v: self._edited())
        self.pad_rot_row = ParamRow("pad_rot", "Rotate each layer", self.pad_rot, field_w=120,
                                    help_text=f"{ROTATE_WHY} Layer n's spiral and outline start n × this angle further "
                                              "round (default the golden angle, 137.5° [ASSUMED], so no two layers "
                                              "share a start). 0° = the group's copy-in-place pads.")
        pl.addWidget(self.pad_rot_row)
        self.pad_rot_why = label(ROTATE_WHY, "caption", wrap=True)
        pl.addWidget(self.pad_rot_why)
        self.pad_rot_row.setVisible(self._rot_kw is not None)
        self.pad_rot_why.setVisible(self._rot_kw is not None)
        modes = pad_pitch_modes()
        self.pitch_mode = PitchMode(current="auto" if modes["auto"] else "group")
        if not modes["auto"]:
            self.pitch_mode.set_available("auto", False, "Dense pads (pitch auto) need generators.pad_2d(pitch=…)"
                                                         " — not in this build. Group style or a value work.")
        self.pitch_mode.changed.connect(self._pitch_mode)
        pl.addWidget(ParamRow("pad_pitch_mode", "Spiral pitch", self.pitch_mode, field_w=180,
                              help_text="Auto (dense) prints a fully dense disc; Group style is the "
                                        "100 µm reference PRG; Value is yours."))
        self.pad_pitch = num(pl, "pad_pitch", "Pitch value", 5.0, 1000.0, 100.0, 5.0, "µm/rev")
        self.pad_pitch.setEnabled(self.pitch_mode.current() == "value")
        self.pad_cov = QLabel("")
        self.pad_cov.setProperty("role", "covchip")
        self.pad_cov.setWordWrap(True)                     # never wider than the card (a long auto-pitch line wraps)
        from PySide6.QtWidgets import QSizePolicy
        self.pad_cov.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        self.pad_cov.hide()
        pl.addWidget(self.pad_cov)
        name(pl, "pad", "Pad_2D_4mm_x1")
        # wavy
        _, wl = page()
        self.wavy_d = num(wl, "wavy_d", "Diameter", 0.1, 50.0, 4.0, 0.5, "mm")
        self.wavy_layers, self.wavy_height, self.wavy_tall = self._layer_rows(wl, "wavy")
        self.wavy_ys = num(wl, "wavy_ys", "Row spacing", 10.0, 2000.0, 175.0, 5.0, "µm")
        self.wavy_xs = num(wl, "wavy_xs", "Half-wave step", 10.0, 2000.0, 100.0, 5.0, "µm")
        from PySide6.QtWidgets import QCheckBox
        self.wavy_trim = QCheckBox("Trim at the circle")
        self.wavy_trim.setChecked(True)
        if wavy_trim_available():
            self.wavy_trim.setToolTip("Every half-wave arc that crosses the electrode circle is cut where it meets it, "
                                      "like AutoCAD's trim — no arc sticks out.")
        else:
            self.wavy_trim.setEnabled(False)
            self.wavy_trim.setToolTip("Trimming at the circle needs generators.wavy_wall(trim=…) — not in this "
                                      "build; the arcs are fitted at the row centre line as before.")
        self.wavy_trim.toggled.connect(lambda _on: self._edited())
        wl.addWidget(self.wavy_trim)
        # 1.9: a base pad under the wall, offered (off until chosen) — the command line's --base-pad
        self.wavy_basepad, self.wavy_basepad_layers, self.wavy_basepad_row = self._base_pad_rows(wl, "wavy")
        name(wl, "wavy", "WavyWall_4mm_x1")
        # grid
        _, gl = page()
        self.grid_layers = num(gl, "grid_layers", "Layers", 1, 5000, 100, 10, "", integer=True)
        self.grid_gap = num(gl, "grid_gap", "Cell pitch (centre)", 1.0, 5000.0, 500.0, 5.0, "µm")
        self.grid_rows = num(gl, "grid_rows", "Replicate rows", 1, 50, 4, 1, "", integer=True)
        self.grid_angles = text(gl, "grid_angles", "Lean angles (°)", "90, 80, 70, 60, 50",
                                "Column lean angles, ° from the substrate. Ascending drift = descending angle keeps "
                                "leaning columns diverging.")
        self.grid_basepad, self.grid_basepad_layers, self.grid_basepad_row = self._base_pad_rows(gl, "grid")
        name(gl, "grid", "CriticalAngle_Sweep")
        # coupon
        _, cpl = page()
        from ..calibration import DEFAULTS
        self.cp_revision = QComboBox()                  # coupon revision: 1 (today's, the default) or 2 (new rows)
        for rev, txt, tip in COUPON_REVISION_ITEMS:
            self.cp_revision.addItem(txt, rev)
            self.cp_revision.setItemData(self.cp_revision.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
        self.cp_revision.setToolTip(COUPON_REVISION_TIP)
        cpl.addWidget(ParamRow("cp_revision", "Coupon revision", self.cp_revision, field_w=0,
                               help_text=COUPON_REVISION_TIP))
        self.cp_walls = text(cpl, "cp_walls", "Wall ladder (layers)", _j(DEFAULTS["wall_layers"]), COUPON_HELP)
        self.cp_pillars = text(cpl, "cp_pillars", "Pillar ladder (drops)", _j(DEFAULTS["pillar_drops"]), COUPON_HELP)
        self.cp_pads = text(cpl, "cp_pads", "Pad ladder (layers, Ø0.4 mm)", _j(DEFAULTS["pad_layers"]), COUPON_HELP)
        self.cp_gaps = text(cpl, "cp_gaps", "Gap comb (edge gaps, µm)", _j(DEFAULTS["gap_um"]), COUPON_HELP)
        self.cp_angles = text(cpl, "cp_angles", "Angle sweep (°)", _j(DEFAULTS["angles_deg"]),
                              "° from the substrate. Centred on the preset's measured lean step when it has one "
                              "(×0.5 … ×2)")
        self._sweep_default = _j(DEFAULTS["angles_deg"])
        self._pitch_key = coupon_pitch_key()
        self.cp_pitches = None
        if self._pitch_key:
            v = DEFAULTS[self._pitch_key]
            vals = [x * 1000.0 for x in v] if self._pitch_key.endswith("_mm") else list(v)
            self.cp_pitches = text(cpl, "cp_pitches", "Pad pitch row (µm)", _j(vals),
                                   "Pads printed at these spiral pitches (at 1 and 4 layers) — the fit finds the "
                                   "largest pitch that still prints dense")
        name(cpl, "coupon", "Calibration_Coupon")
        self.cp_revision.currentIndexChanged.connect(self._coupon_revision_changed)
        # joint coupon (the ajslice.joint_coupon; hidden behind a message when the module is absent)
        _, jl = page()
        self._jc = joint_module()
        self.joint_missing = Banner("info", "The joint coupon is not in this build — ajslice.joint_coupon is missing.")
        jl.addWidget(self.joint_missing)
        self.jc_angles = text(jl, "jc_angles", "Arch angles (°)", _j(JOINT_DEFAULTS["angles_deg"]),
                              "Chevron arch strut angles, ° from the substrate (≥ the critical angle stands).")
        self.jc_gaps = text(jl, "jc_gaps", "Gaps (µm)", _j(JOINT_DEFAULTS["gaps_um"]),
                            "Clearance between the two bodies of each joint — the smallest that stays open is the "
                            "joint gap of your ink.")
        self.jc_struts = text(jl, "jc_struts", "Strut thickness (traces)", _j(JOINT_DEFAULTS["struts"]),
                              "Arch strut thickness, in printed traces.")
        # v1.0: the CLI's preset (300-LFP), layout and tongue layers
        self.jc_preset = QComboBox()
        for pid in joint_presets():
            self.jc_preset.addItem(pid, pid)
        self.jc_preset.setCurrentIndex(max(0, self.jc_preset.findData(JOINT_PRESET)))
        # v1.1 A2: ONE active profile — this box IS the header's preset (a pick here changes the header; the command
        # line keeps its own --preset 300-LFP default)
        self.jc_preset.setToolTip("The active preset (the header's) — the joint coupon is built on it with the values "
                                  "in the header. Picking another one here changes the header too.")
        self.jc_preset.activated.connect(self._jc_preset_picked)
        self.jc_preset.currentIndexChanged.connect(lambda _i: self._joint_edited())
        jl.addWidget(ParamRow("jc_preset", "Preset", self.jc_preset, field_w=120,
                              help_text="The active preset — the header's (one profile everywhere)."))
        self.jc_note = label("", "caption", wrap=True)
        jl.addWidget(self.jc_note)
        self.jc_layout = QComboBox()
        for key_, txt, tip in JOINT_LAYOUTS:
            self.jc_layout.addItem(txt, key_)
            self.jc_layout.setItemData(self.jc_layout.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
        self.jc_layout.currentIndexChanged.connect(lambda _i: self._joint_edited())
        jl.addWidget(ParamRow("jc_layout", "Layout", self.jc_layout, field_w=0,
                              help_text="Sweep: one factor at a time around the middle joint (the default). "
                                        "Grid: every combination — several hours of printing."))
        _tl = int(getattr(self._jc, "TONGUE_LAYERS", 10))
        self.jc_tongue = num(jl, "jc_tongue", "Tongue layers", 1, 200, float(_tl), 1, "layers", dec=0, integer=True,
                             help_text="Layers of each tongue.")
        self.jc_tongue.valueEdited.connect(lambda _v: self._joint_edited())
        self.jc_time = label("", "caption", wrap=True)
        self.jc_time.setToolTip("Print time of each layout with these values: deposition + travel + shutter cycles, as "
                                "the result shows it (pipeline.print_time_block; est.).")
        jl.addWidget(self.jc_time)
        for e in (self.jc_angles, self.jc_gaps, self.jc_struts):
            e.textEdited.connect(lambda _t: self._joint_edited())
        name(jl, "joint", "Joint_Coupon")
        for w in (self.jc_angles, self.jc_gaps, self.jc_struts, self._names["joint"], self.jc_preset, self.jc_layout,
                  self.jc_tongue):
            w.setEnabled(self._jc is not None)
        self.joint_missing.setVisible(self._jc is None)
        # lattice (v1.1 Phase 2, G2): its own page — families from lattice.OFFERED_KINDS, cards from lattice_params
        from .lattice_page import LatticePage
        self.lattice = LatticePage()
        self.lattice.changed.connect(self.changed)
        self.stack.addWidget(self.lattice)
        self._jc_prof = None
        self._jc_est: dict = {}
        self._jc_future = None
        self._jc_future_key = None
        from PySide6.QtCore import QTimer
        self._jc_timer = QTimer(self)
        self._jc_timer.setSingleShot(True)
        self._jc_timer.setInterval(400)
        self._jc_timer.timeout.connect(self._joint_estimate)
        self._jc_poll = QTimer(self)
        self._jc_poll.setInterval(100)
        self._jc_poll.timeout.connect(self._joint_poll)
        self.error = Banner("fail", "")
        self.error.hide()
        self.body.addWidget(self.error)

        # the coupon's files and the fit
        self.coupon_box = QWidget()
        cb = QVBoxLayout(self.coupon_box)
        cb.setContentsMargins(0, 6, 0, 0)
        cb.setSpacing(8)
        self.cp_head = overline("Measure, then fit")
        cb.addWidget(self.cp_head)
        # v1.4 (R09): one line; Save sheet / Save map appear once the coupon is generated (they need it)
        self.cp_caption = must_read(label("Generate first, or load a filled sheet below.", "caption",
                                          wrap=True))                 # v1.6 (G12)
        self.cp_caption.setToolTip("Generate the coupon to save its measurement sheet and feature map — or load a sheet "
                                   "you filled from an earlier coupon under Fit a measured preset.")
        cb.addWidget(self.cp_caption)
        row = QWidget()
        from PySide6.QtWidgets import QHBoxLayout
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(6)
        self.b_sheet = Button("Save sheet…", "secondary", icon_name="table-2",
                              tooltip="Save <name>_measurements.csv — one row per measurement")
        self.b_sheet.clicked.connect(self._save_sheet)
        self.b_map = Button("Save map…", "secondary", icon_name="image",
                            tooltip="Save <name>_map.png — which feature is where")
        self.b_map.clicked.connect(self._save_map)
        rl.addWidget(self.b_sheet)
        rl.addWidget(self.b_map)
        rl.addStretch(1)
        cb.addWidget(row)
        self.cp_files_row = row
        # v1.1 Phase 2 (G2): the sheet filled from photos (the calib_images) — then the fit below
        from .calib_page import calib_module
        self.b_images = Button("Measure from images…", "secondary", icon_name="scan",
                               tooltip="Optical / Keyence / SEM images of the printed coupon → its filled measurement "
                                       "sheet, each value with a confidence and an overlay to review")
        self.b_images.clicked.connect(lambda: self.imagesRequested.emit("joint" if self.current_kind() == "joint"
                                                                        else "auto"))
        if calib_module() is None:
            self.b_images.setEnabled(False)
            self.b_images.setToolTip("Calibration from images is not in this build (ajslice.calib_images is missing).")
        cb.addWidget(self.b_images, 0, Qt.AlignmentFlag.AlignLeft)
        # the map is a dark plot (the CLI's PNG, byte-identical): framed in its own colour so that it reads as a
        # figure in the light theme, not as a defect
        self.map_frame = QFrame()
        self.map_frame.setProperty("role", "figure")
        mfl = QVBoxLayout(self.map_frame)
        mfl.setContentsMargins(8, 8, 8, 6)
        mfl.setSpacing(4)
        self.map_view = MapThumb()
        self.map_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.map_view.setToolTip("Which feature is where — click to enlarge (Save map… saves this PNG)")
        self.map_view.clicked.connect(self.open_map)
        mfl.addWidget(self.map_view)
        self.map_cap = label("Feature map", "caption")
        self.map_cap.setToolTip("Click the map to enlarge it")
        self.map_cap.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mfl.addWidget(self.map_cap)
        self.map_frame.hide()
        cb.addWidget(self.map_frame)
        self._map_sheet = None
        self.fit_sec = CollapsibleSection("Fit a measured preset", expanded=False, key="fit")
        fl = self.fit_sec.body
        lrow = QWidget()
        ll = QHBoxLayout(lrow)
        ll.setContentsMargins(0, 0, 0, 0)
        self.b_load = Button("Load filled sheet…", "secondary", icon_name="file-up")
        self.b_load.clicked.connect(self._load_sheet)
        ll.addWidget(self.b_load)
        self.sheet_name = label("no sheet loaded", "caption")
        ll.addWidget(self.sheet_name, 1)
        fl.addWidget(lrow)
        self.pid = QLineEdit("300-measured")
        self.pid.setToolTip("e.g. 300-LFP-INK-8")
        fl.addWidget(ParamRow("cp_pid", "Preset id", self.pid, field_w=160, help_text="e.g. 300-LFP-INK-8"))
        self.ink = QLineEdit("")
        fl.addWidget(ParamRow("cp_ink", "Ink", self.ink, field_w=160))
        from ..calibration import LAYER_FROM
        self.layer_from = QComboBox()
        for lf in LAYER_FROM:
            self.layer_from.addItem(lf)
        self.layer_from.setToolTip("The preset has ONE layer height; choose the structure your parts are mostly made of.")
        self.layer_from_row = ParamRow("cp_lf", "Layer height from", self.layer_from, field_w=160,
                                       help_text="The preset has ONE layer height; choose the structure your parts are "
                                                 "mostly made of.")
        fl.addWidget(self.layer_from_row)
        self.b_fit = Button("Fit", "primary", icon_name="flask-conical", tooltip="Load a filled sheet first")
        self.b_fit.setEnabled(False)
        self.b_fit.clicked.connect(self._fit)
        fl.addWidget(self.b_fit, 0, Qt.AlignmentFlag.AlignLeft)
        self.fit_error = Banner("fail", "")
        self.fit_error.hide()
        fl.addWidget(self.fit_error)
        self.fit_lines = QVBoxLayout()
        self.fit_lines.setSpacing(2)
        fl.addLayout(self.fit_lines)
        self.b_preset = Button("Save preset table…", "secondary", icon_name="save",
                               tooltip="my_nozzles.json — every preset plus your measured one")
        self.b_preset.clicked.connect(self._save_preset)
        self.b_preset.hide()
        fl.addWidget(self.b_preset, 0, Qt.AlignmentFlag.AlignLeft)
        self.fit_use = label("", "caption", wrap=True)
        self.fit_use.hide()
        fl.addWidget(self.fit_use)
        cb.addWidget(self.fit_sec)
        self.body.addWidget(self.coupon_box)
        self.coupon_box.hide()
        self.coupon: Optional[dict] = None
        self._sheet_text: Optional[str] = None
        self._fit_result: Optional[tuple] = None
        self.nozzle = 300
        self.set_coupon(None)                   # Save sheet / map wait for a coupon

    # ------------------------------------------------------------------ fields
    # ------------------------------------------------------------------ 1.9: the base pad (wavy wall, pillar grid)
    def _base_pad_rows(self, lay, kind: str):
        """The base pad's switch (off) and its layers (the command line's default, shown while the switch is on)."""
        from PySide6.QtWidgets import QCheckBox
        from ..generators import BASE_PAD_LAYERS_DEFAULT
        box = QCheckBox("Base pad")
        box.setChecked(False)
        box.setToolTip(BASE_PAD_HELP)
        box.setAccessibleName("Base pad")
        box.toggled.connect(lambda _on: self._edited())
        lay.addWidget(box)
        f = NumberField(minimum=1, maximum=2000, step=1, integer=True, value=BASE_PAD_LAYERS_DEFAULT)
        f.valueEdited.connect(lambda _v: self._edited())
        row = ParamRow(f"{kind}_basepad_layers", "Pad layers", f, field_w=120, help_text=BASE_PAD_LAYERS_HELP)
        row.setVisible(False)
        lay.addWidget(row)
        return box, f, row

    def _base_pad_fields(self) -> dict:
        """{kind: (switch, layers field, its row)} of the pages that offer a base pad."""
        return {"wavy": (self.wavy_basepad, self.wavy_basepad_layers, self.wavy_basepad_row),
                "grid": (self.grid_basepad, self.grid_basepad_layers, self.grid_basepad_row)}

    def _sync_base_pad_rows(self) -> None:
        """The pad's layer rows follow their switches (also after undo / a project, which set them quietly)."""
        for box, _f, row in self._base_pad_fields().values():
            row.setVisible(box.isChecked())

    def _base_pad_params(self, kind: str) -> dict:
        """The base pad's keys of `params()`: none while the switch is off (the page's output is as before)."""
        box, f, _row = self._base_pad_fields()[kind]
        if not box.isChecked():
            return {}
        return dict(base_pad=True, pad_layers=int(f.value()) if f.value() is not None else None)

    # ------------------------------------------------------------------ v1.1 A5: layers / height on the card
    def _layer_rows(self, lay, kind: str):
        """Layers (the copies printed on top of each other — Settings › Passes, mirrored), Height (µm, converted and
        rounded to whole layers) and the live "≈ H µm tall at h µm per layer" + estimate line."""
        lf = NumberField(minimum=1, maximum=2000, step=1, integer=True, value=1)
        lf.valueEdited.connect(lambda _v, k=kind: self._layers_edited(k))
        lay.addWidget(ParamRow(f"{kind}_layers", "Layers", lf, field_w=120,
                               help_text="How many layers the shape prints, one on top of the next (the group's "
                                         "Pad_2D_4mm_x8 = 8). The same number as Settings › Passes."))
        hf = NumberField(minimum=0.1, maximum=1.0e5, step=10.0, decimals=1, unit="µm", value=None, optional=True,
                         placeholder="from layers")
        hf.valueEdited.connect(lambda _v, k=kind: self._height_edited(k))
        lay.addWidget(ParamRow(f"{kind}_height", "Height", hf, field_w=120,
                               help_text="Or type the height you want: it becomes whole layers at the layer-height "
                                         "estimate (Settings › Process, [ASSUMED] until measured); both are shown."))
        tall = label("", "caption", wrap=True)
        tall.setToolTip("Layers × the layer-height estimate (Settings › Process) — [ASSUMED] until the coupon "
                        "measures it.")
        lay.addWidget(tall)
        est = label("", "caption", wrap=True)
        est.setToolTip("What Generate will make: features and the print time (deposition + travel + shutter cycles, "
                       "as the result's tile; est.), and for a pad the coverage of its first layer (preview.coverage).")
        est.hide()
        lay.addWidget(est)
        self._est_lbl[kind] = est
        return lf, hf, tall

    def layers(self) -> int:
        return int(self._passes)

    def _layers_fields(self):
        return ((self.pad_layers, self.pad_height, self.pad_tall), (self.wavy_layers, self.wavy_height,
                                                                   self.wavy_tall))

    def _layers_edited(self, kind: str) -> None:
        f = self.pad_layers if kind == "pad" else self.wavy_layers
        if not f.isValid() or f.value() is None:
            return
        self._set_layers(int(f.value()), height_typed=False)

    def _height_edited(self, kind: str) -> None:
        f = self.pad_height if kind == "pad" else self.wavy_height
        if not f.isValid() or f.value() is None:
            return
        self._set_layers(layers_for_height(float(f.value()), self._prof), height_typed=True, keep=f)

    def _set_layers(self, n: int, *, height_typed: bool, keep=None) -> None:
        n = max(1, int(n))
        changed = n != self._passes
        self._passes = n
        self._sync_layers(keep=keep, typed=height_typed)
        self._auto_names()
        if changed:
            self.layersChanged.emit(n)
        self._edited()

    def _sync_layers(self, keep=None, typed: bool = False) -> None:
        """Every Layers field shows the one value; Height shows it converted (the field being typed keeps its text);
        the live line says both."""
        n = int(self._passes)
        prof = self._prof
        for lf, hf, tall in self._layers_fields():
            if lf.value() is None or int(lf.value()) != n:
                lf.blockSignals(True)
                lf.setValue(n)
                lf.blockSignals(False)
            if hf is not keep and prof is not None:
                hf.blockSignals(True)
                hf.setValue(round(n * float(prof.layer_height_um), 1))
                hf.blockSignals(False)
            txt = height_line(n, prof)
            if typed and keep is hf and hf.value() is not None:
                txt = f"{n:,} layer{'s' if n != 1 else ''} " + txt
            tall.setText(txt)
        self._shape_timer_start()

    def _shape_timer_start(self) -> None:
        t = getattr(self, "_shape_timer", None)
        if t is None:
            from PySide6.QtCore import QTimer
            self._shape_timer = QTimer(self)
            self._shape_timer.setSingleShot(True)
            self._shape_timer.setInterval(400)
            self._shape_timer.timeout.connect(self._shape_estimate_start)
            self._shape_poll = QTimer(self)
            self._shape_poll.setInterval(100)
            self._shape_poll.timeout.connect(self._shape_estimate_poll)
            t = self._shape_timer
        t.start()

    def _shape_params_key(self) -> Optional[tuple]:
        k = self.current_kind()
        if k not in ("pad", "wavy") or self._prof is None or self.invalid_reason():
            return None
        prm = self.params()
        prm.pop("name", None)
        return (k, tuple(sorted((a, str(b)) for a, b in prm.items())), H.profile_key(self._prof))

    def showEvent(self, ev) -> None:
        """The card's estimates are computed when it is shown (not at every window open, while it is hidden): the
        shape line of the pad / wavy page and the joint coupon's print time start here when their page is current."""
        super().showEvent(ev)
        k = self.current_kind()
        if k in ("pad", "wavy"):
            self._shape_timer_start()
        elif k == "joint":
            self._jc_timer.start()

    def _shape_estimate_start(self) -> None:
        if not self.isVisible():                  # computed when the card is first shown (showEvent restarts it)
            return
        key = self._shape_params_key()
        if key is None:
            return
        if key in self._shape_est:
            self._show_shape_estimate(key)
            return
        if self._shape_future is not None and self._shape_key == key:
            return
        prm = self.params()
        self._shape_future = _estimate_pool().submit(shape_estimate, key[0], prm, self._prof, int(self._passes))
        self._shape_key = key
        self._shape_poll.start()

    def _shape_estimate_poll(self) -> None:
        f = self._shape_future
        if f is None or not f.done():
            return
        self._shape_poll.stop()
        self._shape_future = None
        try:
            self._shape_est[self._shape_key] = f.result() or {}
        except Exception:
            self._shape_est[self._shape_key] = {}
        self._show_shape_estimate(self._shape_key)
        if self._shape_params_key() != self._shape_key:
            self._shape_timer.start()

    def shape_estimate_now(self) -> dict:
        """Tests / demos: the live line for the values on screen, synchronously."""
        key = self._shape_params_key()
        if key is None:
            return {}
        if key not in self._shape_est:
            self._shape_est[key] = shape_estimate(key[0], self.params(), self._prof, int(self._passes))
        self._show_shape_estimate(key)
        return self._shape_est[key]

    def _show_shape_estimate(self, key) -> None:
        if key != self._shape_params_key():
            return
        kind = key[0]
        est = self._shape_est.get(key) or {}
        lbl = self._est_lbl.get(kind)
        if lbl is None:
            return
        if est.get("name") and self._name_auto.get(kind) and self._names[kind].text() != est["name"]:
            self._names[kind].setText(est["name"])         # the generator's own naming convention
            self._check_name(kind)
        bits = []
        if est.get("features") is not None:
            bits.append(f"{est['features']:,} features")
        if est.get("seconds"):
            bits.append(f"{fmt_minutes(est['seconds'])} of printing (est.)")
        cov = est.get("coverage")
        # v1.3 fix round (2026-11-07): the pad's coverage is its chip's (said once, one line each)
        if cov and not cov.get("error") and kind != "pad":
            gap = float(cov.get("largest_gap_um") or 0.0)
            bits.append(f"Coverage {cov['coverage']:.1%}" + (f" · largest gap {gap:,.0f} µm" if gap > 0 else
                                                              " · no gaps"))
        if est.get("error"):
            bits = [est["error"]]
        lbl.setText(" · ".join(bits))
        lbl.setVisible(bool(bits))
        if kind == "pad" and cov:                         # the coverage chip follows the layers too
            self.set_coverage(cov)

    def _kind_picked(self, key: str) -> None:
        self.stack.setCurrentIndex(KINDS.index(key))
        self.set_title(f"Structure · {KIND_LABELS[key]}")
        joint = key == "joint"
        self.coupon_box.setVisible(key == "coupon" or (joint and self._jc is not None))
        self.cp_head.setText("MEASURE THE JOINTS, THEN FIT" if joint else "MEASURE, THEN FIT")
        self.layer_from_row.setVisible(not joint)
        if (self.coupon or {}).get("joint", False) != joint:
            self.set_coupon(None)                 # the other coupon's sheet / map never stay on this page
        self.error.hide()
        if joint:
            self._joint_note()
            self._jc_timer.start()
        if key in ("pad", "wavy"):
            self._shape_timer_start()
        if key == "lattice":
            self.lattice.refresh()
        self.changed.emit()

    # ------------------------------------------------------------------ the joint coupon
    def _joint_edited(self) -> None:
        self._joint_note()
        self._jc_timer.start()
        self._edited()

    def _jc_preset_picked(self, i: int) -> None:
        pid = self.jc_preset.itemData(i)
        if str(pid) != str(self.nozzle):
            self.presetRequested.emit(pid)           # the window changes the header; set_context brings it back here

    def _joint_note(self) -> None:
        pid = str(self.jc_preset.currentData() or "")
        own = str(self.nozzle) == pid
        prof = self._jc_prof if own else None
        vals = ""
        if prof is not None:
            vals = (f" (arc diameter {float(prof.arc_diameter_um):g} µm · layer {float(prof.layer_height_um):g} µm · critical "
                    f"{float(prof.critical_angle_deg):g}°)")
        self.jc_note.setText(f"Built on {pid}, like the command line — not the header's preset." if not own else
                             f"Built on {pid} with the values in the header — the active profile.")
        self.jc_note.setToolTip(f"Built on {pid} with the values in the header{vals}." if own else "")   # v1.3
        est = self._jc_est.get(self._joint_key()) or {}
        lay = self.jc_layout.currentData()
        other = "grid" if lay == "sweep" else "sweep"
        if est.get(lay):
            self.jc_time.setText(f"{est[lay]} of printing" + (f" · {other} {est[other]}" if est.get(other) else "")
                                 + " (est.)")
        else:
            self.jc_time.setText("")
        self.jc_time.setVisible(bool(self.jc_time.text()))

    def _joint_key(self) -> tuple:
        return (str(self.jc_preset.currentData()), self.jc_angles.text(), self.jc_gaps.text(), self.jc_struts.text(),
                int(self.jc_tongue.value() or 10), str(self.nozzle),
                H.profile_key(self._jc_prof) if self._jc_prof is not None and
                str(self.nozzle) == str(self.jc_preset.currentData()) else None)

    def _joint_estimate(self) -> None:
        """Both layouts' print time, in a worker thread (≈ 2 s on the grid; never on the UI thread)."""
        if self._jc is None or self.current_kind() != "joint" or not self.isVisible():
            return
        key = self._joint_key()
        if key in self._jc_est or (self._jc_future is not None and self._jc_future_key == key):
            self._joint_note()
            return
        self._jc_future = _estimate_pool().submit(joint_estimate, self.jc_preset.currentData(), self._jc_prof,
                                                  self.jc_angles.text(), self.jc_gaps.text(), self.jc_struts.text(),
                                                  int(self.jc_tongue.value() or 10))
        self._jc_future_key = key
        self._jc_poll.start()

    def _joint_poll(self) -> None:
        f = self._jc_future
        if f is None or not f.done():
            return
        self._jc_poll.stop()
        self._jc_future = None
        try:
            self._jc_est[self._jc_future_key] = f.result() or {}
        except Exception:
            self._jc_est[self._jc_future_key] = {}
        self._joint_note()
        if self._joint_key() != self._jc_future_key:
            self._jc_timer.start()

    def joint_estimate_now(self) -> dict:
        """Tests / demos: the estimate for the values on screen, synchronously."""
        key = self._joint_key()
        if key not in self._jc_est:
            self._jc_est[key] = joint_estimate(self.jc_preset.currentData(), self._jc_prof, self.jc_angles.text(),
                                               self.jc_gaps.text(), self.jc_struts.text(),
                                               int(self.jc_tongue.value() or 10))
        self._joint_note()
        return self._jc_est[key]

    def _pitch_mode(self, mode: str) -> None:
        self.pad_pitch.setEnabled(mode == "value")
        self.pad_pitch.setToolTip("A pitch you type (µm per turn)" if mode == "value" else
                                  "Pick Value to type a pitch")
        self._cov_ok = False
        self.pad_cov.hide()
        self._edited()

    def set_coverage(self, cov: Optional[dict]) -> None:
        """The pad's coverage chip (preview.coverage of layer 0), one line: "Coverage 100.0% · no gaps", with the
        auto pitch "Pitch 46.8 µm · 100.0% covered" / "Pitch 46.8 µm · 98.1% · gap 45 µm" (v1.3 fix round,
        2026-11-07: the card's width; the whole sentence is the tooltip)."""
        self._cov_ok = bool(cov)
        if not cov:
            self.pad_cov.hide()
            return
        pitch = cov.get("pitch") or {}
        head = f"Pitch {float(pitch['pitch_mm']) * 1000:,.1f} µm · " if pitch.get("pitch_mm") else ""
        whole = ""
        if cov.get("error"):
            self.pad_cov.setText(head + cov["error"].capitalize())
            set_prop(self.pad_cov, "status", "info")
        else:
            gap = float(cov.get("largest_gap_um") or 0.0)
            whole = f"Coverage {cov['coverage']:.1%}" + (f" · largest gap {gap:,.0f} µm" if gap > 0 else " · no gaps")
            if not head:
                self.pad_cov.setText(whole)
            else:
                self.pad_cov.setText(head + (f"{cov['coverage']:.1%} · gap {gap:,.0f} µm" if gap > 0 else
                                             f"{cov['coverage']:.1%} covered"))
            set_prop(self.pad_cov, "status", "warn" if gap > 0 else "ok")
        tip = ("What the pad deposits against its disc (preview.coverage: beads at the printed width, est.) — gaps red, "
               "spill amber in Layer 2D's Print mode.")
        if whole:
            tip = f"{whole}.\n\n{tip}"
        if pitch:
            from ..generators import pitch_text
            try:
                tip = A.ui_marks(pitch_text(pitch).replace(" um", " µm")) + ".\n\n" + tip
            except Exception:
                pass
        self.pad_cov.setToolTip(tip)
        self.pad_cov.setVisible(not getattr(self, "_cov_elsewhere", False))

    def set_coverage_elsewhere(self, on: bool) -> None:
        """v1.3 fix round (2026-11-07): True while Layer 2D's print mode shows the coverage chip — the card's own chip
        hides (the coverage said once on the screen); False shows it again."""
        self._cov_elsewhere = bool(on)
        self.pad_cov.setVisible(getattr(self, "_cov_ok", False) and not self._cov_elsewhere)

    def _name_typed(self, kind: str) -> None:
        self._name_auto[kind] = False
        self._check_name(kind)
        self.changed.emit()

    def _edited(self) -> None:
        self._sync_base_pad_rows()
        self._auto_names()
        if self.current_kind() in ("pad", "wavy"):
            est = self._est_lbl.get(self.current_kind())
            if est is not None and self._shape_params_key() not in self._shape_est:
                est.hide()                            # an edit: the line waits for the new estimate (never stale)
            self._shape_timer_start()
        self.changed.emit()

    def _auto_names(self) -> None:
        """The Streamlit default names follow the diameter and the passes until you type a name."""
        if self._name_auto.get("pad"):
            self._names["pad"].setText(f"Pad_2D_{int(self.pad_d.value() or 0)}mm_x{self._passes}")
        if self._name_auto.get("wavy"):
            self._names["wavy"].setText(f"WavyWall_{int(self.wavy_d.value() or 0)}mm_x{self._passes}")

    def _check_name(self, kind: str) -> None:
        e = self._names[kind]
        probs = validate_name(e.text())
        set_prop(e, "invalid", "true" if probs else "false")
        e.setToolTip("; ".join(probs) if probs else "The AutoCAD command and the file names.")

    def set_context(self, prof, passes: int, nozzle) -> None:
        """Settings changed: the passes enter the default names; the coupon's angle sweep follows the preset."""
        self._passes = max(1, int(passes))
        self.nozzle = nozzle
        self._jc_prof = prof
        self._prof = prof
        i = self.jc_preset.findData(str(nozzle)) if nozzle is not None else -1
        if i >= 0 and i != self.jc_preset.currentIndex():      # v1.1 A2: the page follows the header's preset
            self.jc_preset.blockSignals(True)
            self.jc_preset.setCurrentIndex(i)
            self.jc_preset.blockSignals(False)
        self._sync_layers()
        self._auto_names()
        self._joint_note()
        if prof is not self.lattice._prof:
            self.lattice.set_profile(prof)          # the live limits follow the active profile (θc, layer height)
        if prof is not None:
            sweep = _j(coupon_sweep(prof))
            if sweep != self._sweep_default:            # Streamlit keyed the box on the sweep → it restarts
                self._sweep_default = sweep
                self.cp_angles.setText(sweep)

    def current_kind(self) -> str:
        return self.kind.current()

    def params(self) -> dict:
        k = self.current_kind()
        if k == "pad":
            d = dict(d=float(self.pad_d.value()), pitch=float(self.pad_pitch.value()), name=self._names["pad"].text(),
                     pitch_mode=self.pitch_mode.current(), layers=int(self._passes))
            if self._rot_kw is not None and self.pad_rot.value() is not None:
                d["rotate"] = float(self.pad_rot.value())
            return d
        if k == "wavy":
            return dict(d=float(self.wavy_d.value()), ys=float(self.wavy_ys.value()), xs=float(self.wavy_xs.value()),
                        name=self._names["wavy"].text(), trim=bool(self.wavy_trim.isChecked()),
                        layers=int(self._passes), **self._base_pad_params("wavy"))
        if k == "grid":
            return dict(layers=int(self.grid_layers.value()), gap=float(self.grid_gap.value()),
                        rows=int(self.grid_rows.value()), angles=self.grid_angles.text(),
                        name=self._names["grid"].text(), **self._base_pad_params("grid"))
        if k == "lattice":
            return self.lattice.params()
        if k == "joint":
            return dict(angles=self.jc_angles.text(), gaps=self.jc_gaps.text(), struts=self.jc_struts.text(),
                        name=self._names["joint"].text(), preset=self.jc_preset.currentData(),
                        layout=self.jc_layout.currentData(), tongue=int(self.jc_tongue.value() or 10))
        d = dict(walls=self.cp_walls.text(), pillars=self.cp_pillars.text(), pads=self.cp_pads.text(),
                 gaps=self.cp_gaps.text(), angles=self.cp_angles.text(), name=self._names["coupon"].text())
        if self.cp_pitches is not None:
            d["pitches"] = self.cp_pitches.text()
        if self.cp_revision.currentData() == 2:          # revision 1 (the default) adds nothing
            d["revision"] = 2
        return d

    def _coupon_revision_changed(self, _i: int = 0) -> None:
        """Coupon revision 2: its own wall and pillar ladders where the fields still hold the other revision's
        defaults (a typed list is kept), and no angle field (revision 2 sweeps lean steps per layer)."""
        from ..calibration import DEFAULTS, REV2_DEFAULTS
        rev2 = self.cp_revision.currentData() == 2
        for field, key in ((self.cp_walls, "wall_layers"), (self.cp_pillars, "pillar_drops")):
            old, new = (DEFAULTS[key], REV2_DEFAULTS[key]) if rev2 else (REV2_DEFAULTS[key], DEFAULTS[key])
            if field.text().replace(" ", "") == _j(old).replace(" ", ""):
                field.setText(_j(new))
        self.cp_angles.setEnabled(not rev2)
        self._edited()

    def invalid_reason(self) -> Optional[str]:
        if self.current_kind() == "joint" and self._jc is None:
            return "The joint coupon is not in this build (ajslice.joint_coupon is missing)."
        if self.current_kind() == "lattice":
            return self.lattice.invalid_reason()
        w = self.stack.currentWidget()
        off = {id(f) for box, f, _row in self._base_pad_fields().values() if not box.isChecked()}
        for f in w.findChildren(NumberField):
            if not f.isValid() and id(f) not in off:          # 1.9: a hidden pad row (switch off) never blocks
                return f.message()
        return None

    def show_error(self, text: Optional[str]) -> None:
        self.error.set("fail", A.esc(text or ""))
        self.error.setVisible(bool(text))

    # ------------------------------------------------------------------ the coupon
    def set_coupon(self, cp: Optional[dict]) -> None:
        self.coupon = cp
        if cp:
            self.cp_caption.setText(f"{cp['n']} features to measure.")
            self.cp_caption.setToolTip("Measure them with SEM / Keyence; the .lsp is in Export. Fill the sheet's "
                                       "measured column (µm, °, yes / no) and load it under Fit a measured preset.")
            pm = QPixmap()
            pm.loadFromData(cp["map"])
            self._map_pm = pm
            self.map_view.setPixmap(pm.scaledToWidth(min(280, pm.width()), Qt.TransformationMode.SmoothTransformation))
            bg = pm.toImage().pixelColor(2, 2) if not pm.isNull() else QColor("#000000")
            self.map_frame.setStyleSheet(f'QFrame[role="figure"] {{ background: {bg.name()}; border-radius: 6px; }}'
                                         f'QLabel[role="caption"] {{ color: {_on(bg)}; }}')
            self.map_frame.show()
            if self._map_sheet is not None:
                self._map_sheet.set_image(pm, cp["name"])
        else:
            self._map_pm = None
            self.map_frame.hide()
        self.b_sheet.setEnabled(bool(cp))
        self.b_map.setEnabled(bool(cp))
        self.cp_files_row.setVisible(bool(cp))          # v1.4 (R09): offered after Generate, not before
        if cp:
            self.b_sheet.setToolTip(f"Save {cp['name']}_measurements.csv — one row per measurement")
            self.b_map.setToolTip(f"Save {cp['name']}_map.png — which feature is where")
        else:
            self.cp_caption.setText("Generate first, or load a filled sheet below.")
            self.b_sheet.setToolTip("Generate the coupon first — then save its measurement sheet.")
            self.b_map.setToolTip("Generate the coupon first — then save its feature map.")

    def open_map(self) -> None:
        """The feature map in a sheet, fitted to the window (or at 100 %, scrollable)."""
        cp = self.coupon
        if not cp or self._map_pm is None:
            return
        host = self.window().centralWidget() if hasattr(self.window(), "centralWidget") else self.window()
        if self._map_sheet is None:
            from .sheets import ImageSheet
            self._map_sheet = ImageSheet(host, "Feature map", save=self._save_map,
                                         subtitle="Which feature is where on the coupon — the PNG Save map… writes.")
        self._map_sheet.set_image(self._map_pm, cp["name"])
        self._map_sheet.open_sheet()

    def _save_sheet(self) -> None:
        cp = self.coupon
        if cp:
            self._save(cp["csv"].encode("utf-8"), f"{cp['name']}_measurements.csv", "CSV (*.csv)", "coupon")

    def _save_map(self) -> None:
        cp = self.coupon
        if cp:
            self._save(cp["map"], f"{cp['name']}_map.png", "PNG image (*.png)", "coupon")

    def _load_sheet(self) -> None:
        p = self._open("Load the filled measurement sheet", "CSV (*.csv)", "coupon")
        if not p:
            return
        self.load_sheet_path(p)

    def load_sheet_path(self, p, *, fit: bool = False) -> None:
        """A filled sheet into *Fit a measured preset* (v1.1 G2: also the sheet Calibrate from images wrote); `fit`:
        run the fit at once."""
        self._clear_fit()
        try:
            self._sheet_text = Path(p).read_bytes().decode("utf-8-sig")
        except Exception as exc:                # the label names the file that failed; Fit waits
            self._sheet_text = None
            self.sheet_name.setText(f"{Path(p).name} — unreadable")
            self.sheet_name.setToolTip(str(p))
            self.b_fit.setEnabled(False)
            self.b_fit.setToolTip(f"{Path(p).name} could not be read — load a filled sheet (UTF-8 CSV) first")
            self.fit_error.set("fail", A.esc(f"cannot read {Path(p).name}: {exc}"))
            self.fit_error.show()
            self.fit_sec.set_expanded(True)
            return
        self.sheet_name.setText(Path(p).name)
        self.sheet_name.setToolTip(str(p))
        self.fit_sec.set_expanded(True)              # a sheet was loaded: the fit is what comes next
        self.b_fit.setEnabled(True)
        self.b_fit.setToolTip("calibration.fit → the values + a measured preset entry")
        self.fit_error.hide()
        if fit:
            self._fit()

    def _clear_fit(self) -> None:
        """A new sheet: the previous fit's lines and preset no longer apply."""
        clear_layout(self.fit_lines)
        self._fit_result = None
        self.b_preset.hide()
        self.fit_use.hide()

    def _fit(self) -> None:
        from ..calibration import fit, preset_table
        if self._sheet_text is None:
            return
        clear_layout(self.fit_lines)
        if self.current_kind() == "joint":
            self._fit_joint()
            return
        tp = self._fit_table_path()                 # v1.1 G4: the active table + your presets (a user preset base)
        try:
            res = fit(self._sheet_text)
            pid = self.pid.text().strip() or "300-measured"
            table = preset_table(res, self.nozzle or 300, preset_id=pid, ink=self.ink.text().strip(),
                                 layer_from=self.layer_from.currentText(), table_path=tp)
            from ..model import saved_preset_table            # 1.9: readable by 1.8.3 too
            self._fit_result = (res.lines(), json.dumps(saved_preset_table(table), indent=1, ensure_ascii=False),
                                self.pid.text().strip())
        except Exception as exc:                    # a sheet that is not one: one clean line
            self._fit_result = None
            self.fit_error.set("fail", A.esc(f"Not a measurement sheet: {exc.__class__.__name__}: {exc}"))
            self.fit_error.show()
            self.b_preset.hide()
            self.fit_use.hide()
            return
        finally:
            if tp:
                Path(tp).unlink(missing_ok=True)
        self.fit_error.hide()
        lines, _, pid_ = self._fit_result
        for ln in lines:
            self.fit_lines.addWidget(StatusLine("info", A.esc(ln), small=True))
        self.b_preset.show()
        # v1.6.0 (UI review UI-22): the fit is saved in the preset library (the line above); nothing to set by hand
        self.fit_use.setText("The arc diameter is not fitted: check it in Settings before you slice with this "
                             "preset.")
        self.fit_use.show()
        self.fitted.emit("coupon")                  # v1.1 G4: → the next version of the preset in your library

    def _fit_joint(self) -> None:
        """The joint coupon's fit (`fit_joint`): the smallest open gap and the longest standing arch →
        a preset table with them on the preset the coupon was built on (`joint_min_gap_um`, `joint_max_span_um`;
        B4's `joint_preset_table`, the table `gen joint-coupon --fit` writes)."""
        import csv
        import io
        jc = self._jc
        try:
            fn = jc.fit_joint
            try:
                res = fn(self._sheet_text)
            except (TypeError, AttributeError, KeyError):
                res = fn(list(csv.DictReader(io.StringIO(self._sheet_text))))
            res = dict(res if isinstance(res, dict) else vars(res))
            vals = {k: res.get(k) for k in ("joint_min_gap_um", "joint_max_span_um", "joint_fit_um")}
            pid = self.pid.text().strip() or "300-measured"
            base = (self.coupon or {}).get("preset") or self.nozzle or 300   # the preset the coupon was built on
            if callable(getattr(jc, "joint_preset_table", None)):   # the table `gen joint-coupon --fit` writes
                tp = self._fit_table_path()         # v1.1 G4: the active table + your presets
                try:
                    table = jc.joint_preset_table(vals, base, preset_id=pid, ink=self.ink.text().strip(),
                                                  **({"table_path": tp} if tp else {}))
                finally:
                    if tp:
                        Path(tp).unlink(missing_ok=True)
            elif callable(getattr(jc, "preset_table", None)):
                table = jc.preset_table(res, base, preset_id=pid, ink=self.ink.text().strip())
            else:
                from ..model import NOZZLE_PRESETS
                presets = {str(k): dict(v) for k, v in NOZZLE_PRESETS.items()}
                entry = dict(presets.get(str(base), {}))
                notes = dict(entry.get("notes") or {})
                for k, v in vals.items():
                    if v is not None:
                        entry[k] = float(v)
                        notes[k] = "measured: joint coupon (ajslice.joint_coupon.fit_joint)"
                entry["notes"] = notes
                if self.ink.text().strip():
                    entry["label"] = f"{entry.get('label', pid)} — {self.ink.text().strip()}"
                presets[pid] = entry
                table = {"presets": presets}
            lines = [f"{k.replace('_um', '').replace('_', ' ')}: {v:g} µm (measured)" if v is not None else
                     f"{k}: not found on the sheet" for k, v in vals.items()]
            from ..model import saved_preset_table            # 1.9: readable by 1.8.3 too
            self._fit_result = (lines, json.dumps(saved_preset_table(table), indent=1, ensure_ascii=False, default=str),
                                pid)
        except Exception as exc:
            self._fit_result = None
            self.fit_error.set("fail", A.esc(f"Not a joint measurement sheet: {exc.__class__.__name__}: {exc}"))
            self.fit_error.show()
            self.b_preset.hide()
            self.fit_use.hide()
            return
        self.fit_error.hide()
        for ln in self._fit_result[0]:
            self.fit_lines.addWidget(StatusLine("info", A.esc(ln), small=True))
        self.b_preset.show()
        self.fit_use.setText("The optimizer's joints use this preset's gap and arch span once you pick it.")  # (UI-22)
        self.fit_use.show()
        self.fitted.emit("joint")                   # v1.1 G4: → the next version of the preset in your library

    # v1.1 G4: the preset library gives the fit a table with your presets in it (None = the active table file)
    fit_table_source = None                         # Callable[[], Optional[Path]] — set by the window

    def _fit_table_path(self):
        fn = self.fit_table_source
        try:
            got = fn() if callable(fn) else None
            return str(got) if got else None
        except Exception:
            return None

    def _save_preset(self) -> None:
        if self._fit_result:
            self._save(self._fit_result[1].encode("utf-8"), "my_nozzles.json", "JSON (*.json)", "preset")

    def fit_result(self) -> Optional[tuple]:
        return self._fit_result
