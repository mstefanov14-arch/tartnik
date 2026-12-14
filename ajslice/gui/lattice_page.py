"""
ajslice.gui.lattice_page — the Parametric page's *Lattice* kind (v1.1 Phase 2; docs/LATTICE.md,
docs/GUI.md "v1.1 Phase 2").

The parametric build section builds lattice structures; struts lean at the critical angle or MORE (40° means 40° or
steeper); the user specifies the cells, with a warning about the overall print time that results.

* The families are `lattice.OFFERED_KINDS` (pillar-strut, truss, cellular — log-pile is not offered since
  v1.1), each card built from `lattice.lattice_params(kind)` with its own defaults passed EXPLICITLY (the frozen
  signature's `cell_shape="hex"` would give a truss a hex grid).
* Live hints from `lattice.lattice_limits(kind, profile, **params)`: the minimum strut angle (= the active critical
  angle), the tier height, the minimum wall, the footprint. A value `lattice()` would refuse shows its message in plain
  words with the nearest valid value (`ui.plain.lattice_limit_text`), under its field; Generate waits. Nothing is
  clamped.
* Before Generate: the height ("≈ H µm tall at h µm per layer"), the predicted features and the overall print time
  (ours), in a worker thread; amber above 1 h of printing (`lattice.LONG_PRINT_WARN_S`, [ASSUMED]). Large sizes are never capped or
  blocked.
* Generate (`generate_lattice`, the window runs it on a cancellable thread): `lattice.lattice(…)` then the lattice's
  own self-check `lattice.check_lattice(plan)` — never `run_all_checks`, which drops the SUPPORT flags. The
  name is the generator's (e.g. Lattice_PS_X_Hex_300um_5x5x1_D1p2mm_Pad) unless you type one.

The estimate of a strut family replays the generator's column steps (its private `_Grid`, `_build_struts`,
`_dedupe_drops`, `_trim_cols`, `_ground`, `_columns`: ~0.8 s for the default 10 × 10 instead of ~17 s / 355 MB) and
falls back to `lattice()` itself when those change; the cellular family runs `lattice()` (~2–3 s). The cap's layers are
counted only by Generate. Every number is ajslice's own (ours).

1.4 (docs/LATTICE.md §8):
* the page opens on the simple builder (`gui.lattice_builder.SimpleBuilder`): unit cell, critical angle, pillar
  diameter, pitch / height / footprint sliders and a live side / top preview; a value the generator would refuse
  snaps to the nearest buildable one with one line saying why. It writes the full card's values, which sit under
  *Advanced* (collapsed) with their old behaviour (a refused value is shown under its field, nothing clamped);
* *High surface area build*: the preset is offered once the box is ticked; *Battery check* is offered for every
  family — a cell the computed table does not hold (pillar-strut node / pyramid, octet) gets its transport from the
  diffusion map — and a line under it says what it does next (it generates the lattice first when needed: the shell).
"""
from __future__ import annotations

import inspect
import logging
import math
import re
from typing import Any, Optional

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QDialog, QLineEdit, QPushButton, QVBoxLayout, QWidget

from .. import lattice as L
from ..rules.constraints import validate_name
from ..services import helpers as H
from ..services import plain as P
from .lattice_builder import SimpleBuilder
from .widgets import (Banner, CollapsibleSection, CurrentStack, KeyValueList, NumberField, ParamRow, StatusLine, label,
                      set_prop)

log = logging.getLogger("ajslice.gui")

#: an overall print time above this is shown in amber (a warning about the overall print time):
#: `lattice.LONG_PRINT_WARN_S` (1 h, [ASSUMED]) — the same threshold as the plan header and the CLI
LONG_PRINT_S = float(getattr(L, "LONG_PRINT_WARN_S", 3600.0))
#: the strut families (pillars / struts / nodes = drop columns) — the others are trace families
STRUT_KINDS = ("pillar_strut", "truss")
#: rows that open the card (what the lattice IS), rows at its end (the electrode options), rows folded under "More"
FIRST = ("cell", "cell_shape")
TAIL = ("trim_dia_um", "base_pad", "pad_layers", "cap", "cap_layers")
MORE = ("strut_drops", "pillar_drops", "node")
#: rows shown only while their switch is on
DEPENDS = {"pad_layers": "base_pad", "cap_layers": "cap"}
#: plain names of the choices
CHOICE_TEXT = {"node": "Node", "diamond": "Diamond", "x": "X — crossing struts",
               "pyramid": "Pyramid", "bcc": "BCC", "octet": "Octet", "hex": "Hex",
               "square": "Square", "triangle": "Triangle", "plain": "Plain", "overlap": "Overlap"}
#: NumberField step / decimals per unit
_STEP = {"µm": (10.0, 1), "°": (1.0, 2), "drops": (1.0, 0), "": (1.0, 0)}
#: 1.4: the card's labels in plain words (the generator's own labels stay for the command line);
#: {name: label} or {name: {family: label}}
LABELS = {"cell_um": {"pillar_strut": "Pitch (pillar to pillar)", "truss": "Pitch (cell width)",
                      "cellular": "Pitch (cell width)"},
          "nz": "Tiers (cells stacked)", "strut_angle_deg": "Strut angle, at least", "trim_dia_um": "Trim to a disc"}


def card_label(kind: str, p: dict) -> str:
    lab = LABELS.get(p["name"])
    if isinstance(lab, dict):
        lab = lab.get(kind)
    return lab or p["label"]


# --------------------------------------------------------------------------- #
# Qt-free helpers
# --------------------------------------------------------------------------- #
def offered_kinds() -> tuple[str, ...]:
    """The families the page offers: `lattice.OFFERED_KINDS` (master), else every kind but log-pile;
    log-pile is never shown in v1.1."""
    kinds = getattr(L, "OFFERED_KINDS", None) or tuple(k for k in L.LATTICE_KINDS if k != "logpile")
    return tuple(k for k in kinds if k in L.LATTICE_KINDS and k != "logpile")


def family_params(kind: str) -> list[dict]:
    """`lattice.lattice_params(kind)` without the name (the page has one Name row)."""
    return [p for p in L.lattice_params(kind) if p["name"] != "name"]


def family_defaults(kind: str) -> dict:
    return {p["name"]: p["default"] for p in family_params(kind)}


def _signature_keywords() -> set:
    try:
        return {n for n, p in inspect.signature(L.lattice).parameters.items()
                if p.kind is inspect.Parameter.KEYWORD_ONLY}
    except (TypeError, ValueError):
        return {"cell_um", "nx", "ny", "nz", "height_um", "strut_angle_deg", "strut_drops", "node", "base_pad", "cap",
                "trim_dia_um", "wall_um", "cell_shape", "name"}


def lattice_kwargs(kind: str, values: dict, name: Optional[str] = None) -> dict:
    """The keywords of `lattice(kind, profile, **kw)`: EVERY family parameter, the card's value or else its
    `lattice_params` default (so a truss gets its square grid, never the signature's hex). A derived value (None) goes
    as None to a signature keyword and is left out of `**opts` (the generator then derives it); `name` None = the
    generator's own name."""
    sig = _signature_keywords()
    out: dict = {}
    for p in family_params(kind):
        n = p["name"]
        v = values.get(n, p["default"])
        if v is not None and p["type"] == "int":
            v = int(round(float(v)))
        elif v is not None and p["type"] == "float":
            v = float(v)
        elif p["type"] == "bool":
            v = bool(v)
        if n in sig or v is not None:
            out[n] = v
    if kind == "cellular":                     # the walls take the layer count; a typed height becomes layers
        out["height_um"] = None
    out["name"] = name or None
    return out


def lattice_limits(kind: str, prof: Any, values: dict) -> dict:
    """`lattice.lattice_limits` at these values (raises ValueError as the generator would)."""
    kw = lattice_kwargs(kind, values)
    kw.pop("name", None)
    return L.lattice_limits(kind, prof, **kw)


def body_layers(kind: str, prof: Any, values: dict, lim: Optional[dict] = None) -> Optional[int]:
    """Layers of the lattice as `lattice()` builds it, pad included, cap excluded (it grows until it closes)."""
    dz = float(prof.layer_height_um)
    kw = lattice_kwargs(kind, values)
    pad = int(kw.get("pad_layers") or 4) if kw.get("base_pad") else 0
    if kind in STRUT_KINDS:
        if kw.get("height_um"):
            return pad + int(round(float(kw["height_um"]) / dz))
        if lim is None:
            try:
                lim = lattice_limits(kind, prof, values)
            except ValueError:
                return None
        return pad + int(kw.get("nz") or 1) * int(lim["tier_layers"]) + 1
    n = kw.get("layers")
    return pad + int(n if n else 20)


def height_text(n_layers: Optional[int], prof: Any, cap: bool = False) -> str:
    """"≈ 338 µm tall at 2 µm per layer · 169 layers" (+ the cap) — the layer-height estimate, [ASSUMED] as in the
    settings."""
    if n_layers is None or prof is None:
        return ""
    h = float(prof.layer_height_um)
    return (f"≈ {n_layers * h:,.4g} µm tall at {h:g} µm per layer · {n_layers:,} layer{'s' if n_layers != 1 else ''}"
            + (" + the cap (its layers are counted by Generate)" if cap else ""))


def field_line(pr: P.LimitText) -> str:
    """v1.3 fix round (2026-11-07): the refused value's message under its own field, short — "Min 40° (critical
    angle)", "Nearest valid: height ≥ 338 µm" — the action bar's gate says the whole sentence (said once)."""
    m = re.match(r"Struts must lean at the critical angle \(([\d.]+)°\)", pr.text)
    if m:
        return f"Min {m.group(1)}° (critical angle)"
    if pr.nearest:
        return pr.line()[len(pr.text):].strip()
    return pr.line()


def problem(kind: str, prof: Any, values: dict) -> Optional[P.LimitText]:
    """What `lattice()` would refuse at these values, found without building it (lattice_limits + the tier height + the
    wall + the trim coverage) — None when nothing is known to be refused; the estimate finds the rest."""
    if prof is None:
        return None
    try:
        lim = lattice_limits(kind, prof, values)
    except ValueError as exc:
        return P.lattice_limit_text(str(exc))
    kw = lattice_kwargs(kind, values)
    dz = float(prof.layer_height_um)
    if kind in STRUT_KINDS and kw.get("height_um"):
        h = float(kw["height_um"])
        hl = int(round(h / dz)) - 1
        if hl < 1:
            return P.lattice_limit_text(f"height {h:g} µm is less than two layers of {dz:g} µm")
        nz, need = int(kw.get("nz") or 1), int(lim["tier_layers"])
        if hl < need * nz:
            max_nz = hl // need
            what = (kw.get("cell") or L.CELL_TYPES[kind][0])
            return P.lattice_limit_text(
                f"height {(hl + 1) * dz:g} µm is too low for {nz} tier(s) of {what} cells: each tier needs ≥ {need} "
                f"layers ({need * dz:g} µm) for its struts to reach the next node at the strut angle — nearest valid: "
                f"height ≥ {(need * nz + 1) * dz:g} µm" + (f", or nz ≤ {max_nz}" if max_nz >= 1 else "")
                + ", or a smaller cell")
    if kind == "cellular":
        lw = float(lim.get("line_width_um") or prof.line_width_um)
        w = kw.get("wall_um")
        if w is not None and float(w) < lw - 1e-9:
            return P.lattice_limit_text(f"wall {float(w):g} µm is thinner than one printed trace ({lw:g} µm line "
                                        f"width) — nearest valid: {lw:g} µm")
        need = lim.get("trim_min_cells")
        if need and (int(kw["nx"]) < need or int(kw["ny"]) < need):
            return P.lattice_limit_text(
                f"the {kw['nx']} x {kw['ny']} grid does not cover the {float(kw['trim_dia_um']):g} µm trim circle: "
                f"the rim would stand apart from the cells — nearest valid: nx ≥ {need} and ny ≥ {need} (or a smaller "
                "trim circle)")
    return None


def print_time(plan: Any, cancel_token: Any = None) -> dict:
    """{"seconds", "text", "features", "warn", "basis"} — `lattice.print_time_estimate` (deposition + travel
    + shutter cycles, as the app's print-time tile; ours), so the card, the plan header and the CLI agree; the same
    numbers from `pipeline.print_time_block` in a build without it. `cancel_token` (1.9): checked before the time."""
    fn = getattr(L, "print_time_estimate", None)
    try:
        if callable(fn):
            return dict(fn(plan) if cancel_token is None else fn(plan, cancel=cancel_token))
        from ..lisp.order import plan_travel
        from ..pipeline import print_time_block
        pt = print_time_block(plan, travel=plan_travel(plan))
        sec = pt.get("total_seconds") or pt.get("seconds")
        return {"seconds": sec, "text": pt.get("total_text") or "", "features": int(plan.predicted_features()),
                "warn": None, "basis": pt.get("basis_total") or pt.get("basis")}
    except Exception:
        log.debug("lattice print time", exc_info=True)
        return {"seconds": None, "text": "", "features": int(plan.predicted_features()), "warn": None, "basis": None}


def _timed(plan: Any, cancel_token: Any = None) -> dict:
    pt = print_time(plan, cancel_token)
    return dict(features=int(plan.predicted_features()), seconds=pt.get("seconds"), warn=pt.get("warn"),
                basis=pt.get("basis"))


def _replay_columns(kind: str, prof: Any, kw: dict, cancel: Any = None) -> tuple[list, int, str]:
    """The drop columns `lattice()` builds for a strut family (its own steps, without the design / check / metrics):
    (columns, k_base, the generator's default name). Raises ValueError as the generator does. `cancel` (1.9): the
    estimate's token, checked inside the steps as `lattice()` checks it."""
    p = prof
    dz, dz_um = p.layer_height_mm, float(p.layer_height_um)
    ctype = L.canonical_cell(kind, kw.get("cell"))               # v1.2: an old "bcc" is the node cell
    shape = kw.get("cell_shape") or L.CELL_SHAPES[kind][0]
    sd = int(kw.get("strut_drops") or 1)
    pdrops = int(kw.get("pillar_drops") or sd)
    r_s, r_p = sd * p.droplet_mm / 2.0, pdrops * p.droplet_mm / 2.0
    ang, step, _src = L.strut_angle(p, kw.get("strut_angle_deg"))
    a = float(kw["cell_um"]) / 1000.0
    nx, ny, nz = int(kw["nx"]), int(kw["ny"]), int(kw.get("nz") or 1)
    k_base = int(kw.get("pad_layers") or 4) if kw.get("base_pad") else 0
    hl = None
    if kw.get("height_um"):
        hl = int(round(float(kw["height_um"]) / dz_um)) - 1
        if hl < 1:
            raise ValueError(f"height {float(kw['height_um']):g} µm is less than two layers of {dz_um:g} µm")
    g = L._Grid(shape, a, nx, ny)
    res = L._build_struts(kind, ctype, g, k_base=k_base, nz=nz, height_layers=hl, step=step, dz=dz, r_strut=r_s,
                          r_pillar=r_p, node=kw.get("node") or "plain", dz_um=dz_um, cancel=cancel)
    cols = res["cols"]
    L._dedupe_drops(cols, keep_double=(kw.get("node") == "overlap"),
                    step_lim=(p.max_lean_step_um / 1000.0) if p.max_lean_step_um else None, cancel=cancel)
    trim = kw.get("trim_dia_um")
    if trim:
        cols, _cut, _gone = L._trim_cols(cols, float(trim) / 2000.0)
        if not cols:
            raise ValueError(f"trim circle {float(trim):g} µm across leaves nothing of the lattice")
    L._ground(cols, k_base, L._allowed_step_mm(p))         # as `lattice()` grounds them (SUPPORT's step)
    columns = L._columns(cols, cancel=cancel)
    n_layers = max(c.k_end for c in columns)
    name = L._default_name(kind, ctype, shape, float(kw["cell_um"]), nx, ny, nz, n_layers, trim, bool(kw.get("base_pad")),
                           bool(kw.get("cap")))
    return columns, k_base, name


def estimate(kind: str, prof: Any, values: dict, cancel_token: Any = None) -> dict:
    """What Generate will make, before it runs (worker thread): {"features", "seconds" (ours), "n_layers", "name",
    "unit" ("drops" / "features"), "cap_pending", "how"} or {"error": the generator's message}. `cancel_token` (1.9:
    the card's estimate job passes its own): checked between the steps, so an estimate whose values changed stops."""
    from ..model import BuildPlan
    kw = lattice_kwargs(kind, values)
    out: dict = {"unit": "drops" if kind in STRUT_KINDS else "features",
                 "cap_pending": bool(kw.get("cap")) and kind in STRUT_KINDS}
    try:
        if kind in STRUT_KINDS:
            try:
                columns, k_base, name = _replay_columns(kind, prof, kw, cancel_token)
            except (AttributeError, TypeError, KeyError):   # the generator's internals changed: build it for real
                log.info("lattice estimate: the column replay failed — lattice() itself", exc_info=True)
                plan = L.lattice(kind, prof, **kw, cancel=cancel_token)
                out.update(_timed(plan, cancel_token), n_layers=int(plan.n_layers), name=plan.name, how="lattice()",
                           cap_pending=False)
                return out
            paths = []
            if cancel_token is not None:
                cancel_token.check()
            if kw.get("base_pad"):
                from ..generators import pad_2d
                if kw.get("trim_dia_um"):
                    pad_d = float(kw["trim_dia_um"]) / 1000.0
                else:
                    pad_d = 2.0 * max(math.hypot(x, y) + c.radius_mm for c in columns for (_k, x, y) in c.centers)
                pad = pad_2d(pad_d, None, prof, pitch="auto", layers=int(kw.get("pad_layers") or 4), name="LatticePad")
                paths = list(pad.paths)
            plan = BuildPlan(name=name, profile=prof, columns=columns, paths=paths, passes=1, cal_box_mm=None,
                             order="rows")
            n = max([c.k_end for c in columns] + [pf.k + 1 for pf in paths])
            out.update(_timed(plan, cancel_token), n_layers=int(n), name=name,
                       how="the generator's column steps (no design, no check)")
        else:
            plan = L.lattice(kind, prof, **kw, cancel=cancel_token)
            out.update(_timed(plan, cancel_token), n_layers=int(plan.n_layers), name=plan.name, how="lattice()",
                       cap_pending=False)
    except ValueError as exc:
        return {"error": str(exc)}
    return out


def fmt_time(sec: Optional[float]) -> str:
    if not sec:
        return ""
    return f"≈ {sec / 60:,.0f} min" if sec < 5400 else f"≈ {sec / 3600:,.1f} h" if sec < 36000 else \
        f"≈ {sec / 3600:,.0f} h"


def fmt_count(n: int) -> str:
    """127009 → "127k" (the amber line's short count)."""
    return f"{n / 1000:,.0f}k" if n >= 10000 else f"{n:,}"


#: a long print's advice — the line's tooltip (v1.3 fix round, 2026-11-07)
LONG_ADVICE = "Fewer cells, fewer tiers or a smaller trim circle print faster."
#: 1.4: the line under *Battery check* — what it does next (False: not generated yet / True: generated)
BATTERY_NEXT = {False: "Generates this lattice first, then opens Echem.", True: "Opens Echem with this lattice."}
BATTERY_NEXT_TIP = ("The Echem tab works on the generated lattice: its diffusion map, its unit cell (when the "
                    "computed table has it) and the battery check. Generating runs in the background with Cancel.")
#: 1.4: the score panel of a cell the computed table does not hold (its why: `no_table_reason`)
NO_TABLE_TEXT = "From its diffusion map (Echem)"


def no_table_reason(kind: str, values: dict) -> str:
    """Why a cell has no table score (the score row's tooltip) — and where its numbers come from instead."""
    cell = (values or {}).get("cell")
    what = {"pillar_strut": "Pillars with node or pyramid struts are", "truss": "Octet cells are"}.get(
        kind, "This cell is")
    if kind == "pillar_strut" and cell == "x":
        what = "This cell is"
    return (f"{what} not in the computed table (it holds node and diamond trusses, X cells, pillars and walls). The "
            "Echem tab computes the transport from the generated lattice's diffusion map, and the battery check "
            "uses it.")


def estimate_line(est: dict, *, exact: bool = False) -> tuple[str, str]:
    """(severity, text) of the live line: "160 features · ≈ 12 min of printing (ours)"; amber above LONG_PRINT_S (the
    threshold of `lattice.print_time_estimate`, whose `warn` it follows): "≈ 20 h of printing (ours) — 127k drops;
    fewer cells, fewer tiers or a smaller trim circle print faster". `exact` (after Generate): the plan's own time."""
    if not est:
        return "info", ""
    if est.get("error"):
        return "fail", P.lattice_limit_text(est["error"]).line()
    n, sec, unit = int(est.get("features") or 0), est.get("seconds"), est.get("unit", "features")
    cap = " + the cap" if est.get("cap_pending") else ""
    t = fmt_time(sec)
    if exact and t.startswith("≈ "):
        t = "about " + t[2:]
    long_ = bool(est.get("warn")) if "warn" in est else bool(sec and sec > LONG_PRINT_S)
    if long_:
        # v1.3: one line ≤ 100 characters; the full advice (fewer tiers, a smaller trim circle) is the tooltip
        # v1.3 fix round (2026-11-07): one line at the card's width — the advice is all in the tooltip (LONG_ADVICE)
        return "warn", f"{t} of printing (est.){cap} · {fmt_count(n)} {unit}"
    return "info", f"{n:,} {unit}" + (f" · {t} of printing (est.)" if sec else "") + cap


def generate_lattice(kind: str, values: dict, prof: Any, cal: Optional[float], name: Optional[str] = None,
                     *, cancel_token=None) -> dict:
    """Build + check a lattice (worker thread): `lattice.lattice`, which ends with its own self-check
    `lattice.check_lattice` (never `run_all_checks`, which drops the SUPPORT flags). Raises ValueError with the
    generator's message.

    1.9: the self-check runs once — inside `lattice()`. It was run a second time here, on the same columns, paths and
    design (the calibration square, set below, is not read by any check): about half of a Generate's time for the
    same flags. A plan without the check's record (a generator that changed) is still checked here."""
    if cancel_token is not None:
        cancel_token.check()
    try:
        plan = L.lattice(kind, prof, **lattice_kwargs(kind, values, name), cancel=cancel_token)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"{exc.__class__.__name__}: {exc}") from exc
    probs = validate_name(plan.name)
    if probs:
        raise ValueError("; ".join(probs))
    plan.cal_box_mm = cal                         # the settings checkbox decides for every structure
    if cancel_token is not None:
        cancel_token.check()
    if getattr(plan, "lattice_support", None) is None:
        L.check_lattice(plan, cancel=cancel_token)    # no record of the generator's check: the self-check here
    plan.self_check = "lattice.check_lattice"
    if cancel_token is not None:
        cancel_token.check()
    summary, lean = H.plan_summary_for(plan)
    if cancel_token is not None:
        cancel_token.check()
    status = H.plan_status_for(plan)
    kw = lattice_kwargs(kind, values, name)
    key = ("param", "Lattice", kind, plan.name, plan.n_layers, len(plan.columns), len(plan.paths), H.profile_key(prof),
           cal, tuple(sorted((k, str(v)) for k, v in kw.items())))
    return dict(plan=plan, summary=summary, lean=lean, status=status, key=key, coupon=None, kind="lattice",
                family=kind, coverage=None, check="lattice.check_lattice")


def hsa_metrics(kind: str, prof: Any, values: dict, preset: str, plan: Any = None) -> Optional[dict]:
    """v1.2 (A3, *High surface area build*): the score panel's numbers for the card's values (or the generated plan)
    — `ajslice.hsa.metrics` (computed table + wall formulas, ours); None when the family has no table entry. The
    parent shows the dict's ``values`` with its ``labels`` / ``units``."""
    from .. import hsa
    try:
        info = getattr(plan, "lattice_info", None) if plan is not None else None
        if info:
            # 1.4: the same rule before and after Generate, and the Echem tab's (`echem.design`): pillars
            # with node / pyramid struts are not a table cell (the table's node cell has no pillars)
            if info.get("kind") == "pillar_strut" and info.get("cell") != "x":
                return None
            return hsa.metrics(plan, prof, preset=preset)
        kw = lattice_kwargs(kind, values)
        cell = (kw.get("cell_shape") if kind == "cellular" else L.canonical_cell(kind, kw.get("cell")))
        if kind == "pillar_strut" and cell != "x":
            return None                                   # (node / pyramid with pillars: not in the table)
        lim = lattice_limits(kind, prof, values)
        tcell = hsa.table_cell(cell)
        if tcell in ("node", "diamond", "x"):
            from ..optimize.infill import periodic_density
            rho = periodic_density(tcell, float(kw["cell_um"]) / 1000.0, prof, int(kw.get("strut_drops") or 1))
            h = float(lim["tier_height_um"]) * int(kw.get("nz") or 1)
            t = 2.0 * (int(kw.get("strut_drops") or 1) * float(prof.arc_diameter_um) / 2.0) + float(prof.arc_diameter_um)
        else:
            t = float(kw.get("wall_um") or prof.line_width_um)
            a = float(kw["cell_um"])
            x = min(1.0, t / a)
            rho = 1.0 - (1.0 - x) ** 2
            h = float(kw.get("layers") or 20) * float(prof.layer_height_um)
        return hsa.metrics({"cell": tcell, "density": rho, "height_um": h, "thickness_um": t}, prof, preset=preset)
    except (ValueError, KeyError, TypeError):
        log.debug("hsa metrics", exc_info=True)
        return None


# --------------------------------------------------------------------------- #
# the widgets
# --------------------------------------------------------------------------- #
class FamilyForm(QWidget):
    """One family's fields, built from `lattice_params(kind)`."""

    edited = Signal()

    def __init__(self, kind: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.kind = kind
        self.params = {p["name"]: p for p in family_params(kind)}
        self.fields: dict[str, QWidget] = {}
        self.rows: dict[str, QWidget] = {}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        order = [n for n in FIRST if n in self.params]
        order += [n for n in self.params if n not in FIRST and n not in TAIL and n not in MORE]
        order += [n for n in TAIL if n in self.params]
        for n in order:
            lay.addWidget(self._row(self.params[n]))
        more = [n for n in MORE if n in self.params]
        self.more = None
        if more:
            self.more = CollapsibleSection("Thickness & nodes", expanded=False, key=f"lattice_more_{kind}")
            for n in more:
                self.more.body.addWidget(self._row(self.params[n]))
            lay.addWidget(self.more)
        for n, sw in DEPENDS.items():
            if n in self.rows and sw in self.fields:
                self.rows[n].setVisible(bool(self.fields[sw].isChecked()))

    def _row(self, p: dict) -> QWidget:
        n, t = p["name"], p["type"]
        help_ = p.get("help", "")
        if t == "bool":
            box = QCheckBox(p["label"])
            box.setChecked(bool(p["default"]))
            box.setToolTip(help_)
            box.toggled.connect(lambda _on, n=n: self._switched(n))
            self.fields[n] = box
            self.rows[n] = box
            return box
        if t == "choice":
            f = QComboBox()
            for c in p.get("choices", ()):
                f.addItem(CHOICE_TEXT.get(str(c), str(c)), c)
            f.setCurrentIndex(max(0, f.findData(p["default"])))
            f.currentIndexChanged.connect(lambda _i: self.edited.emit())
            w = 150
        else:
            step, dec = _STEP.get(p["unit"], (1.0, 2))
            lo = p["min"] if p["min"] is not None else 0.0
            hi = p["max"] if p["max"] is not None else 1e6
            f = NumberField(minimum=lo, maximum=hi, step=step, decimals=dec, integer=(t == "int"),
                            optional=p["default"] is None, unit=p["unit"] if p["unit"] not in ("",) else "",
                            value=p["default"], placeholder="")
            f.valueEdited.connect(lambda _v: self.edited.emit())
            f.validityChanged.connect(lambda _ok, _m: self.edited.emit())
            w = 120
        row = ParamRow(f"lat_{self.kind}_{n}", card_label(self.kind, p), f, field_w=w, help_text=help_)
        self.fields[n] = f
        self.rows[n] = row
        return row

    def _switched(self, n: str) -> None:
        for dep, sw in DEPENDS.items():
            if sw == n and dep in self.rows:
                self.rows[dep].setVisible(bool(self.fields[n].isChecked()))
        self.edited.emit()

    def values(self) -> dict:
        out: dict = {}
        for n, f in self.fields.items():
            if isinstance(f, QCheckBox):
                out[n] = bool(f.isChecked())
            elif isinstance(f, QComboBox):
                out[n] = f.currentData()
            else:
                out[n] = f.value()
        return out

    def set_value(self, n: str, v: Any) -> None:
        f = self.fields[n]
        if isinstance(f, QCheckBox):
            f.setChecked(bool(v))
        elif isinstance(f, QComboBox):
            f.setCurrentIndex(max(0, f.findData(v)))
        else:
            f.setValue(v)
            self.edited.emit()

    def set_values(self, values: dict) -> list[str]:
        """1.4: the simple builder's values, set without `edited` (the page refreshes once); returns the names that
        changed."""
        changed = []
        cur = self.values()
        for n, v in values.items():
            f = self.fields.get(n)
            if f is None or cur.get(n) == v:
                continue
            f.blockSignals(True)
            try:
                if isinstance(f, QCheckBox):
                    f.setChecked(bool(v))
                elif isinstance(f, QComboBox):
                    f.setCurrentIndex(max(0, f.findData(v)))
                else:
                    f.setValue(v)
            finally:
                f.blockSignals(False)
            if isinstance(f, NumberField) and n in self.rows and isinstance(self.rows[n], ParamRow):
                self.rows[n].set_message(None)               # the builder's value is valid: no stale message
            changed.append(n)
        for dep, sw in DEPENDS.items():
            if dep in self.rows and sw in self.fields:
                self.rows[dep].setVisible(bool(self.fields[sw].isChecked()))
        return changed

    def invalid_field(self) -> Optional[str]:
        for n, f in self.fields.items():
            if isinstance(f, NumberField) and not f.isValid() and (n not in DEPENDS or
                                                                    self.fields[DEPENDS[n]].isChecked()):
                return f"{card_label(self.kind, self.params[n])}: {f.message()}"
        return None

    def mark(self, field: Optional[str], text: Optional[str]) -> None:
        """The refused value's message under its own field (and its outline red); every other field clean."""
        for n, row in self.rows.items():
            if not isinstance(row, ParamRow):
                continue
            f = self.fields[n]
            on = bool(text) and n == field
            if isinstance(f, NumberField) and not f.isValid():
                continue                                  # the field's own range message stays
            row.set_message(text if on else None)
            set_prop(f, "invalid", "true" if on else "false")

    def set_placeholders(self, prof: Any, lim: Optional[dict]) -> None:
        crit = float(prof.critical_angle_deg) if prof is not None else None
        lw = float(prof.line_width_um) if prof is not None else None
        # 1.4: placeholders in plain words (was "40 = θc", "from tiers", "= strut", "55 = line")
        ph = {"height_um": "auto (tiers)" if self.kind in STRUT_KINDS else "from layers",
              "strut_angle_deg": f"{(lim or {}).get('strut_angle_min_deg', crit or 0):g} (preset)" if crit else "",
              "pillar_drops": "as struts", "wall_um": f"{lw:g} (one line)" if lw else "", "trim_dia_um": "none"}
        for n, t in ph.items():
            f = self.fields.get(n)
            if isinstance(f, NumberField):
                f.setPlaceholderText(t)


class LatticePage(QWidget):
    """The Lattice kind: the family picker, its card, the live hints, the height, the estimate, the name."""

    changed = Signal()
    echemRequested = Signal(object, object)    # v1.3: Battery check → the Echem tab (design dict, profile)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._prof = None
        self._est: dict = {}
        self._job = None
        self._job_key = None
        self._name_auto = True
        self._problem: Optional[P.LimitText] = None
        self._lim: Optional[dict] = None
        self.generated: Optional[dict] = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(4)
        self.family = QComboBox()
        for k in offered_kinds():
            self.family.addItem(L.LATTICE_LABELS.get(k, k), k)
        self.family.currentIndexChanged.connect(self._family_picked)
        lay.addWidget(ParamRow("lat_family", "Family", self.family, field_w=0,
                               help_text="Pillar-strut (the group's micro-lattice), truss (struts only) or cellular "
                                         "walls (2.5D). Every strut leans at the critical angle or more."))
        self.forms: dict[str, FamilyForm] = {}
        self.stack = CurrentStack()
        for k in offered_kinds():
            f = FamilyForm(k)
            f.edited.connect(self._edited)
            self.forms[k] = f
            self.stack.addWidget(f)
        # 1.4: the simple builder first — the full card below, under Advanced (collapsed)
        self.builder = SimpleBuilder()
        self.builder.changed.connect(self._built)
        lay.addWidget(self.builder)
        self.hints = KeyValueList(label_w=96)
        self.hints.setToolTip("Live limits at the active profile (lattice.lattice_limits) — the numbers the generator "
                              "itself checks.")
        self.advanced = CollapsibleSection("Advanced", expanded=False, key="lattice_advanced")
        self.advanced.header_button().setToolTip("Every parameter of the generator: tiers, strut and pillar thickness, "
                                                 "nodes, base pad, cap, trim circle")
        self.advanced.body.addWidget(self.stack)
        self.advanced.body.addWidget(self.hints)
        # v1.2 (A3): the *High surface area build* toggle — the parent places the score panel
        from .. import hsa as _hsa
        self.hsa_box = QCheckBox("High surface area build")
        self.hsa_box.setToolTip("Scores the lattice on surface area and transport (computed table, est.).")
        self.hsa_preset = QComboBox()
        for k in _hsa.PRESETS:
            self.hsa_preset.addItem(_hsa.PRESET_LABELS[k], k)
        self.hsa_preset.setEnabled(False)
        self.hsa_box.toggled.connect(self._hsa_toggled)
        self.hsa_preset.currentIndexChanged.connect(lambda _i: self.changed.emit())
        # 1.4: the preset is offered once the box is ticked
        self.hsa_preset_row = ParamRow("lat_hsa_preset", "Preset", self.hsa_preset, field_w=0,
                                       help_text="Battery electrode adds the critical thickness at each C-rate and "
                                                 "the battery check.")
        self.hsa_preset_row.hide()
        # v1.2: the score panel and the built-in battery model check
        self.score = KeyValueList(label_w=150)
        self.score.setToolTip("Computed for this cell, density and angle (TauFactor table and wall formulas, est.). "
                              "Screening values, not measurements.")
        self.score.hide()
        self.battery_btn = QPushButton("Battery check")
        self.battery_btn.setToolTip("Opens the Echem tab with this lattice: its diffusion map and an LFP half-cell "
                                    "model (PyBaMM) — utilization vs C-rate, the critical thickness and the "
                                    "concentration through the thickness. Model, not calibrated to your ink.")
        self.battery_btn.clicked.connect(self._battery_check)
        self.battery_btn.hide()
        self.battery_note = label("", "caption")             # 1.4: what the button does next, one line
        self.battery_note.hide()
        self.changed.connect(self._refresh_score)
        self.tall = label("", "caption", wrap=True)
        self.tall.setToolTip("Layers × the layer-height estimate (Settings › Process) — [ASSUMED] until the coupon "
                             "measures it. Generate counts the cap's layers.")
        lay.addWidget(self.tall)
        self.est = StatusLine("info", "", small=True)
        self._est_tip = (
            "Predicted before Generate: one PRG feature per drop (strut families) or per trace; the overall print time "
            "= deposition + travel + shutter cycles at the settings' time per feature (pipeline.print_time_block, "
            f"est.). Amber above {LONG_PRINT_S / 3600:g} h [ASSUMED] (lattice.LONG_PRINT_WARN_S). Any size can be "
            "generated.")
        self.est.setToolTip(self._est_tip)
        lay.addWidget(self.est)
        self.whole = Banner("fail", "")                 # a refusal that belongs to no single field
        self.whole.hide()
        lay.addWidget(self.whole)
        lay.addWidget(self.advanced)
        for w in (self.hsa_box, self.hsa_preset_row, self.score, self.battery_btn, self.battery_note):
            lay.addWidget(w)
        self.name = QLineEdit("")
        self.name.textEdited.connect(self._name_typed)
        self.name_row = ParamRow("lat_name", "Name", self.name, field_w=0,
                                 help_text="The AutoCAD command and the file names — from the generator (family, cell, "
                                           "counts, trim, pad) until you type one.")
        lay.addWidget(self.name_row)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(350)
        self._timer.timeout.connect(self._estimate_start)
        self._poll = QTimer(self)
        self._poll.setInterval(100)
        self._poll.timeout.connect(self._estimate_poll)
        self.builder.load(self.kind(), self.values(), None)

    # ------------------------------------------------------------------ 1.4: the simple builder
    def _built(self, values: dict, _touched: str) -> None:
        """The builder moved: its values go to the full card (quietly), then one refresh."""
        self.form().set_values(dict(values))
        self.generated = None
        self.refresh()

    def _builder_load(self) -> None:
        f = self.form()
        self.builder.set_trim(f.values().get("trim_dia_um"))
        self.builder.load(self.kind(), f.values(), self._prof)

    def _builder_follow(self) -> None:
        """The card was set from outside the page (undo / redo, a project, a test): the builder reloads when the card
        no longer holds the builder's values (after a builder move they match, so its line stays)."""
        from .lattice_builder import to_values
        if self.builder.design.kind != self.kind():
            self._builder_load()
            return
        try:
            want = to_values(self.builder.design, self._prof)
        except ValueError:
            want = None
        cur = self.values()
        if want is None or any(cur.get(k) != v for k, v in want.items() if k in cur):
            self._builder_load()

    # ------------------------------------------------------------------ the High surface area build toggle
    def _hsa_toggled(self, on: bool) -> None:
        self.hsa_preset.setEnabled(bool(on))
        self.hsa_preset_row.setVisible(bool(on))
        self.changed.emit()

    def _refresh_score(self) -> None:
        """v1.2: the score panel follows the card (toggle, preset, values).  1.4: *Battery check* is offered
        for every family with the battery preset (a cell without a table entry gets its transport from the diffusion
        map in the Echem tab); the line under it says what it does next."""
        on, preset = self.hsa_state()
        m = None
        try:
            m = self.hsa_panel() if on else None
        except Exception as exc:                                          # a bad value on the card: say so, no crash
            log.debug("score panel: %s", exc)
        self.score.clear()
        self.score.setVisible(bool(on))
        battery = bool(on) and preset == "battery" and self._prof is not None
        self.battery_btn.setVisible(battery)
        self.battery_note.setVisible(battery)
        if battery:
            self.battery_note.setText(BATTERY_NEXT[self.lattice_ready()])
            self.battery_note.setToolTip(BATTERY_NEXT_TIP)
        if not on:
            return
        if m is None:
            self._score_metrics = None
            self.score.add("Score", NO_TABLE_TEXT, mono=False, tooltip=no_table_reason(self.kind(), self.values()))
            return
        vals, labels, units = m.get("values", {}), m.get("labels", {}), m.get("units", {})
        for k, v in vals.items():
            if v is None or k == "warn" or isinstance(v, (list, dict)):
                continue
            txt = f"{v:,.3g}" if isinstance(v, float) else str(v)
            self.score.add(labels.get(k, k), f"{txt} {units.get(k, '')}".strip())
        if vals.get("warn"):
            self.score.add("Warning", str(vals["warn"]), mono=False)
        self._score_metrics = m

    def lattice_ready(self) -> bool:
        """1.4: the lattice on the card has been generated (Generate since the last change)."""
        return bool(self.generated) and (self.generated or {}).get("plan") is not None

    def battery_design(self) -> Optional[dict]:
        """The design dict the battery check reads (`ajslice.battery.tiers`), from the score panel's tiers."""
        m = getattr(self, "_score_metrics", None)
        if not m or not m.get("tiers"):
            return None
        tiers = [{"thickness_um": float(t["height_um"]), "density": float(t["density"])} for t in m["tiers"]
                 if t.get("height_um") and t.get("density") is not None]
        if not tiers:
            return None
        angle = getattr(self._prof, "critical_angle_deg", None)
        return {"cell": m.get("cell"), "angle": angle, "tiers": tiers}

    def _battery_check(self) -> None:
        d = self.battery_design()
        # v1.3: the battery check lives in the Echem tab; the shell opens it.  Without a shell listening (a
        # page on its own) the v1.2 dialog opens instead.
        from PySide6.QtCore import QMetaMethod
        if self.isSignalConnected(QMetaMethod.fromSignal(self.echemRequested)):
            self.echemRequested.emit(d, self._prof)
            return
        from .battery_panel import BatteryPanel
        dlg = QDialog(self)
        dlg.setWindowTitle("Battery check")
        v = QVBoxLayout(dlg)
        panel = BatteryPanel(dlg)
        v.addWidget(panel)
        if d is not None:
            panel.set_design(d, self._prof)
        dlg.resize(980, 720)
        dlg.show()
        self._battery_dialog = dlg

    def hsa_state(self) -> tuple[bool, str]:
        """(toggle on, preset key) — v1.2 A3."""
        return bool(self.hsa_box.isChecked()), str(self.hsa_preset.currentData())

    def hsa_panel(self) -> Optional[dict]:
        """The score panel's numbers for the values on screen (or the generated plan); None when the toggle is off."""
        on, preset = self.hsa_state()
        if not on or self._prof is None:
            return None
        plan = (self.generated or {}).get("plan") if self.generated else None
        return hsa_metrics(self.kind(), self._prof, self.values(), preset, plan=plan)

    # ------------------------------------------------------------------ state
    def kind(self) -> str:
        return str(self.family.currentData())

    def form(self) -> FamilyForm:
        return self.forms[self.kind()]

    def values(self) -> dict:
        return self.form().values()

    def params(self) -> dict:
        """What Generate gets: the family, every value (defaults explicit), the typed name (None = the generator's)."""
        nm = None if self._name_auto else (self.name.text().strip() or None)
        return dict(family=self.kind(), values=self.values(), name=nm)

    def key(self) -> Optional[tuple]:
        if self._prof is None:
            return None
        return (self.kind(), tuple(sorted((k, str(v)) for k, v in self.values().items())), H.profile_key(self._prof))

    def set_family(self, kind: str) -> None:
        i = self.family.findData(kind)
        if i >= 0:
            self.family.setCurrentIndex(i)

    def set_profile(self, prof: Any) -> None:
        """The active profile: the builder re-snaps to it (an angle below the new critical angle is raised, a height
        too low for one cell is raised — one line says so) and the card takes what changed."""
        self._prof = prof
        if prof is not None:
            self._builder_load_quiet()
            vals = self.builder.apply_profile(prof)
            if vals:
                self.form().set_values(vals)
        else:
            self.builder.apply_profile(None)
        self.refresh()

    def _builder_load_quiet(self) -> None:
        """The builder's design from the card (keeps its line)."""
        notes = list(self.builder.notes)
        self._builder_load()
        self.builder.notes = notes

    # ------------------------------------------------------------------ validity
    def invalid_reason(self) -> Optional[str]:
        """Why Generate waits: a field out of its range, a value the generator refuses (plain words + the nearest valid
        value), or the estimate's refusal; None = valid."""
        bad = self.form().invalid_field()
        if bad:
            return bad
        if self._problem is not None:
            return self._problem.line()
        est = self._est.get(self.key())
        if est and est.get("error"):
            return P.lattice_limit_text(est["error"]).line()
        nm = self.name.text().strip()
        if not self._name_auto and nm:
            probs = validate_name(nm)
            if probs:
                return "Name: " + "; ".join(probs)
        return None

    # ------------------------------------------------------------------ live
    def _family_picked(self, _i: int) -> None:
        self.stack.setCurrentIndex(max(0, self.family.currentIndex()))
        self.generated = None
        self._builder_load()
        self.refresh()

    def _edited(self) -> None:
        self.generated = None
        self._builder_load()                         # 1.4: the builder follows the full card (no snap there)
        self.refresh()

    def _name_typed(self, _t: str) -> None:
        self._name_auto = not self.name.text().strip()
        probs = validate_name(self.name.text()) if self.name.text().strip() else []
        set_prop(self.name, "invalid", "true" if probs else "false")
        self.changed.emit()

    def refresh(self) -> None:
        """The hints, the problem, the height line and the estimate (debounced) for the values on screen."""
        prof, kind = self._prof, self.kind()
        f = self.form()
        self.hints.clear()
        self._lim = None
        self._problem = None
        if prof is None:
            self.changed.emit()
            return
        self._builder_follow()
        if f.invalid_field() is None:
            self._problem = problem(kind, prof, f.values())
            try:
                self._lim = lattice_limits(kind, prof, f.values())
            except ValueError:
                self._lim = None
        f.set_placeholders(prof, self._lim)
        self._show_hints(kind, self._lim)
        self._show_problem()
        vals = f.values()
        n = body_layers(kind, prof, vals, self._lim) if self._problem is None and f.invalid_field() is None else None
        self.tall.setText(height_text(n, prof, cap=bool(vals.get("cap"))))
        self.tall.setVisible(bool(self.tall.text()))
        self._show_estimate()
        self._timer.start()
        self.changed.emit()

    def _show_hints(self, kind: str, lim: Optional[dict]) -> None:
        if not lim:
            return
        if kind in STRUT_KINDS:
            built = lim.get("strut_angle_built_deg")
            self.hints.add("Strut angle", f"≥ {lim['strut_angle_min_deg']:g}° (critical)"
                           + (f" · built {built:.2f}°" if built is not None else ""),
                           tooltip=f"Every strut leans at the critical angle of the active profile or more. "
                                   f"{lim.get('strut_angle_source', '')}")
            # v1.2: the cell height from θc — the fewest whole layers that keep every strut ≥ the angle
            self.hints.add("Cell height", f"{lim['tier_height_um']:,.0f} µm ({int(lim['tier_layers']):,} layers)",
                           tooltip=f"One cell (tier) is {int(lim.get('strut_levels', 1))} strut level(s), each "
                                   f"spanning {lim.get('span_um', 0):,.1f} µm at ≤ {lim.get('step_per_layer_um', 0):.3f} "
                                   f"µm per layer; the angle alone needs ≥ {lim.get('cell_height_min_um', 0):,.1f} µm "
                                   "(est.).")
        if kind == "cellular":
            self.hints.add("Wall", f"≥ {lim['min_wall_um']:,.1f} µm (one line) · one trace ≤ "
                                   f"{lim['one_trace_max_wall_um']:,.1f} µm",
                           tooltip="Thinner than one printed line cannot print; thicker than 1.5 lines is drawn as "
                                   "contour loops (est.).")
        if lim.get("trim_min_cells"):
            self.hints.add("Cells", f"≥ {int(lim['trim_min_cells'])} in x and y",
                           tooltip="A trimmed grid must cover the trim circle, or the rim would stand apart.")
        fp = lim.get("footprint_um")
        if fp:
            wide = max(fp) > L.FOOTPRINT_MAX_MM * 1000.0 + 1e-6
            self.hints.add("Footprint", f"{fp[0]:,.0f} × {fp[1]:,.0f} µm" + (" — over 8 mm" if wide else ""),
                           tooltip=("Rule of thumb: no more than 8 mm wide (a FOOTPRINT warning)." if wide else
                                    "The nominal footprint (the trim circle when trimmed)."),
                           sev="warn" if wide else None)

    def _show_problem(self) -> None:
        pr = self._problem
        f = self.form()
        fld = pr.field if pr is not None and pr.field in f.rows and isinstance(f.rows[pr.field], ParamRow) else None
        if fld is not None and not self.advanced.expanded():
            self.advanced.set_expanded(True, emit=False)  # 1.4: the refused value's field is in sight
        if fld in ("nx",) and pr is not None:
            fld = "nx"
        f.mark(fld, field_line(pr) if pr is not None else None)        # v1.3 fix round: short; the gate says it all
        if pr is not None and fld is None:
            self.whole.set("fail", _esc(pr.line()))
            self.whole.setToolTip(pr.raw)
            self.whole.show()
        else:
            self.whole.hide()

    # ------------------------------------------------------------------ the estimate (worker thread, cancellable)
    def _estimate_start(self) -> None:
        key = self.key()
        if key is None or self._problem is not None or self.form().invalid_field() is not None:
            return
        if key in self._est:
            self._show_estimate()
            return
        if self._job is not None and self._job_key == key and self._job.running:
            return
        if self._job is not None and self._job.running:
            self._job.cancel()                     # the values changed: the older count stops
        from .tasks import ThreadJob
        self._job = ThreadJob(estimate, self.kind(), self._prof, self.values(), name="ajslice-lattice-estimate")
        self._job_key = key
        self._poll.start()
        self._show_estimate()

    def stop_estimate(self):
        """1.9 (the window's close): cancel a running estimate; its thread (None when none runs), for the close to
        wait for. The builder's angle-slider worker is cancelled and waited for here too (it is light)."""
        stop = getattr(self.builder, "stop_preview", None)
        if callable(stop):
            stop()
        job = self._job
        if job is None or not job._thread.is_alive():
            return None
        self._poll.stop()
        job.cancel()
        return job._thread

    def _estimate_poll(self) -> None:
        job = self._job
        if job is None or job.running:
            return
        self._poll.stop()
        self._job = None
        if job.cancelled:
            return
        try:
            self._est[self._job_key] = job.future.result() or {}
        except BaseException:                        # noqa: BLE001 — the estimate is display only
            log.debug("lattice estimate", exc_info=True)
            self._est[self._job_key] = {}
        self._show_estimate()
        self.changed.emit()
        if self.key() != self._job_key:
            self._timer.start()

    def action_estimate(self) -> tuple[str, str]:
        """1.4: (line, tooltip) for the action bar above Generate — the size and the print time (est.)
        of what Generate will make; ("", "") while it is being counted or refused."""
        key = self.key()
        est = self._est.get(key) if key is not None else None
        if not est or est.get("error") or self._problem is not None or self.form().invalid_field() is not None:
            return "", ""
        v = self.values()
        size = f"{int(v.get('nx') or 1)} × {int(v.get('ny') or 1)} cells"
        t = fmt_time(est.get("seconds"))
        tip = ("What Generate will make: " + estimate_line(est)[1] + ". " + self._est_tip
               + ("\n\n" + LONG_ADVICE if est.get("warn") else ""))
        return (f"{size} · {t} (est.)" if t else size), tip

    def estimate_now(self) -> dict:
        """Tests / demos: the estimate for the values on screen, synchronously."""
        key = self.key()
        if key is None or self._problem is not None:
            return {}
        if key not in self._est:
            self._est[key] = estimate(self.kind(), self._prof, self.values())
        self._show_estimate()
        self.changed.emit()
        return self._est[key]

    def _show_estimate(self) -> None:
        key = self.key()
        est = self._est.get(key) if key is not None else None
        f = self.form()
        if self._problem is not None or f.invalid_field() is not None:
            self.est.hide()
            return
        if est is None:
            self.est.set("info", "Counting what Generate will make…")
            self.est.show()
            return
        sev, txt = estimate_line(est)
        if est.get("error"):
            lt = P.lattice_limit_text(est["error"])
            if lt.field in f.rows and isinstance(f.rows[lt.field], ParamRow):
                f.mark(lt.field, lt.line())
                self.est.hide()
            else:
                self.whole.set("fail", _esc(lt.line()))
                self.whole.setToolTip(lt.raw)
                self.whole.show()
                self.est.hide()
            return
        self.est.set(sev, _esc(txt))
        from .adapters import ui_marks                  # v1.3: a long print's full advice is the tooltip
        w = est.get("warn")
        self.est.setToolTip((LONG_ADVICE + "\n\n" if sev == "warn" else "")
                            + (ui_marks(w) + "\n\n" if isinstance(w, str) and w else "") + self._est_tip)
        self.est.setVisible(bool(txt))
        if est.get("n_layers"):
            self.tall.setText(height_text(int(est["n_layers"]), self._prof, cap=bool(est.get("cap_pending"))))
        if est.get("name") and self._name_auto and self.generated is None:
            self.name.setText(est["name"])

    # ------------------------------------------------------------------ after Generate
    def set_generated(self, g: dict) -> None:
        """Generate finished: the plan's own name and height."""
        self.generated = g
        plan = g["plan"]
        if self._name_auto:
            self.name.setText(plan.name)
        self.tall.setText(height_text(int(plan.n_layers), plan.profile))
        self.tall.show()
        info = getattr(plan, "lattice_info", None) or {}
        pt = dict(info.get("print_time") or {}) or print_time(plan)       # the plan's own time (its header's)
        pt.setdefault("features", int(plan.predicted_features()))
        pt["unit"] = "drops" if g.get("family") in STRUT_KINDS else "features"
        sev, txt = estimate_line(pt, exact=True)
        self.est.set(sev, _esc(txt))
        from .adapters import ui_marks
        self.est.setToolTip((LONG_ADVICE + "\n\n" if sev == "warn" else "")
                            + ui_marks((pt.get("warn") or "") + ("\n\n" if pt.get("warn") else "") + "As generated: "
                                       + str(pt.get("basis") or "pipeline.print_time_block (est.)")))
        self.est.setVisible(bool(txt))
        self._refresh_score()                             # 1.4: the score and the battery line follow it


def _esc(text: Any) -> str:
    import html
    return html.escape(str(text), quote=False)


__all__ = ["offered_kinds", "family_params", "family_defaults", "lattice_kwargs", "lattice_limits", "body_layers",
           "height_text", "problem", "estimate", "estimate_line", "print_time", "generate_lattice", "LatticePage",
           "hsa_metrics", "no_table_reason", "BATTERY_NEXT", "NO_TABLE_TEXT",
           "FamilyForm",
           "LONG_PRINT_S", "STRUT_KINDS"]
