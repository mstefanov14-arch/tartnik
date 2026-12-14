"""
ajslice.found — "What Tartnik found": what the program reads from a part, and one line per design adaptation on
why it applies or not (1.9, row D2).  Qt-free: the app's inspector (after a model loads, and again after a slice) and
the optimizer sheet (at its top, at the envelope it will run at) show the same list.

Nothing here is a new measurement.  Every count comes from a finder the optimizer already runs, called as the
optimizer calls it, on the part cut into its layers exactly as the optimizer cuts it (`candidates._source_stack`):

* bodies — `optimize.envelope.label_bodies` (the optimizer's body count); through-loops — only when the surface is
  closed: its Euler number (V − E + F = 2 × bodies − 2 × loops), a property of the mesh as loaded, not of a size;
* links — `candidates.body_info` (the joint code's own test: two bodies within the joint gap that pass over or beside
  each other) and, for linked bodies, `candidates.original_held` (the hold check: which parts the model holds);
  a static pattern of like bodies — `candidates.static_pattern`, only where the optimizer asks it (linked, none held);
* openings, holes, rooms under a roof, recesses, sockets, bores — `elements.find_elements` + `classify_hollows`;
  with a slice of the same part at the same size: `elements.with_print_shares` (how open each prints, and whether a
  room's ceiling is a bridge), as the optimizer judges them;
* edge patterns (scallops) — `contour._scallop_plans` on the quick look `contour.detail_reasons` uses;
* hole patterns — `pattern.detect_pattern` on the sampled layer with the most holes;
* bar networks — a slot for the thin-bar network finder (row D1d) when this build has one;
* leans and overhangs — the surface past the critical angle (`slicer.overhang.mesh_overhang`) and, with a slice,
  its flags (`candidates.diagnose`).

Each adaptation line restates the optimizer's own test: the chains of `candidates._chains` (pins, support, low-poly,
the pattern operators and which bodies they run on), the element redesign of `openings.redesign` (widen, pointed top)
and the operators' own "nothing to change" cases.  A line whose answer needs the slice's flags says so until a slice
of the same part at the same size is given (``applies`` None).  Lengths in µm in text; mm inside.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

log = logging.getLogger(__name__)

#: the facts, in the order they are listed (key → the row's title)
FACT_TITLES = {
    "bodies": "Bodies", "links": "Links", "openings": "Openings", "holes": "Holes", "rooms": "Rooms under a roof",
    "bores": "Bores", "edges": "Edge patterns", "patterns": "Hole patterns", "networks": "Bar networks",
    "overhangs": "Leans and overhangs",
}
#: the adaptations, in the optimizer's order (key → the row's title)
ADAPT_TITLES = {
    "pins": "Pins", "pointed": "Pointed top", "support": "Support", "widen": "Widen", "lowpoly": "Low-poly",
    "thicken": "Thicker strokes", "solid": "Solid design", "coarser": "Coarser pattern", "scallops": "Fewer scallops",
}
#: plain words for the flag codes that make the 3-D adaptations apply (`candidates.THREE_D_CODES`)
STICKS_OUT = ("SUPPORT", "OVERHANG", "STEP", "OVERLAP")
LEANS = ("ANGLE",)
#: the 2-D codes that make strokes thicker (`candidates._chains`: thicken_strokes after DROPPED or GAP)
THIN_CODES = ("DROPPED", "GAP")
#: pattern kinds `pattern.lattice_coarsen` re-tiles (a free-form "art" pattern is opened, not coarsened)
TILED_KINDS = {"hex": "hexagonal", "square": "square", "oblique": "oblique", "rotational": "rotational",
               "repeated": "repeated"}


@dataclass
class Line:
    """One row of the list: a fact (``count``) or an adaptation (``applies``)."""
    key: str
    title: str
    text: str                       # one line, ≤ 100 characters (the app's caption rule)
    detail: str = ""                # the numbers and the limits (a tooltip)
    source: str = ""                # where the line comes from (the finder or the optimizer's test)
    count: Optional[int] = None     # facts: how many were found
    applies: Optional[bool] = None  # adaptations: tried (True), not (False), decided later (None)
    status: str = "info"            # facts: "ok" | "info" | "warn" (against the limits)
    later: str = ""                 # adaptations decided later: "slice" (its flags) | "run" (the designs it makes)

    def as_dict(self) -> dict:
        return {"key": self.key, "title": self.title, "text": self.text, "detail": self.detail,
                "source": self.source, "count": self.count, "applies": self.applies, "status": self.status,
                "later": self.later}


@dataclass
class Readings:
    """What the finders returned (kept so the adaptation lines can be redone for another intent without reading the
    part again, and the slice-dependent part redone after a slice without cutting the part again)."""
    height_um: float
    n_layers: int
    profile: dict
    bodies: int = 0
    loops: Optional[int] = None
    loops_why: str = ""
    info: Any = None                # candidates.BodyInfo (held filled for linked bodies)
    held_error: str = ""
    joint_gap_um: Optional[float] = None
    pattern_of_bodies: Optional[dict] = None
    elements: list = field(default_factory=list)
    elements_error: str = ""
    scallops: list = field(default_factory=list)
    holes_pattern: Optional[dict] = None
    network: Optional[dict] = None
    overhang: Optional[dict] = None
    sliced: bool = False            # the slice-dependent readings below are from a slice of this part at this size
    codes: Optional[dict] = None    # flag code → [(first, last) layer runs] (the slice's diagnosis); None: no slice
    slice_note: str = ""
    errors: list = field(default_factory=list)


@dataclass
class Found:
    """The list: facts and adaptation lines, at one size and profile."""
    height_um: float
    n_layers: int
    facts: list
    adaptations: list
    sliced: bool
    intent: str
    readings: Readings
    notes: list = field(default_factory=list)

    def lines(self) -> list[str]:
        return [ln.text for ln in self.facts] + [ln.text for ln in self.adaptations]

    def fact(self, key: str) -> Optional[Line]:
        return next((ln for ln in self.facts if ln.key == key), None)

    def adaptation(self, key: str) -> Optional[Line]:
        return next((ln for ln in self.adaptations if ln.key == key), None)

    def summary(self) -> str:
        """One line for a folded section: what was found, and how many adaptations apply."""
        order = ("bodies", "networks", "links", "rooms", "openings", "holes", "bores", "edges", "patterns")
        bits = [_short(ln) for key in order for ln in self.facts if ln.key == key and ln.count]
        n = sum(1 for a in self.adaptations if a.applies)
        u = sum(1 for a in self.adaptations if a.applies is None and a.later != "run")
        v = sum(1 for a in self.adaptations if a.applies is None and a.later == "run")
        tail = (f"{n} adaptation{'s' if n != 1 else ''} appl{'y' if n != 1 else 'ies'}"
                + (f", {u} after a slice" if u else "") + (f", {v} decided by the run" if v else ""))
        for m in (4, 3, 2, 1):
            out = " · ".join(bits[:m] + [tail])
            if len(out) <= 100:
                return out
        return tail[:100]

    def as_dict(self) -> dict:
        return {"height_um": round(self.height_um, 1), "n_layers": self.n_layers, "sliced": self.sliced,
                "intent": self.intent, "facts": [ln.as_dict() for ln in self.facts],
                "adaptations": [ln.as_dict() for ln in self.adaptations], "notes": list(self.notes)}


def _short(ln: Line) -> str:
    n = int(ln.count or 0)
    word = {"bodies": ("body", "bodies"), "links": ("link", "links"), "openings": ("opening", "openings"),
            "holes": ("hole", "holes"), "rooms": ("room", "rooms"), "bores": ("bore", "bores"),
            "edges": ("edge pattern", "edge patterns"), "patterns": ("hole pattern", "hole patterns"),
            "networks": ("bar network", "bar networks")}[ln.key]
    return f"{n:,} {word[0] if n == 1 else word[1]}"


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _cancel_fn(cancel) -> Optional[Callable[[], bool]]:
    """`cancel` as the optimizer's finders take it: a callable returning True once the user stopped (a token with
    ``cancelled``, a callable, or None)."""
    if cancel is None:
        return None
    if hasattr(cancel, "cancelled"):
        return lambda: bool(cancel.cancelled)
    return cancel if callable(cancel) else None


def _stop(cfn) -> None:
    from .progress import stop_point
    stop_point(cfn)


def _um(mm: Optional[float]) -> str:
    if mm is None or not math.isfinite(float(mm)):
        return "—"
    v = float(mm) * 1000.0
    return f"{v:,.0f} µm" if v >= 9.5 else f"{v:.1f} µm"


def _span_um(vals_mm: Sequence[float]) -> str:
    vs = sorted(float(v) for v in vals_mm)
    if not vs:
        return ""
    a, b = _um(vs[0]), _um(vs[-1])
    return a if a == b else f"{a.split(' ')[0]}–{b}"


def _plural(n: int, one: str, many: Optional[str] = None) -> str:
    return f"{n:,} {one if n == 1 else (many or one + 's')}"


def _profile_doc(profile) -> dict:
    """The profile numbers the lines quote (and a slice must share to be read with them)."""
    def g(name: str) -> Optional[float]:
        v = getattr(profile, name, None)
        return None if v is None else float(v)
    return {"nozzle": str(getattr(profile, "nozzle_um", "")), "crit_deg": g("critical_angle_deg"),
            "layer_um": g("layer_height_um"), "line_um": g("line_width_um"), "min_trace_um": g("min_trace_um"),
            "arc_diameter_um": g("arc_diameter_um")}


def _layers(r: Readings, codes: Sequence[str]) -> int:
    """How many distinct layers the slice flags with any of `codes` (0 without a slice)."""
    ks: set = set()
    for c in codes:
        for a, b in (r.codes or {}).get(c, ()):
            ks.update(range(int(a), int(b) + 1))
    return len(ks)


def _crit(r: Readings) -> str:
    c = r.profile.get("crit_deg")
    return f"{c:g}°" if c is not None else "the critical angle"


def loops_of(mesh) -> tuple[Optional[int], str]:
    """(through-loops, why not) of a mesh: for a closed surface, bodies − χ / 2 (χ = V − E + F, the Euler number;
    a closed body with g loops has χ = 2 − 2g).  None, with the reason, when the surface is not closed."""
    if mesh is None:
        return None, "no mesh"
    try:
        if not bool(mesh.is_watertight):
            return None, "the surface is not closed, so its loops are not counted"
        chi = int(mesh.euler_number)
        c = int(mesh.body_count)
    except Exception as exc:                            # never fatal: the count is left out
        return None, f"not counted ({exc.__class__.__name__})"
    g2 = 2 * c - chi
    if g2 < 0 or g2 % 2:
        return None, "the surface's Euler number gives no whole loop count"
    return g2 // 2, ""


# --------------------------------------------------------------------------- #
# the part, cut as the optimizer cuts it
# --------------------------------------------------------------------------- #
def stack_for(mesh, profile, *, target_height_mm: Optional[float] = None, max_width_mm: Optional[float] = None,
              box_mm: Optional[Sequence] = None, separate_z: bool = False, name: str = "") -> tuple[Any, Any]:
    """(the section stack, the scaled mesh) of `mesh` at a size, exactly as the optimizer prepares its original
    (`candidates._source_stack`: repair, scale, centre, cut at the slice planes)."""
    from .optimize.candidates import _source_stack
    st, m2, _ = _source_stack(mesh, profile, target_height_mm, max_width_mm, name or "found",
                              box_mm=None if box_mm is None else tuple(box_mm), separate_z=bool(separate_z))
    return st, m2


def request_kwargs(req: Optional[dict]) -> dict:
    """A size request (the Size step's `size_request`, or the optimizer sheet's `request`) as `stack_for` keywords:
    a box → ``box_mm`` (+ ``separate_z``); a height or a scale → ``target_height_mm`` (+ ``max_width_mm``)."""
    req = dict(req or {})
    if req.get("mode") == "box":
        box = [None if v is None else float(v) / 1000.0 for v in (list(req.get("box_um") or []) + [None] * 3)[:3]]
        return {"box_mm": tuple(box), "separate_z": bool(req.get("separate"))}
    h = req.get("height_um")
    w = req.get("max_width_um")
    return {"target_height_mm": None if h is None else float(h) / 1000.0,
            "max_width_mm": None if not w else float(w) / 1000.0}


def slice_matches(result, stack, scaled_mesh=None, profile=None) -> tuple[bool, str]:
    """(True, "") when `result` (a slice) is of the same part at the same size and profile as `stack`; else (False,
    why) — the slice-dependent lines then wait for a slice at this size."""
    if result is None:
        return False, "no slice"
    plan = getattr(result, "plan", None)
    if plan is None or int(getattr(plan, "n_layers", -1)) != int(stack.n_layers):
        return False, "the slice on screen is at another size"
    rm = getattr(result, "mesh", None)
    if rm is not None and scaled_mesh is not None:
        try:
            a, b = [float(v) for v in rm.extents], [float(v) for v in scaled_mesh.extents]
            if any(abs(x - y) > 1e-6 * max(1.0, abs(x)) for x, y in zip(a, b)):
                return False, "the slice on screen is at another size"
        except Exception:
            return False, "the slice on screen could not be compared"
    if profile is not None and getattr(plan, "profile", None) is not None:
        if _profile_doc(plan.profile) != _profile_doc(profile):
            return False, "the slice on screen was made with other process values"
    return True, ""


# --------------------------------------------------------------------------- #
# reading the part
# --------------------------------------------------------------------------- #
def _read(stack, profile, mesh, cancel, readings_errors: list) -> Readings:
    """Everything that needs no slice (module doc)."""
    from .optimize import candidates as C
    from .optimize import elements as EL
    from .optimize.envelope import label_bodies
    cfn = _cancel_fn(cancel)
    n = int(stack.n_layers)
    r = Readings(height_um=n * float(profile.layer_height_um), n_layers=n, profile=_profile_doc(profile))
    r.errors = readings_errors
    if n == 0:
        return r
    _stop(cfn)
    _, _, r.bodies = label_bodies(stack)
    r.loops, r.loops_why = loops_of(mesh)
    _stop(cfn)
    try:
        r.info = C.body_info(stack, profile)
        try:
            from .optimize.joints import joint_gap_mm
            r.joint_gap_um = float(joint_gap_mm(profile, "ceramic", n_layers=n)[0]) * 1000.0
        except Exception:
            r.joint_gap_um = None
        if r.info.articulated:
            try:
                r.info.held = C.original_held(stack, profile, cancel=cfn)
            except Exception as exc:
                from .progress import Cancelled
                if isinstance(exc, Cancelled):
                    raise
                r.held_error = exc.__class__.__name__
            if r.info.separate:
                try:
                    r.pattern_of_bodies = C.static_pattern(stack)
                except Exception as exc:
                    readings_errors.append(f"the pattern check (like bodies): {exc.__class__.__name__}")
    except Exception as exc:
        from .progress import Cancelled
        if isinstance(exc, Cancelled):
            raise
        readings_errors.append(f"the link check: {exc.__class__.__name__}")
        r.info = C.BodyInfo(r.bodies)
    _stop(cfn)
    try:
        els = EL.find_elements(stack, profile)
        EL.classify_hollows(els, stack, profile)
        r.elements = els
    except Exception as exc:
        from .progress import Cancelled
        if isinstance(exc, Cancelled):
            raise
        r.elements_error = exc.__class__.__name__
        readings_errors.append(f"the element finder: {exc.__class__.__name__}")
    _stop(cfn)
    try:
        r.scallops = _scallop_families(stack, profile, cfn)
    except Exception as exc:
        from .progress import Cancelled
        if isinstance(exc, Cancelled):
            raise
        readings_errors.append(f"the edge-pattern finder: {exc.__class__.__name__}")
    _stop(cfn)
    try:
        r.holes_pattern = _hole_pattern(stack, profile)
    except Exception as exc:
        readings_errors.append(f"the hole-pattern finder: {exc.__class__.__name__}")
    _stop(cfn)
    try:
        r.network = bar_network(stack, profile, mesh, cfn)
    except Exception as exc:
        from .progress import Cancelled
        if isinstance(exc, Cancelled):
            raise
        readings_errors.append(f"the bar-network finder: {exc.__class__.__name__}")
    _stop(cfn)
    if mesh is not None:
        try:
            from .slicer.overhang import mesh_overhang
            rep = mesh_overhang(mesh, float(profile.critical_angle_deg), profile=profile)
            r.overhang = {"fraction": float(rep.fraction_below), "worst_deg": float(rep.worst_angle_deg)}
        except Exception as exc:
            readings_errors.append(f"the overhang reading: {exc.__class__.__name__}")
    return r


def _quick_look_runs(stack) -> list:
    """The blocks of layers `contour.detail_reasons` reads for its quick look (its own default count)."""
    import inspect
    from .optimize import contour as CT
    n = inspect.signature(CT.detail_reasons).parameters["max_runs"].default
    return CT._sample_runs(stack, int(n))


def _scallop_families(stack, profile, cfn) -> list:
    """The scallop families of the quick look `contour.detail_reasons` uses — every family, not only the too-fine
    ones: {"N", "period_um", "p_min_um", "too_fine", "fits", "change", "N_new", "role", "k0", "k1"}.  An inner wall that
    follows its outer edge is one pattern with it (as `detail_reasons`)."""
    from .optimize import contour as CT
    _, _, plans, _, _ = CT._scallop_plans(stack, profile, _quick_look_runs(stack), cancel=cfn)
    out = []
    for rec in sorted(plans.values(), key=lambda q: (q["role"] != "E", -q["n_layers"])):
        if rec["role"] == "H" and rec.get("linked_to") in plans:
            continue
        out.append({"N": int(rec["N"]), "period_um": float(rec["period"]) * 1000.0,
                    "p_min_um": float(rec["p_min"]) * 1000.0, "too_fine": bool(rec.get("too_fine")),
                    "fits": bool(rec.get("fits")), "change": bool(rec.get("change")),
                    "N_new": int(rec.get("N_new") or 0), "role": rec["role"], "k0": int(rec["k0"]),
                    "k1": int(rec["k1"]) - 1})
    return out


def _hole_pattern(stack, profile) -> Optional[dict]:
    """`pattern.detect_pattern` on the layer with the most holes among the quick look's sampled layers (the layers
    `contour.detail_reasons` reads): {"kind", "holes", "strut_um", "hole_um", "cell_um", "line_um", "gap_um", "k"} or
    None when no layer has a hole."""
    from .optimize import pattern as PT
    best, best_k = -1, None
    for k0, _k1 in _quick_look_runs(stack):
        sec = stack.sections[k0]
        if sec is None or sec.is_empty:
            continue
        nh = sum(len(P.interiors) for P in PT._polys(sec))
        if nh > best:
            best, best_k = nh, k0
    if best_k is None or best <= 0:
        return None
    L, c = PT._profile_numbers(stack, profile)
    det = PT.detect_pattern(stack.sections[best_k], L)
    out = {"kind": det.get("kind", "none"), "holes": int(det.get("holes", 0)), "k": int(best_k),
           "line_um": L * 1000.0, "gap_um": c * 1000.0}
    for key, name in (("s0", "strut_um"), ("h0", "hole_um"), ("a", "cell_um")):
        if det.get(key):
            out[name] = float(det[key]) * 1000.0
    return out


def bar_network(stack, profile, mesh=None, cancel=None) -> Optional[dict]:
    """The thin-bar network finding (row D1d) when this build has a finder for it, else None.  The slot: a finder
    registered with `register_network_finder` (called as ``fn(stack, profile, mesh=mesh, cancel=cancel)``, returning a
    dict or None) is asked first, then the optimizer's own (`optimize.networks.find_bar_network`, when present)."""
    for fn in list(_NETWORK_FINDERS) + [_optimizer_network]:
        out = fn(stack, profile, mesh=mesh, cancel=cancel)
        if out is not None:
            return dict(out)
    return None


def _optimizer_network(stack, profile, mesh=None, cancel=None) -> Optional[dict]:
    """`optimize.networks.find_bar_network` as the slot's dict: its own line and tooltip (`network_line`,
    `network_tip`) and, for a network, the three designs it leads to (rows D1d, D1b, D1g: thickened bars first; the
    solid shape when thickening merges too much of the pattern; a coarser pattern when it keeps more of the look —
    both decided by the run, so ``applies`` None).  None when this build has no such finder."""
    try:
        from .optimize import networks as NW
    except ImportError:
        return None
    find = getattr(NW, "find_bar_network", None)
    if find is None:
        return None
    genus = getattr(NW, "mesh_genus", None)
    g = genus(mesh) if callable(genus) and mesh is not None else None
    net = (find(stack, profile, mesh=mesh, genus=g, cancel=cancel) if g is not None else
           find(stack, profile, mesh=mesh, cancel=cancel))
    d = net.as_dict() if hasattr(net, "as_dict") else dict(net)
    line = getattr(NW, "network_line", None)
    tip = getattr(NW, "network_tip", None)
    out = {"network": bool(d.get("found")), "finding": d, "source": "optimize.networks.find_bar_network",
           "text": line(net) if callable(line) else ("A thin-bar network" if d.get("found") else "No bar network"),
           "detail": tip(net) if callable(tip) else str(d.get("why") or "")}
    if d.get("found"):
        p50 = float((d.get("bar_um") or (0, 0, 0))[1])
        trace = float(d.get("trace_um") or 0.0)
        merge = getattr(NW, "NETWORK_MERGE_MAX", None)
        over = f"over {merge:.0%} of" if isinstance(merge, (int, float)) else "too much of"
        src = "optimize.networks (the network designs)"
        out["thicken"] = {"applies": True, "source": src,
                          "text": f"Thickened bars: bars ≈ {p50:.0f} µm drawn one trace ({trace:.0f} µm) wide",
                          "detail": "Every bar is drawn at least one trace wide; the gaps that would close as printed "
                                    "are joined, and the share of loops that merge is reported."}
        out["solid"] = {"applies": None, "source": src, "later": "run",
                        "text": f"Solid shape: offered when thickening merges {over} the loops",
                        "detail": "The solid shape the bars outline, filled — offered instead when too much of the "
                                  "pattern merges once the bars are thickened. The run decides."}
        out["coarser"] = {"applies": None, "source": src, "later": "run",
                          "text": "Coarser pattern: offered when it keeps more of the look",
                          "detail": "Fewer, larger windows in a skin one trace thick on the solid shape, offered when "
                                    "more of the pattern stays open than with thickened bars. The run decides."}
    return out


#: thin-bar network finders (row D1d) — `bar_network` asks each in turn
_NETWORK_FINDERS: list = []


def register_network_finder(fn: Callable) -> None:
    """Add a thin-bar network finder to the slot `bar_network` reads (once)."""
    if fn not in _NETWORK_FINDERS:
        _NETWORK_FINDERS.append(fn)


def _with_slice(r: Readings, stack, profile, result, reasons, scaled_mesh, cancel) -> None:
    """The readings a slice of the same part at the same size adds: each element's open share in print and whether a
    room's ceiling is a bridge (`elements.with_print_shares`, on copies), and the slice's flags (`candidates.diagnose`
    or the reasons the caller already has)."""
    import copy
    ok, why = slice_matches(result, stack, scaled_mesh, profile)
    r.sliced, r.slice_note, r.codes = False, (why if result is not None else ""), None
    if not ok:
        return
    cfn = _cancel_fn(cancel)
    _stop(cfn)
    from .optimize import elements as EL
    if r.elements:
        els = [copy.copy(e) for e in r.elements]
        try:
            EL.with_print_shares(els, result, profile)
            r.elements = els
        except Exception as exc:
            r.errors.append(f"the open share in print: {exc.__class__.__name__}")
    _stop(cfn)
    if reasons is None:
        try:
            from .optimize.candidates import diagnose
            reasons = diagnose(result, stack=stack).reasons
        except Exception as exc:
            from .progress import Cancelled
            if isinstance(exc, Cancelled):
                raise
            r.errors.append(f"the slice's diagnosis: {exc.__class__.__name__}")
            reasons = None
    if reasons is not None:
        codes: dict = {}
        for q in reasons:
            c = str(getattr(q, "code", ""))
            if c:
                codes.setdefault(c, []).append((int(getattr(q, "k0", 0)), int(getattr(q, "k1", 0))))
        r.codes = codes
    r.sliced = True


def gather(stack, profile, *, mesh=None, result=None, reasons: Optional[Sequence] = None, intent: str = "preserve",
           cancel=None, readings: Optional[Readings] = None) -> Found:
    """What Tartnik finds in `stack` (the part cut at a size, `stack_for`) with `profile`: the facts and one line per
    adaptation (module doc).  `mesh` = the scaled mesh it was cut from (loops, the surface past the critical angle);
    `result` = a slice of the same part at the same size (else ignored, said in the notes) and `reasons` its
    diagnosis when the caller has it; `readings` = an earlier call's on the same stack (only the slice part is redone).
    `cancel`: a token or callable, checked between the finders (raises `progress.Cancelled`)."""
    import copy
    if readings is None:
        r = _read(stack, profile, mesh, cancel, [])
    else:
        r = copy.copy(readings)
        r.errors = list(readings.errors)
        r.elements = list(readings.elements)
    if result is not None:
        _with_slice(r, stack, profile, result, reasons, mesh, cancel)
    return compose(r, intent=intent)


def compose(r: Readings, *, intent: str = "preserve") -> Found:
    """The lines of `r` for `intent` (no finder runs: the intent only changes which chains the optimizer builds)."""
    facts = facts_of(r)
    adapt = adaptations_of(r, intent=intent)
    notes = list(r.errors)
    if r.slice_note and not r.sliced:
        notes.append(r.slice_note)
    return Found(height_um=r.height_um, n_layers=r.n_layers, facts=facts, adaptations=adapt, sliced=r.sliced,
                 intent=intent, readings=r, notes=notes)


# --------------------------------------------------------------------------- #
# the facts
# --------------------------------------------------------------------------- #
def _els(r: Readings, kind: str) -> list:
    return [e for e in r.elements if e.kind == kind]


def _open_holes(r: Readings) -> list:
    return [e for e in r.elements if e.kind == "hole" and not e.roofed]


def _rooms(r: Readings) -> list:
    return [e for e in r.elements if e.is_space]


def _recesses(r: Readings) -> list:
    return [e for e in r.elements if e.is_recess]


def _needs_hole_mm(r: Readings) -> Optional[float]:
    """The width a bore or a hole needs to print open — the element redesign's (`openings.redesign`: BORE_WIDTH_MARGIN
    × the min trace)."""
    from .optimize import elements as EL
    mt = r.profile.get("min_trace_um")
    return None if mt is None else EL.BORE_WIDTH_MARGIN * mt / 1000.0


def _needs_opening_mm(r: Readings) -> Optional[float]:
    """The width a front / side opening needs — the element redesign's (one line + the min trace)."""
    L, mt = r.profile.get("line_um"), r.profile.get("min_trace_um")
    return None if L is None or mt is None else (L + mt) / 1000.0


def _shares(es: Sequence) -> str:
    """'prints 70 % open' / 'print 55–70 % open' from the open shares in print, '' without a slice."""
    vs = sorted(float(e.share_print0) for e in es if getattr(e, "share_print0", None) is not None)
    if not vs:
        return ""
    a, b = round(100 * vs[0]), round(100 * vs[-1])
    return f"{'prints' if len(vs) == 1 else 'print'} {a} % open" if a == b else f"print {a}–{b} % open"


def facts_of(r: Readings) -> list[Line]:
    out: list[Line] = []
    crit = _crit(r)
    # bodies
    nb = int(r.bodies)
    t = _plural(nb, "body", "bodies")
    if r.loops:
        t += f" · {r.loops:,} through-loop{'s' if r.loops != 1 else ''}"
    det = (f"{t}: parts that touch nowhere are separate bodies, read layer by layer as the optimizer reads them."
           + (f" Through-loops: holes that go through a body (a ring has one), from the closed surface's Euler "
              f"number." if r.loops is not None else f" Through-loops: {r.loops_why}."))
    pat = r.pattern_of_bodies
    if pat:
        t += f" · a {pat['nx']} × {pat['ny']} pattern"
        det += (f" They are {pat['n']} like bodies on a {pat['nx']} × {pat['ny']} grid, {pat['gap_um']:.0f} µm apart "
                "where closest.")
    out.append(Line("bodies", FACT_TITLES["bodies"], t, det, "optimize.envelope.label_bodies; the mesh's Euler number",
                    count=nb, status="info"))
    # links
    info = r.info
    links = int(getattr(info, "links", 0) or 0)
    if nb >= 2:
        gap = f" (closer than the {r.joint_gap_um:.0f} µm joint gap)" if r.joint_gap_um else ""
        if links:
            held = getattr(info, "held", None)
            t = f"{_plural(links, 'link')} between {_plural(int(info.linked), 'body', 'bodies')}"
            if held is not None:
                loose = max(0, int(info.linked) - int(held))
                t += (f" · {held:,} held, {loose:,} loose" if loose and held else
                      " · all held together" if held else " · none held (separate parts)")
            elif r.held_error:
                t += " · hold not checked"
            det = (f"Two bodies are linked when they pass over, through or beside each other{gap}. Held: the model "
                   "keeps the parts together (every straight way out is blocked); loose: a part could come away.")
        else:
            t = f"No links: the {nb:,} bodies stay apart"
            det = f"No two bodies pass over, through or beside each other{gap}."
        out.append(Line("links", FACT_TITLES["links"], t, det,
                        "candidates.body_info (the joint code's test); candidates.original_held (the hold check)",
                        count=links, status="info"))
    else:
        out.append(Line("links", FACT_TITLES["links"], "No links: one body", "A single body has nothing to link.",
                        "candidates.body_info", count=0, status="info"))
    if r.elements_error:
        out.append(Line("openings", FACT_TITLES["openings"], "Openings, holes and bores not read",
                        f"The element finder failed ({r.elements_error}); the optimizer then offers no design as "
                        "keeping them.", "optimize.elements.find_elements", count=None, status="warn"))
    else:
        # openings
        fr, sd = _els(r, "front"), _els(r, "side")
        need = _needs_opening_mm(r)
        if fr or sd:
            ws = [e.width_mm for e in fr + sd]
            narrow = [e for e in fr + sd if need is not None and e.width_mm < need]
            bits = [b for b in (f"{len(fr):,} front" if fr else "", f"{len(sd):,} side" if sd else "") if b]
            t = f"{' and '.join(bits)} · {_span_um(ws)} wide"
            sh = _shares(fr + sd)
            t += f" · {sh}" if sh else (f" · {len(narrow):,} under {_um(need)}" if narrow else "")
            det = (f"See-through openings closed above (a window, a door, an arch), widest {_um(max(ws))}. One prints "
                   f"open from about {_um(need)} (one line + the narrowest trace).")
            out.append(Line("openings", FACT_TITLES["openings"], t, det, "optimize.elements.find_elements (front, side)",
                            count=len(fr) + len(sd), status="warn" if narrow else "ok"))
        else:
            out.append(Line("openings", FACT_TITLES["openings"], "No openings", "No see-through opening closed above.",
                            "optimize.elements.find_elements", count=0))
        # holes (open; recesses said with them)
        hs, rc = _open_holes(r), _recesses(r)
        needh = _needs_hole_mm(r)
        if hs or rc:
            bits = []
            if hs:
                bits.append(f"{_plural(len(hs), 'hole')} {_span_um([e.width_mm for e in hs])} across")
                sh = _shares(hs)
                nn = sum(1 for e in hs if needh is not None and e.width_mm < needh)
                if sh:
                    bits.append(sh)
                elif nn:
                    bits.append(f"{'all' if nn == len(hs) else f'{nn:,}'} under {_um(needh)}")
            if rc:
                bits.append(f"{_plural(len(rc), 'shallow recess', 'shallow recesses')}")
            t = " · ".join(bits)
            narrow = [e for e in hs if needh is not None and e.width_mm < needh]
            det = (f"Holes open at the top of a layer's section; one prints open from about {_um(needh)}. "
                   if hs else "") + ("Shallow recesses (lettering, an engraved underside) may be filled; the design "
                                     "says so." if rc else "")
            out.append(Line("holes", FACT_TITLES["holes"], t, det.strip(),
                            "optimize.elements.find_elements, classify_hollows", count=len(hs) + len(rc),
                            status="warn" if narrow else "ok"))
        else:
            out.append(Line("holes", FACT_TITLES["holes"], "No holes", "No hole in any layer's section.",
                            "optimize.elements.find_elements", count=0))
        # rooms under a roof
        rm = _rooms(r)
        if rm:
            sock = [e for e in rm if e.is_socket]
            t = f"{_plural(len(rm), 'room')} {_span_um([e.width_mm for e in rm])} across"
            if sock:
                t += f" · {_plural(len(sock), 'socket')}"
            if r.sliced:
                br = [e for e in rm if e.ceiling_ok0 is False]
                t += (f" · {len(br):,} with a flat ceiling" if br else " · ceilings close within " + crit)
            det = ("A room under a roof: a space closed above (a cabin, a tunnel). A ceiling that steps in within the "
                   "critical angle prints; a flat stretch (a bridge) does not.")
            out.append(Line("rooms", FACT_TITLES["rooms"], t, det, "optimize.elements.classify_hollows; "
                            "elements.with_print_shares (ceilings, with a slice)", count=len(rm),
                            status="warn" if r.sliced and any(e.ceiling_ok0 is False for e in rm) else "info"))
        else:
            out.append(Line("rooms", FACT_TITLES["rooms"], "No rooms under a roof", "No space closed above.",
                            "optimize.elements.classify_hollows", count=0))
        # bores
        bs = _els(r, "bore")
        if bs:
            narrow = [e for e in bs if needh is not None and e.width_mm < needh]
            t = f"{_plural(len(bs), 'bore')} {_span_um([e.width_mm for e in bs])} across"
            sh = _shares(bs)
            t += f" · {sh}" if sh else (f" · needs {_um(needh)}" if narrow else "")
            det = (f"A bore: a hole through a narrow column, open at the top (a chimney). It prints open from about "
                   f"{_um(needh)} across; the column is {_span_um([e.host_d_mm for e in bs])} wide.")
            out.append(Line("bores", FACT_TITLES["bores"], t, det, "optimize.elements.find_elements (bores)",
                            count=len(bs), status="warn" if narrow else "ok"))
        else:
            out.append(Line("bores", FACT_TITLES["bores"], "No bores", "No hole through a narrow column.",
                            "optimize.elements.find_elements", count=0))
    # edge patterns
    sc = r.scallops
    if sc:
        f0 = sc[0]
        where = "edge" if f0["role"] == "E" else "inner edge"
        t = f"{_plural(len(sc), 'scalloped edge')} · {f0['N']:,} scallops {f0['period_um']:,.0f} µm apart"
        fine = [f for f in sc if f["too_fine"]]
        t += f" · print from {f0['p_min_um']:,.0f} µm apart"
        det = (f"A scalloped {where}: {f0['N']} scallops, one every {f0['period_um']:.0f} µm; a scallop prints from "
               f"{f0['p_min_um']:.0f} µm apart (two lines and the gap between them).")
        out.append(Line("edges", FACT_TITLES["edges"], t, det, "optimize.contour (the quick look of detail_reasons)",
                        count=len(sc), status="warn" if fine else "ok"))
    else:
        out.append(Line("edges", FACT_TITLES["edges"], "No edge patterns", "No scalloped edge.",
                        "optimize.contour", count=0))
    # hole patterns
    hp = r.holes_pattern
    if hp and hp["kind"] in TILED_KINDS:
        t = f"{TILED_KINDS[hp['kind']].capitalize()} pattern · {hp['holes']:,} holes"
        if hp.get("strut_um"):
            t += f" · struts {hp['strut_um']:,.0f} µm"
        if hp.get("hole_um"):
            t += f" · holes {hp['hole_um']:,.0f} µm"
        thin = bool(hp.get("strut_um") and hp["strut_um"] < hp["line_um"])
        det = (f"Read on layer {hp['k']}: struts print from one line ({hp['line_um']:.0f} µm) and holes stay open from "
               f"{hp['gap_um']:.0f} µm at this height.")
        out.append(Line("patterns", FACT_TITLES["patterns"], t, det, "optimize.pattern.detect_pattern",
                        count=1, status="warn" if thin else "ok"))
    else:
        many = hp["holes"] if hp else 0
        det = ("No layer has a repeating set of holes (at least 7 alike)." if not many else
               f"The layer with the most holes has {many}, not a repeating pattern.")
        out.append(Line("patterns", FACT_TITLES["patterns"], "No hole patterns", det,
                        "optimize.pattern.detect_pattern", count=0))
    # bar networks (the D1d finder's slot)
    nw = r.network
    if nw is not None:
        out.append(network_fact(nw))
    # leans and overhangs
    out.append(_overhang_fact(r))
    return out


def network_fact(nw: dict) -> Line:
    """The bar-network row from the D1d finder's dict (its own ``text`` / ``detail`` when it gives them)."""
    found = bool(nw.get("network", nw.get("found", True)))
    text = str(nw.get("text") or ("A thin-bar network" if found else "No bar networks"))
    if found and text.lower().startswith("bar network: "):     # the row's title says it already
        text = text[len("bar network: "):]
        text = text[:1].upper() + text[1:]
    return Line("networks", FACT_TITLES["networks"], text[:100], str(nw.get("detail") or ""),
                str(nw.get("source") or "the thin-bar network finder"), count=1 if found else 0,
                status="warn" if found else "ok")


def _overhang_fact(r: Readings) -> Line:
    crit = _crit(r)
    if r.sliced and r.codes is not None:
        out_l = _layers(r, STICKS_OUT)
        lean_l = _layers(r, LEANS)
        if out_l or lean_l:
            bits = []
            if out_l:
                bits.append(f"sticks out past {crit} on {_plural(out_l, 'layer')}")
            if lean_l:
                bits.append(f"thin pillars lean on {_plural(lean_l, 'layer')}")
            t = "; ".join(bits)
            t = t[:1].upper() + t[1:]
            return Line("overhangs", FACT_TITLES["overhangs"], t,
                        "From the slice's flags at this size: layers that stick out over the layer below more than the "
                        "critical angle allows, and thin pillars that lean too far.", "candidates.diagnose (the slice)",
                        count=_layers(r, STICKS_OUT + LEANS), status="warn")
        return Line("overhangs", FACT_TITLES["overhangs"], f"Nothing sticks out or leans past {crit}",
                    "From the slice's flags at this size.", "candidates.diagnose (the slice)", count=0, status="ok")
    ov = r.overhang
    if ov is not None:
        f = float(ov["fraction"])
        if f > 0:
            t = f"{100 * f:.0f} % of the surface faces down past {crit}" if f >= 0.005 else \
                f"Under 1 % of the surface faces down past {crit}"
            return Line("overhangs", FACT_TITLES["overhangs"], t,
                        f"Faces that point down more steeply than the critical angle allows (the plate excluded); the "
                        f"steepest is {ov['worst_deg']:.0f}° from the plate. Slice shows the layers.",
                        "slicer.overhang.mesh_overhang", count=None, status="warn")
        return Line("overhangs", FACT_TITLES["overhangs"], f"No surface faces down past {crit}",
                    "Every face is at or above the critical angle (the plate excluded).",
                    "slicer.overhang.mesh_overhang", count=0, status="ok")
    return Line("overhangs", FACT_TITLES["overhangs"], "Overhangs not read", "", "", count=None)


# --------------------------------------------------------------------------- #
# the adaptations
# --------------------------------------------------------------------------- #
def _three_d(r: Readings) -> Optional[bool]:
    from .optimize.candidates import THREE_D_CODES
    if r.codes is None:
        return None
    return any(r.codes.get(c) for c in THREE_D_CODES)


def _two_d(r: Readings) -> Optional[bool]:
    from .optimize.candidates import TWO_D_CODES
    if r.codes is None:
        return None
    return any(r.codes.get(c) for c in TWO_D_CODES)


def adaptations_of(r: Readings, *, intent: str = "preserve") -> list[Line]:
    """One line per adaptation (module doc), mirroring `candidates._chains` and `openings.redesign`."""
    from .optimize import elements as EL
    from .optimize.candidates import PATTERN_MIN_BODIES
    from .optimize.openings import HOLE_PATTERN_MIN
    crit = _crit(r)
    info = r.info
    nb = int(r.bodies)
    articulated = bool(info is not None and info.articulated)
    held = getattr(info, "held", None) if info is not None else None
    separate = articulated and held == 0
    links = int(getattr(info, "links", 0) or 0) if info is not None else 0
    three_d, two_d = _three_d(r), _two_d(r)
    # a linked model gets its own designs only (Jointed and Solid body; separate parts laid apart): the pattern
    # operators never run on it (`candidates._chains` returns before building them)
    pattern_ok = not articulated
    pattern_why = ("" if pattern_ok else "separate parts are laid apart as they are" if separate else
                   "a linked model gets two designs, Jointed and Solid body")
    pattern_detail = ("" if pattern_ok else
                      "Separate parts get one design: each part whole, laid apart where it does not print in place."
                      if separate else "A linked model gets exactly two designs: Jointed (pin joints) and the Solid "
                      "body (its links bridged). The pattern redesigns are not among them.")
    out: list[Line] = []
    src_chains = "candidates._chains"

    def add(key: str, applies: Optional[bool], text: str, detail: str = "", source: str = src_chains,
            later: str = "") -> None:
        out.append(Line(key, ADAPT_TITLES[key], text, detail, source, applies=applies,
                        later=later or ("slice" if applies is None else "")))

    # pins
    if nb < 2:
        add("pins", False, "No pins: one body, no links", "Pin joints join linked bodies; a single body has none.")
    elif not articulated:
        add("pins", False, f"No pins: {nb:,} bodies, none linked", "Bodies that never pass over, through or beside "
            "each other print as they are, each on its own.")
    elif separate:
        pat = r.pattern_of_bodies
        if pat and pat["n"] >= PATTERN_MIN_BODIES:
            add("pins", False, f"No pins: {pat['n']:,} like bodies in a pattern, none held",
                "A pattern of like bodies is kept as a pattern, not spread over the plate as loose parts.")
        else:
            add("pins", False, "No pins: the linked parts are not held together",
                "The model holds none of its parts (each could come away), so they print as separate parts.")
    else:
        t = f"Pins: {_plural(links, 'link')} between {_plural(int(info.linked), 'body', 'bodies')}"
        t += f", {held:,} held" if held else " (hold not checked)"
        add("pins", True, t, "The Jointed design puts a pin and hole on every link the model holds; a link it only "
            "hooks prints as separate parts.")
    # pointed top
    rooms = _rooms(r)
    plain_rooms = [e for e in rooms if not e.is_socket]
    sockets = [e for e in rooms if e.is_socket]
    src_rd = "openings.redesign; pointed.point_spaces"
    if not rooms:
        add("pointed", False, "No pointed top: no room under a roof", "A pointed top keeps a room whose ceiling "
            "would be a bridge.", src_rd)
    elif not r.sliced:
        add("pointed", None, f"Pointed top: {_plural(len(rooms), 'room')} under a roof; Slice shows the ceilings",
            "A room whose ceiling is a bridge in the slice gets its top cut to a point (or a pointed ceiling inside); "
            "a ceiling that closes within the critical angle is kept as it is.", src_rd)
    else:
        br = [e for e in plain_rooms if e.ceiling_ok0 is False]
        if br or sockets:
            bits = []
            if br:
                bits.append(f"{_plural(len(br), 'room')} with a flat ceiling")
            if sockets:
                bits.append(f"{_plural(len(sockets), 'socket')} kept clear")
            add("pointed", True, "Pointed top: " + " and ".join(bits),
                "Its top is cut to a point, or a pointed ceiling is added inside; the least change that prints is "
                "kept. Where neither prints, the room is held on columns.", src_rd)
        else:
            add("pointed", False, f"No pointed top: every ceiling closes within {crit}",
                "The slice prints each ceiling as designed (no bridge), so the rooms are kept as they are.", src_rd)
    # support
    if articulated and not separate:
        add("support", False, "No support on its own: linked bodies",
            "A support alone cannot build beside the other bodies; the Jointed and Solid designs add their own.")
    elif separate:
        add("support", False, "No support on its own: separate parts",
            "Separate parts are laid apart on the plate, each kept whole.")
    elif three_d is True:
        n = _layers(r, STICKS_OUT + LEANS)
        add("support", True, f"Support: the part sticks out or leans past {crit} on {_plural(n, 'layer')}",
            "Hollow and solid supports, and a steeper one, are tried; struts under a roof as well.")
    elif three_d is False:
        add("support", False, f"No support needed: nothing sticks out past {crit}",
            "The slice at this size flags no layer that sticks out or leans.")
    elif r.overhang is not None and float(r.overhang["fraction"]) > 0:
        add("support", None, f"Support: the surface faces down past {crit}; Slice shows the layers",
            "Supports are tried on every single body; the slice says where they are needed.")
    elif r.overhang is not None:
        add("support", False, f"No support needed: no surface faces down past {crit}",
            "Read from the surface; the slice confirms it.", "slicer.overhang.mesh_overhang")
    else:
        add("support", None, "Support: Slice shows whether anything sticks out",
            "Supports are tried on every single body; the slice says where they are needed.")
    # widen
    bores = _els(r, "bore")
    holes = _open_holes(r)
    needh = _needs_hole_mm(r)
    if not bores and not holes:
        add("widen", False, "Nothing to widen: no bore and no open hole",
            "Widening keeps a bore or a hole open with a wall around it.", "openings.redesign")
    elif len(holes) > HOLE_PATTERN_MIN and not bores:
        add("widen", False, f"No widening one by one: {len(holes):,} holes are a pattern",
            "More holes than that are redesigned together by the pattern operators.", "openings.redesign")
    elif r.sliced:
        wb = [e for e in bores if (e.share_print0 or 0.0) < EL.PRINTABLE_SHARE]
        wh = [e for e in holes if (e.share_print0 or 0.0) < EL.PRINTABLE_SHARE] if len(holes) <= HOLE_PATTERN_MIN \
            else []
        if wb or wh:
            bits = [b for b in (_plural(len(wb), "bore") if wb else "", _plural(len(wh), "hole") if wh else "") if b]
            add("widen", True, f"Widen: {' and '.join(bits)} print less than half open",
                f"Each is widened to about {_um(needh)} with a wall of one line around it; the column grows.",
                "openings.redesign; elements.with_print_shares")
        else:
            add("widen", False, "Nothing to widen: the bores and holes print open",
                "Each prints at least half open in the slice at this size.", "openings.redesign")
    else:
        nb_ = [e for e in bores if needh is not None and e.width_mm < needh]
        nh_ = [e for e in holes if needh is not None and e.width_mm < needh]
        if nb_ or nh_:
            bits = [b for b in (_plural(len(nb_), "bore") if nb_ else "", _plural(len(nh_), "hole") if nh_ else "")
                    if b]
            add("widen", None, f"Widen: {' and '.join(bits)} under {_um(needh)}; Slice confirms",
                "One that prints less than half open in the slice is widened with a wall around it.",
                "openings.redesign")
        else:
            add("widen", None, f"Widen: every bore and hole is {_um(needh)} or wider; Slice confirms",
                "One that prints less than half open in the slice is widened with a wall around it.",
                "openings.redesign")
    # low-poly
    if articulated and not separate:
        add("lowpoly", None, "Low-poly: only if the bridged Solid body gives no design",
            "The Solid body is the model with its links bridged; a low-poly remake is its fallback.", later="run")
    elif separate or nb >= 2:
        add("lowpoly", False, "No low-poly: separate bodies are never fused",
            "A low-poly remake would join them into one part.")
    elif intent == "solid":
        add("lowpoly", False, "No low-poly: Maximize volume uses solid supports",
            "The low-poly body is one of Preserve design's designs.")
    elif three_d is True:
        add("lowpoly", True, f"Low-poly body: one body that sticks out past {crit}",
            "A simpler shape that keeps the openings, with and without a hollow support.")
    elif three_d is False:
        add("lowpoly", False, f"No low-poly: nothing sticks out past {crit}",
            "The low-poly body is tried only when the slice flags a layer that sticks out or leans.")
    else:
        add("lowpoly", None, "Low-poly: one body; Slice shows whether anything sticks out",
            "The low-poly body is tried when the slice flags a layer that sticks out or leans.")
    # thicker strokes (and the network's thickened bars, row D1d)
    nw = r.network
    L = r.profile.get("line_um")
    lw = f" ({L:.0f} µm)" if L else ""
    if nw is not None and nw.get("network", True) and nw.get("thicken") is not None:
        add("thicken", nw["thicken"].get("applies"), str(nw["thicken"].get("text"))[:100],
            str(nw["thicken"].get("detail") or ""), str(nw.get("source") or "the thin-bar network finder"),
            later=str(nw["thicken"].get("later") or ""))
    elif not pattern_ok:
        add("thicken", False, f"No thicker strokes: {pattern_why}", pattern_detail)
    elif two_d is None:
        add("thicken", None, "Thicker strokes: Slice shows details thinner than one line",
            f"A detail thinner than one printed line{lw} is redrawn one line wide on its centre line.")
    elif r.codes and any(r.codes.get(c) for c in THIN_CODES):
        add("thicken", True, f"Thicker strokes: details thinner than one line{lw}",
            "Each is redrawn one line wide on its centre line; strokes closer than the gap merge into one.")
    else:
        add("thicken", False, "No thicker strokes: no detail is thinner than one line",
            f"The slice at this size flags no detail thinner than one printed line{lw}.")
    # solid design
    if nw is not None and nw.get("network", True) and nw.get("solid") is not None:
        add("solid", nw["solid"].get("applies"), str(nw["solid"].get("text"))[:100],
            str(nw["solid"].get("detail") or ""), str(nw.get("source") or "the thin-bar network finder"),
            later=str(nw["solid"].get("later") or ""))
    elif articulated and not separate:
        add("solid", True, f"Solid body: the {_plural(links, 'link')} bridged into one part",
            "The second of the two designs of a linked model.")
    elif intent == "solid" and not separate and nb < 2:
        add("solid", True, "Solid support: Maximize volume fills under the part",
            "Maximize volume builds solid supports (and a steeper one).")
    else:
        why = "separate parts stay apart" if (separate or nb >= 2) else "one body, no links to bridge"
        add("solid", False, f"No solid design: {why}",
            "A solid design bridges a linked model's links" + (", or replaces a bar network that merges."
                                                              if nw is not None else "."))
    # coarser pattern
    hp = r.holes_pattern
    if nw is not None and nw.get("network", True) and nw.get("coarser") is not None:
        add("coarser", nw["coarser"].get("applies"), str(nw["coarser"].get("text"))[:100],
            str(nw["coarser"].get("detail") or ""), str(nw.get("source") or "the thin-bar network finder"),
            later=str(nw["coarser"].get("later") or ""))
    elif not pattern_ok:
        add("coarser", False, f"No coarser pattern: {pattern_why}", pattern_detail)
    elif hp and hp["kind"] in TILED_KINDS:
        add("coarser", True, f"Coarser pattern: {TILED_KINDS[hp['kind']]} pattern of {hp['holes']:,} holes",
            "Fewer, larger cells inside the same outline (and, beside it, more, smaller cells).",
            "candidates._chains; pattern.lattice_coarsen")
    else:
        from .optimize.pattern import MIN_HOLES
        add("coarser", False, f"No coarser pattern: no repeating holes ({MIN_HOLES} or more)",
            "The pattern operators change nothing on a part without a pattern of holes.",
            "candidates._chains; pattern.detect_pattern")
    # fewer scallops
    sc = r.scallops
    if not pattern_ok:
        add("scallops", False, f"No fewer scallops: {pattern_why}", pattern_detail)
    elif not sc:
        add("scallops", False, "No fewer scallops: no scalloped edge",
            "Fewer, larger scallops redraw a scalloped edge too fine to print; this part has none.",
            "contour.contour_harmonics")
    else:
        ch = [f for f in sc if f["change"] and f["fits"]]
        if ch:
            f0 = ch[0]
            add("scallops", True, f"Fewer scallops: {f0['N']:,} become {f0['N_new']:,} larger ones",
                "The same scallop, only bigger, so that each prints; never smoothed away.",
                "contour.printable_scallops")
        elif any(f["too_fine"] for f in sc):
            add("scallops", False, "No fewer scallops: even the fewest are too fine at this size",
                "The edge prints as a smooth outline; a taller part keeps them (the slice's warning says how tall).",
                "contour.printable_scallops")
        else:
            add("scallops", False, "No fewer scallops: they print at this size",
                "Every scallop is at least as far apart as one prints, so the edge is kept as it is.",
                "contour.printable_scallops")
    return out
