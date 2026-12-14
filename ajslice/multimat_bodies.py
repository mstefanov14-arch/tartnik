"""
ajslice.multimat_bodies — the distinct bodies of one STL, each with its own ink and place, and the order of the ink
runs (multi-material, method 1 "by body"; package AJ-MM2).

After the bodies are split for printing, each can be selected, moved on the plate or given another ink, and the files
follow (the deterministic math of one ink building on another).  Built on
`ajslice.multimat` (method 2: profiles, the interface rule, the writer); nothing here holds a value for an ink.

Bodies.  The model is repaired, scaled and centred ONCE (`multimat.prepared_model`), then split into the connected
pieces of its mesh: two triangles belong to one piece when they share an edge that exactly two triangles use
(`trimesh` face adjacency — an edge or a vertex shared by two touching bodies does not join them).  A closed piece that
lies wholly inside another closed piece is the wall of a cavity of that body and is kept with it.  A piece that is not
closed is listed ("closed: no") and refused for slicing (its inside is not defined).  The bodies are numbered 1, 2, …
by the centre of their volume (closed) or of their surface area (not closed, or an empty shell): lowest z first, then
y, then x (each rounded to ORDER_ROUND_UM); empty shells (closed, no volume) come after every real body, in the same
order among themselves (E2b); this does not depend on the order of the triangles.

Ink and place.  Every body gets a profile (`--bodies "1:<profile>,…"`, the rest `--default`); a body may be moved on
the plate (`--move "2:dx,dy[,dz]"` µm) before slicing — dz only to set it down on the plate.  Each body is sliced
alone with its own profile (`pipeline.slice_mesh_obj`, `center_xy=False`: the plate frame is kept), on its ink's own
layer grid counted from the plate: a body whose bottom is at z starts at the nearest whole layer of its ink,
round(z / h) · h, and the difference is reported.

Where bodies meet (all heights µm, ours).  A layer k of body B *rests* on body A when the part of B's layer k that is
not over B's own layer k − 1 (for B's first layer above the plate: all of it) overlaps A's printed footprint at the
layer of A just under B's layer bottom.  That is a dependency (A up to that layer is printed before B's layer k) and
the layer is judged by the existing layer-on-layer rule (`slicer.support._support_layer`, as in `multimat`) against
everything under it: B's own layer below and every body it rests on, with B's ink's step limit.  The body's own SUPPORT
/ ANGLE / mesh-overhang findings on that layer are superseded by this check (they did not see the other body).  Between
bodies of different inks: an overlap in volume is a FAIL, a touch is a "bonded side contact" (height range, area), and
a gap under the larger of the two inks' clearances is a FAIL (two pieces closer than one line without
joining do not survive the print).

The order of the ink runs.  Every ink prints in exactly ONE run, one file: all of its bodies, whole (the
machine cannot deposit inks at once or alternately; inks stand in separate bodies side by
side or are stacked).  Dependencies: a resting layer after the layers of the other bodies under it; between inks this
is "ink X before ink Y".  The inks are ordered so that every ink comes after the inks under it (ties: the ink of the
lowest body number first).  REFUSED, with the reason and the pair named (nothing is written): two bodies of different
inks that claim the same space (they pass through each other), and inks that hold each other from below and above
(one of them would have to print in two runs — the interlocking hooks).  A layout of bodies by height in one ink after
another is the by-height method (`--segments`, `ajslice.multimat`).

The run files (Tartnik 1.7a A10, row X).  A run file numbers its layers on its ink's grid from the plate: its first
layer is layer k = (its start height / that ink's layer height) — as a segment file by height goes on from the file
below — so the arc start angle k · rotation is that of one plan from the plate.  A run file's own checks see only that
run's material: a finding of theirs on a layer that rests on another run's body (SUPPORT, ANGLE, the mesh OVERHANG
under it) is replaced by the joint check, as the body's own; every other finding of a run file counts in the total.
The calibration mark (`plan.cal_box_mm`) is drawn by run file 1 only; later files say that XY is found on it.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .assumptions import Assumption, register
from .model import Flag, ProcessProfile, Severity
from . import multimat as MM

# --------------------------------------------------------------------------- #
# thresholds (E-14)
# --------------------------------------------------------------------------- #
#: [ASSUMED] (ours): two printed sections closer than this (µm) touch; an intersection larger than this × the shorter
#: outline is an overlap — float noise of the mesh coordinates (float32 at mm scale ≈ 1e-4 µm), not a process value
CONTACT_TOL_UM = 0.01
register(Assumption(
    "CONTACT_TOL_UM", __name__, lambda: CONTACT_TOL_UM, "µm",
    "two bodies' sections closer than this touch; an intersection wider than this along the shorter outline is an "
    "overlap in volume; a body moved down (dz) must end within this of the plate; a body bottom this close to a "
    "whole layer is on it (float noise only)",
    "ours, AJ-MM2 2026-11-21 [ASSUMED]", "", "inner"))
#: [ASSUMED] (ours): the body centres are rounded to this (µm) before ordering, so float noise never swaps two numbers
ORDER_ROUND_UM = 1e-3
register(Assumption(
    "ORDER_ROUND_UM", __name__, lambda: ORDER_ROUND_UM, "µm",
    "the body centres are rounded to this before the bodies are numbered (z, then y, then x), so the float noise of "
    "a different triangle order never changes a number",
    "ours, AJ-MM2 2026-11-21 [ASSUMED]", "", "inner"))

#: [ASSUMED] (ours): a closed body whose volume is at most this (µm³) holds no volume — an empty shell (two triangles
#: back to back, the debris of a mesh export); float noise only: such a shell's volume integral is about 1e-20 µm³
#: (ours, the articulated manta at x0.0053), one droplet holds orders of magnitude more
EMPTY_SHELL_UM3 = 1e-3
register(Assumption(
    "EMPTY_SHELL_UM3", __name__, lambda: EMPTY_SHELL_UM3, "µm³",
    "a closed body holding at most this volume is an empty shell: it is left out of the bodies that take an ink "
    "(multi-material by body) and never sliced as a body",
    "ours, E2 2026-12-01 [ASSUMED] (float noise of a zero-volume shell)", "", "inner"))

#: the per-body findings a resting layer's joint check replaces (they judged the layer without the body under it):
#: SUPPORT / ANGLE on that layer, and the mesh's surface rule OVERHANG when it names the layer just under it (its
#: layer is the one whose top is the downward face); the per-layer SUPPORT rule still judges every other layer
SUPERSEDED_CODES = ("SUPPORT", "ANGLE", "OVERHANG")
BOND_NOTE = "whether the two inks bond is not decided by software"


class BodyError(ValueError):
    """A body map, a move or a placement that cannot be (refused; nothing is written)."""


# --------------------------------------------------------------------------- #
# bodies
# --------------------------------------------------------------------------- #
@dataclass
class Body:
    number: int
    mesh: Any                      # trimesh, mm, the shared frame (prepared model)
    faces: np.ndarray              # face indices in the prepared model (ascending)
    closed: bool
    shells: int                    # 1 + cavities kept with it
    centre_mm: tuple
    volume_um3: Optional[float]

    @property
    def bounds_um(self):
        return np.asarray(self.mesh.bounds) * 1000.0

    def as_dict(self) -> dict:
        lo, hi = self.bounds_um
        return {"number": self.number, "closed": self.closed, "shells": self.shells,
                "size_um": [round(float(v), 3) for v in (hi - lo)],
                "x_um": [round(float(lo[0]), 3), round(float(hi[0]), 3)],
                "y_um": [round(float(lo[1]), 3), round(float(hi[1]), 3)],
                "z_um": [round(float(lo[2]), 3), round(float(hi[2]), 3)],
                "volume_um3": None if self.volume_um3 is None else round(self.volume_um3, 1),
                "centre_um": [round(c * 1000.0, 3) for c in self.centre_mm], "faces": int(len(self.faces))}


def _centre(m, closed: bool):
    """The centre that numbers a body: of its volume when it holds one, else of its surface area.  A shell whose volume
    is at most `EMPTY_SHELL_UM3` holds none: its volume is float noise (−6.7e-29 mm³ seen on the manta), and a
    centre of mass divided by it is noise too (E2b, 2026-12-01: it moved one shell from number 14 to number 1)."""
    if closed and abs(float(m.volume)) * 1e9 > EMPTY_SHELL_UM3:
        return tuple(float(v) for v in m.center_mass)
    a = m.area_faces
    if float(a.sum()) <= 0:
        return tuple(float(v) for v in m.vertices.mean(axis=0))
    return tuple(float(v) for v in (m.triangles_center * a[:, None]).sum(axis=0) / a.sum())


def split_bodies(mesh) -> list[Body]:
    """The bodies of the prepared model (see the module doc for the rule).  The order (`ORDER_TEXT`): the bodies are
    numbered by the centre of their volume (of their surface when they hold none), lowest z first, then y, then x;
    the empty shells (no volume, `is_empty`) come after every real body, in the same order among themselves."""
    import trimesh
    nf = len(mesh.faces)
    comps = trimesh.graph.connected_components(mesh.face_adjacency, nodes=np.arange(nf), min_len=1)
    pieces = []
    for c in comps:
        idx = np.sort(np.asarray(c, dtype=np.int64))
        sub = mesh.submesh([idx], append=True, repair=False)
        pieces.append({"faces": idx, "mesh": sub, "closed": bool(sub.is_watertight),
                       "vol": abs(float(sub.volume)) if sub.is_watertight else None, "inner": []})
    # cavities: a closed piece wholly inside another closed piece belongs to it (the smallest that holds it)
    order = sorted(range(len(pieces)), key=lambda i: -(pieces[i]["vol"] or 0.0))
    owner = {}
    for i in order:
        p = pieces[i]
        if not p["closed"]:
            continue
        lo, hi = p["mesh"].bounds
        best = None
        for j in order:
            q = pieces[j]
            if j == i or not q["closed"] or j in owner or (q["vol"] or 0) <= (p["vol"] or 0):
                continue
            qlo, qhi = q["mesh"].bounds
            if np.all(qlo < lo) and np.all(qhi > hi):
                try:
                    inside = bool(np.all(q["mesh"].contains(p["mesh"].vertices[:1])))
                except Exception:
                    inside = False
                if inside and (best is None or q["vol"] < pieces[best]["vol"]):
                    best = j
        if best is not None:
            owner[i] = best
    bodies = []
    for i, p in enumerate(pieces):
        if i in owner:
            continue
        inner = [pieces[j] for j, o in owner.items() if o == i]
        faces = np.sort(np.concatenate([p["faces"]] + [q["faces"] for q in inner]))
        m = mesh.submesh([faces], append=True, repair=False) if inner else p["mesh"]
        vol = None if p["vol"] is None else (p["vol"] - sum(q["vol"] for q in inner)) * 1e9
        bodies.append(Body(0, m, faces, p["closed"], 1 + len(inner), _centre(p["mesh"], p["closed"]), vol))

    def key(b: Body):
        c = [round(v * 1000.0 / ORDER_ROUND_UM) for v in b.centre_mm]
        lo, hi = b.bounds_um
        return (is_empty(b), c[2], c[1], c[0], -(b.volume_um3 or 0.0), tuple(np.round(np.r_[lo, hi] / ORDER_ROUND_UM)))
    bodies.sort(key=key)
    for n, b in enumerate(bodies, 1):
        b.number = n
    return bodies


# --------------------------------------------------------------------------- #
# ink map and moves
# --------------------------------------------------------------------------- #
def parse_body_map(text: Optional[str]) -> dict[int, str]:
    """ "1:<profile>,2:<profile>" → {1: profile, 2: profile}.  The body number is before the FIRST ':'."""
    out: dict[int, str] = {}
    if not text or not str(text).strip():
        return out
    for tok in str(text).split(","):
        tok = tok.strip()
        m = re.match(r"^(\d+)\s*:\s*(.+)$", tok)
        if not m:
            raise BodyError(f"--bodies {tok!r}: expected <body number>:<profile> (e.g. 1:300-LFP)")
        n = int(m.group(1))
        if n < 1:
            raise BodyError(f"--bodies {tok!r}: body numbers start at 1")
        if n in out:
            raise BodyError(f"--bodies: body {n} is named twice")
        out[n] = m.group(2).strip()
    return out


_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"


def parse_moves(items: Optional[Sequence[str]]) -> dict[int, tuple]:
    """--move "2:dx,dy[,dz]" (µm), repeatable; several in one value separated by ';'."""
    out: dict[int, tuple] = {}
    for item in items or ():
        for tok in str(item).split(";"):
            tok = tok.strip()
            if not tok:
                continue
            m = re.match(rf"^(\d+)\s*:\s*({_NUM})\s*,\s*({_NUM})\s*(?:,\s*({_NUM})\s*)?$", tok)
            if not m:
                raise BodyError(f"--move {tok!r}: expected <body number>:dx,dy[,dz] in µm (e.g. 2:150,0)")
            n = int(m.group(1))
            if n in out:
                raise BodyError(f"--move: body {n} is moved twice")
            out[n] = (float(m.group(2)), float(m.group(3)), float(m.group(4) or 0.0))
    return out


#: the order of the body numbers in words (`multi --list-bodies` says it under the table)
ORDER_TEXT = ("Numbered by the centre of each body (z, then y, then x); empty shells (no volume) are numbered after "
              "every real body, in the same order")


def _check_numbers(bodies: Sequence[Body], body_map: dict[int, str]) -> None:
    numbers = {b.number for b in bodies}
    bad = sorted(set(body_map) - numbers)
    if bad:
        raise BodyError(f"--bodies names body {', '.join(map(str, bad))}, but the model has {len(bodies)} "
                        f"bod{'y' if len(bodies) == 1 else 'ies'} (1–{len(bodies)}); see --list-bodies")


def is_empty(b: Body) -> bool:
    """A closed body that holds no volume (`EMPTY_SHELL_UM3`): an empty shell, not a body."""
    return bool(b.closed) and b.volume_um3 is not None and abs(float(b.volume_um3)) <= EMPTY_SHELL_UM3


def body_layers(b: Body, profile: ProcessProfile) -> int:
    """The layers the slicer cuts for this body alone at its ink's layer height (`pipeline.layer_count`, the slicer's
    own rule; a move does not change it)."""
    from .pipeline import layer_count
    return int(layer_count(b.mesh, profile))


def _numbers_text(ns: Sequence[int]) -> str:
    """1, 2, 3, 5 → "1–3, 5"."""
    ns = sorted(ns)
    out, i = [], 0
    while i < len(ns):
        j = i
        while j + 1 < len(ns) and ns[j + 1] == ns[j] + 1:
            j += 1
        out.append(str(ns[i]) if i == j else f"{ns[i]}–{ns[j]}")
        i = j + 1
    return ", ".join(out)


def empty_shells_line(numbers: Sequence[int]) -> str:
    """The one line that counts the empty shells left out (CLI, run sheet, the sheet)."""
    n = len(numbers)
    one = n == 1
    return (f"{n} empty shell{'' if one else 's'} left out (no volume): bod{'y' if one else 'ies'} "
            f"{_numbers_text(numbers)} print{'s' if one else ''} nothing, take{'s' if one else ''} no ink and "
            f"{'is' if one else 'are'} not sliced")


def _nothing_why(b: Body, ref: str, profile: Optional[ProcessProfile]) -> str:
    if is_empty(b):
        return "is an empty shell with no volume"
    h = float(profile.layer_height_um) if profile is not None else float("nan")
    tall = float(b.bounds_um[1][2] - b.bounds_um[0][2])
    return f"is {tall:.4g} µm tall, less than one layer of {ref} ({h:g} µm)"


def _and(items: Sequence[str]) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def layerless_refusal(b: Body, ref: str, profile: Optional[ProcessProfile] = None, more=()) -> str:
    """The sentence that refuses an ink given to a body that prints nothing (the sheet and the command line say the
    same; no flag in it).  ``more``: further (body, ink, profile) refused at once — one sentence names every body."""
    every = [(b, ref, profile)] + list(more)
    if len(every) == 1:
        return (f"Body {b.number} {_nothing_why(b, ref, profile)}: the ink {ref} given to it would print nothing. "
                "Refused, nothing was sliced or written: give inks only to bodies that print.")
    every.sort(key=lambda t: t[0].number)
    parts = [f"body {x.number} {_nothing_why(x, r, p)} (ink {r})" for x, r, p in every]
    return (f"Bodies {_and([str(x.number) for x, _r, _p in every])} print nothing — {_and(parts)} — so the inks "
            "given to them would print nothing. Refused, nothing was sliced or written: give inks only to bodies that "
            "print.")


def sort_out(bodies: Sequence[Body], body_map: dict[int, str], default: Optional[str],
             moves: Optional[dict] = None, values: Optional[dict] = None) -> tuple[list[Body], list[tuple[int, str]]]:
    """(the bodies that print, [(number, why)] the bodies left out).  Left out, never sliced as a body: an empty shell
    (`is_empty`), and a body with no layer at the layer height of the default ink it gets.  Refused (BodyError, the
    sentence names the body): an ink given by number to a body that prints nothing, a move of a body left out.  The
    numbers do not change.  `values`: the user's values for every ink (`multimat.resolve_profile`)."""
    _check_numbers(bodies, body_map)
    keep, left, refused = [], [], []
    cache: dict[str, Any] = {}
    for b in bodies:
        named = body_map.get(b.number)
        ref = named or default
        prof = None
        if ref:
            if ref not in cache:
                try:
                    cache[ref] = MM.resolve_profile(ref, values)[0]
                except MM.SegmentError:
                    cache[ref] = None                    # refused by `place`, as before
            prof = cache[ref]
        empty = is_empty(b)
        layerless = not empty and prof is not None and body_layers(b, prof) == 0
        if not (empty or layerless):
            keep.append(b)
            continue
        if named:
            refused.append((b, named, prof))
            continue
        left.append((b.number, "empty shell (no volume)" if empty else
                     f"no layer at {ref}'s layer height of {float(prof.layer_height_um):g} µm"))
    if refused:
        raise BodyError(layerless_refusal(*refused[0], more=refused[1:]))
    gone = sorted(set(moves or {}) & {n for n, _ in left})
    if gone:
        raise BodyError(f"Body {', '.join(map(str, gone))} prints nothing (left out), so it cannot be moved. Refused, "
                        "nothing was sliced or written.")
    return keep, left


def left_out_notes(left: Sequence[tuple[int, str]]) -> list[str]:
    """The notes for the bodies left out: one line for the empty shells, one per body without a layer."""
    empty = [n for n, why in left if why.startswith("empty shell")]
    out = [empty_shells_line(empty)] if empty else []
    out += [f"body {n} left out: {why}; it prints nothing and is not sliced" for n, why in left
            if not why.startswith("empty shell")]
    return out


def assign_profiles(bodies: Sequence[Body], body_map: dict[int, str], default: Optional[str]) -> dict[int, str]:
    _check_numbers(bodies, body_map)
    out = {}
    unnamed = []
    for b in bodies:
        ref = body_map.get(b.number) or default
        if not ref:
            unnamed.append(b.number)
        out[b.number] = ref
    if unnamed:
        raise BodyError(f"no ink for bod{'y' if len(unnamed) == 1 else 'ies'} {', '.join(map(str, unnamed))}: name "
                        "it in --bodies or give --default <profile> (see --list-bodies for the numbers)")
    return out


# --------------------------------------------------------------------------- #
# placement and slicing per body
# --------------------------------------------------------------------------- #
@dataclass
class Placed:
    body: Body
    profile_ref: str
    profile: ProcessProfile
    move_um: tuple
    mesh: Any                      # moved (mm)
    zmin_um: float                 # after the move
    k0: int                        # the first layer's index on the ink's grid from the plate
    rounding_um: float             # z_start − zmin (the body is printed this much higher (+) / lower (−))
    result: Any = None             # SliceResult of the body alone
    fp_cache: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.body.number

    @property
    def h(self) -> float:
        return float(self.profile.layer_height_um)

    @property
    def z_start_um(self) -> float:
        return self.k0 * self.h

    @property
    def n_layers(self) -> int:
        return 0 if self.result is None else int(self.result.plan.n_layers)

    @property
    def top_um(self) -> float:
        return self.z_start_um + self.n_layers * self.h

    def bottom(self, k: int) -> float:
        return self.z_start_um + k * self.h

    def footprint(self, k: int):
        """Layer k's printed footprint (polygons ∪ the drops' printed discs), shapely, mm; None when empty."""
        if k in self.fp_cache:
            return self.fp_cache[k]
        from shapely.ops import unary_union
        g = None
        if 0 <= k < self.n_layers:
            polys, items = MM._layer_parts(self.result.plan, k, self.profile, drops_as_polys=True)
            geoms = list(polys) + [it.centre.buffer(it.radius) for it in items]
            geoms = [x for x in geoms if x is not None and not x.is_empty]
            if geoms:
                g = unary_union(geoms)
                if g.is_empty:
                    g = None
        self.fp_cache[k] = g
        return g


def place(bodies: Sequence[Body], refs: dict[int, str], moves: dict[int, tuple],
          values: Optional[dict] = None) -> tuple[list[Placed], list[str]]:
    """Moves and the layer grid (arithmetic only).  Refused: a move of a body that does not exist, a dz that does not
    set the body down on the plate, a body below the plate.  `values`: the user's values for every ink
    (`multimat.resolve_profile`)."""
    numbers = {b.number for b in bodies}
    bad = sorted(set(moves) - numbers)
    if bad:
        raise BodyError(f"--move names body {', '.join(map(str, bad))}, which does not exist (1–{len(bodies)})")
    tol_mm = CONTACT_TOL_UM / 1000.0
    out, notes = [], []
    cache: dict[str, tuple] = {}
    for b in bodies:
        ref = refs[b.number]
        if ref not in cache:
            try:
                cache[ref] = MM.resolve_profile(ref, values)
            except MM.SegmentError as e:
                raise BodyError(f"body {b.number}: {e}") from e
        prof = cache[ref][0]
        mv = moves.get(b.number, (0.0, 0.0, 0.0))
        m = b.mesh.copy()
        if any(v != 0 for v in mv):
            m.apply_translation([v / 1000.0 for v in mv])
        zmin = float(m.bounds[0, 2])
        if mv[2] != 0 and abs(zmin) > tol_mm:
            raise BodyError(f"--move {b.number}: dz is only for setting a body down on the plate; after dz = "
                            f"{mv[2]:g} µm its bottom is at {zmin * 1000:g} µm (dz = {mv[2] - zmin * 1000:g} µm sets "
                            "it on the plate)")
        if zmin < -tol_mm:
            raise BodyError(f"body {b.number}: its bottom is {zmin * 1000:g} µm, below the plate")
        zmin_um = max(0.0, zmin * 1000.0)
        h = float(prof.layer_height_um)
        k0 = int(math.floor(zmin_um / h + 0.5))
        rnd = k0 * h - zmin_um
        if abs(rnd) <= CONTACT_TOL_UM:
            rnd = 0.0                                  # float noise of the mesh: already on the grid
        else:
            notes.append(f"body {b.number} ({ref}): its bottom at {zmin_um:.4g} µm = {zmin_um / h:.4g} layers of "
                         f"{h:g} µm; it starts at layer {k0} = {k0 * h:.4g} µm ({rnd:+.4g} µm) (ours)")
        if any(v != 0 for v in mv):
            notes.append(f"body {b.number} moved by dx {mv[0]:g}, dy {mv[1]:g}, dz {mv[2]:g} µm before slicing")
        out.append(Placed(b, ref, prof, mv, m, zmin_um, k0, rnd))
    return out, notes


def slice_bodies(placed: Sequence[Placed], *, name: str, source: str, settings: Optional[dict] = None,
                 workers: Optional[int] = None, progress=None) -> None:
    """Each body alone with its own profile (`pipeline.slice_mesh_obj`, center_xy=False; the plan's k = 0 is the
    body's own first layer, at z_start)."""
    from .pipeline import slice_mesh_obj
    kw = dict(settings or {})
    for k in ("name", "z0_mm", "center_xy"):
        kw.pop(k, None)
    for p in placed:
        if not p.body.closed:
            raise BodyError(f"body {p.n} is not closed (an open surface has no inside): it cannot be sliced — "
                            "repair the STL")
        p.result = slice_mesh_obj(p.mesh, p.profile, name=f"{name}_B{p.n}", center_xy=False, source_stl=source,
                                  progress=progress, workers=workers, **kw)


# --------------------------------------------------------------------------- #
# where bodies meet
# --------------------------------------------------------------------------- #
@dataclass
class Rest:
    """Layer k of `upper` rests on layer j of `lower` (ours)."""
    upper: int
    k: int
    lower: int
    j: int
    area_um2: float                # the part of the upper layer not over its own layer below that is over `lower`
    z_um: float                    # the upper layer's bottom
    z_gap_um: float                # upper bottom − the lower layer's top (<0: the grids overlap by that much)

    def as_dict(self):
        return {"upper": self.upper, "k": self.k, "lower": self.lower, "j": self.j,
                "area_um2": round(self.area_um2, 2), "z_um": round(self.z_um, 6), "z_gap_um": round(self.z_gap_um, 6)}


@dataclass
class Joint:
    """The joint check of one resting layer (the layer-on-layer rule against everything under it)."""
    upper: int
    k: int
    z_um: float
    lowers: list                   # [(body, j)]
    same_ink: bool
    findings: list = field(default_factory=list)
    allowed_step_um: float = 0.0
    upper_area_um2: float = 0.0
    unsupported_area_um2: float = 0.0
    overhang_area_um2: float = 0.0
    superseded: list = field(default_factory=list)       # the body's own findings this check replaces

    @property
    def worst(self) -> str:
        sev = {f.severity for f in self.findings}
        return "fail" if Severity.FAIL in sev else ("warn" if Severity.WARN in sev else "ok")

    def as_dict(self):
        return {"upper": self.upper, "k": self.k, "z_um": round(self.z_um, 6),
                "lowers": [{"body": a, "j": j} for a, j in self.lowers], "same_ink": self.same_ink,
                "verdict": self.worst, "allowed_step_um": round(self.allowed_step_um, 4),
                "upper_layer_area_um2": round(self.upper_area_um2, 2),
                "unsupported_area_um2": round(self.unsupported_area_um2, 2),
                "overhang_area_um2": round(self.overhang_area_um2, 2),
                "findings": [_flag_dict(f) for f in self.findings],
                "superseded_own_findings": [_flag_dict(f) for f in self.superseded]}


@dataclass
class PairReport:
    """Two bodies of different inks: overlap, side contact, gap (ours)."""
    a: int
    b: int
    clearance_um: float
    min_gap_um: Optional[float] = None
    contact_z_um: Optional[list] = None          # [lo, hi]
    contact_area_um2: float = 0.0
    overlap_z_um: Optional[list] = None
    overlap_max_area_um2: float = 0.0
    near_z_um: Optional[list] = None
    findings: list = field(default_factory=list)

    def as_dict(self):
        return {"a": self.a, "b": self.b, "clearance_um": round(self.clearance_um, 4),
                "min_gap_um": None if self.min_gap_um is None else round(self.min_gap_um, 4),
                "side_contact": None if self.contact_z_um is None else {
                    "z_um": [round(v, 4) for v in self.contact_z_um], "area_um2": round(self.contact_area_um2, 1),
                    "note": BOND_NOTE},
                "overlap": None if self.overlap_z_um is None else {
                    "z_um": [round(v, 4) for v in self.overlap_z_um],
                    "max_area_um2": round(self.overlap_max_area_um2, 2)},
                "too_close_z_um": None if self.near_z_um is None else [round(v, 4) for v in self.near_z_um],
                "findings": [_flag_dict(f) for f in self.findings]}


def _flag_dict(f: Flag) -> dict:
    return {"severity": f.severity.value, "code": f.code, "message": f.message, "k": f.k,
            "xy_um": None if f.xy_mm is None else [round(f.xy_mm[0] * 1000.0, 3), round(f.xy_mm[1] * 1000.0, 3)]}


def _tol_area_mm2(*geoms) -> float:
    return CONTACT_TOL_UM / 1000.0 * min(float(g.length) for g in geoms)


def _layers_under(A: Placed, z_um: float) -> list[int]:
    """The layers of A that can hold a layer whose bottom is at z, nearest first: the layer whose span holds z − ε
    (it may reach above z when the two inks' grids do not line up) and the last layer wholly under z; above A's
    printed top, A's last layer when z is less than one A layer above it (the part of A not printed as a whole
    layer)."""
    if A.n_layers == 0 or z_um <= A.z_start_um + 1e-9:
        return []
    j = int(math.floor((z_um - A.z_start_um) / A.h - 1e-9))
    if j >= A.n_layers:
        return [A.n_layers - 1] if z_um - A.top_um < A.h else []
    straddles = A.z_start_um + (j + 1) * A.h > z_um + 1e-9
    return [j, j - 1] if straddles and j >= 1 else [j]


def find_rests(placed: Sequence[Placed]) -> list[Rest]:
    out = []
    for B in placed:
        for k in range(B.n_layers):
            if k == 0 and B.k0 == 0:
                continue                                   # on the plate
            S = B.footprint(k)
            if S is None:
                continue
            below = B.footprint(k - 1) if k > 0 else None
            R = S if below is None else S.difference(below)
            if R.is_empty or R.area <= _tol_area_mm2(S):
                continue
            zb = B.bottom(k)
            for A in placed:
                if A is B:
                    continue
                for j in _layers_under(A, zb):
                    F = A.footprint(j)
                    if F is None or not R.intersects(F):
                        continue
                    ov = R.intersection(F).area
                    if ov > _tol_area_mm2(S, F):
                        out.append(Rest(B.n, k, A.n, j, ov * 1e6, zb, zb - (A.z_start_um + (j + 1) * A.h)))
                        break
    return out


def hanging(placed: Sequence[Placed], rests: Sequence[Rest]) -> list[int]:
    """Bodies whose first layer is above the plate and rests on no other body."""
    held = {r.upper for r in rests if r.k == 0}
    return [p.n for p in placed if p.k0 > 0 and p.n_layers > 0 and p.n not in held]


def check_joints(placed: Sequence[Placed], rests: Sequence[Rest]) -> list[Joint]:
    """Each resting layer judged by the layer-on-layer rule against everything under it (its own layer below and the
    layers of the bodies it rests on), with the upper body's ink's step limit; the body's own findings of the
    SUPERSEDED_CODES on that layer are moved to `superseded`."""
    from .slicer.support import ANGLE_WINDOW_LAYERS, _support_layer, _support_region, _SupCfg
    by = {p.n: p for p in placed}
    groups: dict[tuple, list] = {}
    for r in rests:
        groups.setdefault((r.upper, r.k), []).append((r.lower, r.j))
    out = []
    for (u, k), lowers in sorted(groups.items()):
        B = by[u]
        pu = B.profile
        polys, items = MM._layer_parts(B.result.plan, k, pu, drops_as_polys=False)
        b_polys, b_items = ([], []) if k == 0 else MM._layer_parts(B.result.plan, k - 1, pu, drops_as_polys=True)
        b_polys, b_items = list(b_polys), list(b_items)
        for a, j in lowers:
            A = by[a]
            ap, ai = MM._layer_parts(A.result.plan, j, A.profile, drops_as_polys=True)
            b_polys += list(ap)
            b_items += list(ai)
        window = []
        for jj in range(2, min(ANGLE_WINDOW_LAYERS, k) + 1):
            wp, wi = MM._layer_parts(B.result.plan, k - jj, pu, drops_as_polys=True)
            window.append((jj, wp, wi))
        dz = pu.layer_height_mm
        tanc = math.tan(math.radians(pu.critical_angle_deg))
        cfg = _SupCfg(pu.droplet_mm, tanc, pu)
        zb = B.bottom(k)
        dz_j = pu.lean_dz_mm(dz, None)   # judged as SUPPORT judges the upper ink (its growth range's low end, if any)
        flags, _n, rec = _support_layer(k, zb / 1000.0 + dz / 2.0, polys, items, b_polys, b_items, dz_j, cfg, window)
        same = all(by[a].profile_ref == B.profile_ref for a, _ in lowers)
        jt = Joint(u, k, zb, list(lowers), same, allowed_step_um=dz_j / tanc * 1000.0)
        S = _support_region(polys, items, pu.droplet_mm, pu.arc_stroke_mm)
        Bg = _support_region(b_polys, b_items, pu.droplet_mm, pu.arc_stroke_mm)
        if S is not None:
            jt.upper_area_um2 = float(S.area) * 1e6
            jt.unsupported_area_um2 = float(S.area if Bg is None else S.difference(Bg).area) * 1e6
        if rec is not None:
            jt.overhang_area_um2 = sum(float(sp.area_um2) for sp in rec.spots)
        who = (f"body {u} ({B.profile_ref}) layer {k} at {zb:.4g} µm on "
               + ", ".join(f"body {a} ({by[a].profile_ref}) layer {j}" for a, j in lowers))
        for f in flags:
            jt.findings.append(Flag(f.severity, "INTERFACE", f"{who}: {f.message}", k=k, xy_mm=f.xy_mm,
                                    feature_id=f.feature_id, feature_ids=f.feature_ids))
        jt.superseded = [f for f in B.result.plan.flags if f.code in SUPERSEDED_CODES
                         and (f.k == k or (f.code == "OVERHANG" and f.k == k - 1))]
        out.append(jt)
    return out


def _sections(p: Placed, heights_um) -> dict:
    """The model's sections of a placed body at absolute heights (µm) → {z: shapely geometry or None} (cached)."""
    from shapely.ops import unary_union
    from .slicer.slice import section_polygons
    c = p.fp_cache.setdefault("model", {})
    todo = [z for z in heights_um if z not in c]
    if todo:
        for z, (polys, _n) in zip(todo, section_polygons(p.mesh, [z / 1000.0 for z in todo])):
            g = unary_union(polys) if polys else None
            c[z] = None if g is None or g.is_empty else g
    return {z: c[z] for z in heights_um}


def check_pairs(placed: Sequence[Placed]) -> list[PairReport]:
    """Every pair of bodies of different inks, on the model's own sections (as moved) at the same height — the middle
    of every layer of either body inside the height range both span: an overlap in volume (FAIL), a side contact
    (reported: height range, area = contact length × the first body's layer height, on its layers), a gap under the
    larger of the two inks' clearances (FAIL).  Each ink's clearance is `clearance_at_um` at that body's own layer
    count (its full height)."""
    out = []
    tol_mm = CONTACT_TOL_UM / 1000.0
    for ia, A in enumerate(placed):
        for B in placed[ia + 1:]:
            if A.profile_ref == B.profile_ref or not A.n_layers or not B.n_layers:
                continue
            cl = max(A.profile.clearance_at_um(A.n_layers), B.profile.clearance_at_um(B.n_layers))
            pr = PairReport(A.n, B.n, cl)
            (alo, ahi), (blo, bhi) = A.mesh.bounds, B.mesh.bounds
            reach = cl / 1000.0
            zlo, zhi = max(alo[2], blo[2]) * 1000.0, min(ahi[2], bhi[2]) * 1000.0
            if np.any(alo[:2] - reach > bhi[:2]) or np.any(blo[:2] - reach > ahi[:2]) or zhi <= zlo:
                continue
            za = [A.bottom(k) + A.h / 2.0 for k in range(A.n_layers)]
            zb = [B.bottom(k) + B.h / 2.0 for k in range(B.n_layers)]
            own_a = set(za)
            zs = sorted(z for z in set(za) | set(zb) if zlo < z < zhi)
            sa, sb = _sections(A, zs), _sections(B, zs)
            touch, over, near, gaps = [], [], [], []
            for z in zs:
                fa, fb = sa[z], sb[z]
                if fa is None or fb is None:
                    continue
                d = float(fa.distance(fb))
                gaps.append(d * 1000.0)
                if d <= tol_mm:
                    ov = float(fa.intersection(fb).area) if fa.intersects(fb) else 0.0
                    if ov > _tol_area_mm2(fa, fb):
                        over.append((z, ov * 1e6))
                    else:
                        touch.append(z)
                        if z in own_a:
                            ln = float(fa.boundary.intersection(fb.buffer(tol_mm)).length)
                            pr.contact_area_um2 += ln * 1000.0 * A.h
                elif d * 1000.0 < cl:
                    near.append((z, d * 1000.0))
            if not gaps:
                continue
            pr.min_gap_um = min(gaps)
            if touch:
                pr.contact_z_um = [min(touch), max(touch)]
            if over:
                pr.overlap_z_um = [min(z for z, _ in over), max(z for z, _ in over)]
                pr.overlap_max_area_um2 = max(a for _, a in over)
                pr.findings.append(Flag(Severity.FAIL, "BODY_OVERLAP",
                                        f"bodies {A.n} ({A.profile_ref}) and {B.n} ({B.profile_ref}) claim the same "
                                        f"space from {pr.overlap_z_um[0]:.4g} to {pr.overlap_z_um[1]:.4g} µm (up to "
                                        f"{pr.overlap_max_area_um2:.0f} µm² in one section) (ours)"))
            if near:
                dmin = min(d for _, d in near)
                pr.near_z_um = [min(z for z, _ in near), max(z for z, _ in near)]
                pr.findings.append(Flag(Severity.FAIL, "BODY_GAP",
                                        f"bodies {A.n} ({A.profile_ref}) and {B.n} ({B.profile_ref}) are {dmin:.3g} µm "
                                        f"apart without touching, under the larger clearance of the two inks "
                                        f"({cl:.3g} µm), from {pr.near_z_um[0]:.4g} to {pr.near_z_um[1]:.4g} µm: the "
                                        "gap would not stay open (ours)"))
            out.append(pr)
    return out


# --------------------------------------------------------------------------- #
# dependencies and the order of the ink runs
# --------------------------------------------------------------------------- #
@dataclass
class Run:
    index: int
    ink: str
    blocks: list                   # [(body, k_from, k_to)]  k_to exclusive
    z_lo_um: float = 0.0
    z_hi_um: float = 0.0
    printed_before_um: float = 0.0  # the tallest material printed in earlier runs (anywhere on the plate)

    def as_dict(self):
        return {"index": self.index, "ink": self.ink,
                "blocks": [{"body": b, "layers": [k0, k1], "n_layers": k1 - k0} for b, k0, k1 in self.blocks],
                "z_lo_um": round(self.z_lo_um, 6), "z_hi_um": round(self.z_hi_um, 6),
                "tallest_printed_before_um": round(self.printed_before_um, 6),
                "stands_above_this_run_start_um": round(max(0.0, self.printed_before_um - self.z_lo_um), 6)}


def dependencies(placed: Sequence[Placed], rests: Sequence[Rest]) -> dict[tuple, list]:
    """(body, k) → [(other body, j)] that must be printed first (besides the body's own layer k − 1)."""
    deps: dict[tuple, list] = {}
    for r in rests:
        deps.setdefault((r.upper, r.k), []).append((r.lower, r.j))
    return deps


def ink_graph(placed: Sequence[Placed], rests: Sequence[Rest]) -> dict[tuple, list]:
    """(ink under, ink on it) → the rests that make that ink come first (between different inks only)."""
    by = {p.n: p for p in placed}
    g: dict[tuple, list] = {}
    for r in rests:
        a, b = by[r.lower].profile_ref, by[r.upper].profile_ref
        if a != b:
            g.setdefault((a, b), []).append(r)
    return g


def _cycle(inks: list[str], g: dict) -> Optional[list[str]]:
    """A cycle of the ink graph as [x0, x1, …, x0], or None (depth first, inks in their order)."""
    nxt = {i: [b for (a, b) in g if a == i] for i in inks}
    state: dict[str, int] = {}
    path: list[str] = []

    def visit(i):
        state[i] = 1
        path.append(i)
        for j in sorted(nxt[i], key=inks.index):
            if state.get(j) == 1:
                return path[path.index(j):] + [j]
            if j not in state:
                c = visit(j)
                if c:
                    return c
        state[i] = 2
        path.pop()
        return None

    for i in inks:
        if i not in state:
            c = visit(i)
            if c:
                return c
    return None


def _rest_text(r: Rest, by: dict) -> str:
    return (f"body {r.upper} ({by[r.upper].profile_ref}) layer {r.k} at {r.z_um:.4g} µm rests on body {r.lower} "
            f"({by[r.lower].profile_ref}) layer {r.j}")


def refuse_alternating(placed: Sequence[Placed], rests: Sequence[Rest], inks: list[str]) -> None:
    """BodyError when the inks hold each other from below and above (an ink would print in two runs)."""
    g = ink_graph(placed, rests)
    cyc = _cycle(inks, g)
    if not cyc:
        return
    by = {p.n: p for p in placed}
    ev = [min(g[(a, b)], key=lambda r: (r.z_um, r.upper, r.k)) for a, b in zip(cyc, cyc[1:])]
    bodies = sorted({n for r in ev for n in (r.upper, r.lower)})
    if len(bodies) == 2:
        who = (f"bodies {bodies[0]} ({by[bodies[0]].profile_ref}) and {bodies[1]} ({by[bodies[1]].profile_ref}) pass "
               "through each other, each holding the other from below and above")
    else:
        who = "the inks " + ", ".join(cyc[:-1]) + " hold each other from below and above (bodies " \
              + ", ".join(map(str, bodies)) + ")"
    raise BodyError(f"{who}: " + "; and ".join(_rest_text(r, by) for r in ev)
                    + f" — {cyc[0]} would have to print in two runs, and the AJ300 prints one ink after another, "
                    "never alternating. Refused, nothing written: give these bodies one ink, or "
                    "move them apart (--move), or print the stack by height (--segments)")


def refuse_overlaps(pairs: Sequence[PairReport], placed: Sequence[Placed]) -> None:
    """BodyError when two bodies of different inks claim the same space (they pass through each other)."""
    by = {p.n: p for p in placed}
    for pr in pairs:
        if pr.overlap_z_um is not None:
            raise BodyError(f"bodies {pr.a} ({by[pr.a].profile_ref}) and {pr.b} ({by[pr.b].profile_ref}) pass "
                            f"through each other: they claim the same space from {pr.overlap_z_um[0]:.4g} to "
                            f"{pr.overlap_z_um[1]:.4g} µm (up to {pr.overlap_max_area_um2:.0f} µm² in one section) "
                            "(ours) — one ink cannot print inside another. Refused, nothing written: give them one "
                            "ink, or move them apart (--move)")


def schedule(placed: Sequence[Placed], rests: Sequence[Rest]) -> tuple[list[Run], dict]:
    """One run per ink, all of its bodies whole, the inks in an order where every ink comes after the inks under it
    (ties: the ink of the lowest body number).  Refused (BodyError) when no such order exists."""
    deps = dependencies(placed, rests)
    inks = []
    for p in sorted(placed, key=lambda q: q.n):
        if p.n_layers and p.profile_ref not in inks:
            inks.append(p.profile_ref)
    refuse_alternating(placed, rests, inks)
    g = ink_graph(placed, rests)
    order: list[str] = []
    left = list(inks)
    while left:
        i = next(x for x in left if not any((a, x) in g for a in left if a != x))
        order.append(i)
        left.remove(i)
    by = {p.n: p for p in placed}
    runs = []
    done_top = 0.0
    for i, ink in enumerate(order, 1):
        blocks = [(p.n, 0, p.n_layers) for p in sorted(placed, key=lambda q: q.n)
                  if p.profile_ref == ink and p.n_layers]
        lo = min(by[b].bottom(k0) for b, k0, _ in blocks)
        hi = max(by[b].bottom(k1) for b, _, k1 in blocks)
        runs.append(Run(i, ink, blocks, lo, hi, done_top))
        done_top = max(done_top, hi)
    info = {"method": "one run per ink, all of its bodies whole (inks are never alternated); every "
                      "ink after the inks under it (ties: the lowest body number's ink first)",
            "inks": inks, "runs": len(runs), "ink_changes": len(runs) - 1, "lower_bound_runs": len(inks),
            "lower_bound_changes": max(0, len(inks) - 1), "above_lower_bound": False,
            "dependencies": [{"body": b, "k": k, "after": [{"body": a, "j": j} for a, j in v]}
                             for (b, k), v in sorted(deps.items())]}
    return runs, info


# --------------------------------------------------------------------------- #
# one plan per run (the run's pieces sliced together), the files
# --------------------------------------------------------------------------- #
@dataclass
class RunResult:
    run: Run
    result: Any
    name: str
    profile: ProcessProfile
    lost: list = field(default_factory=list)      # RUN_LAYER_LOST findings
    replaced: list = field(default_factory=list)  # the run file's own findings a joint check replaces (row X)

    @property
    def plan(self):
        return self.result.plan

    @property
    def k_first(self) -> int:
        """The run file's first layer number on its ink's grid from the plate (Tartnik 1.7a A10, row X)."""
        return int(round(self.run.z_lo_um / float(self.profile.layer_height_um)))

    @property
    def own(self) -> list:
        """The run file's own findings that count (all but those a joint check replaced)."""
        ids = {id(f) for f in self.replaced}
        return [f for f in self.plan.flags if id(f) not in ids]

    def file_plan(self, first_file: Optional[str] = None):
        """The plan the run's FILE is written from: layer numbers on the ink's grid from the plate (+ k_first, heights
        + the run's start), and, for a run after the first, no calibration mark (file 1's; `lisp.bands`)."""
        q = MM.global_plan(self.plan, self.k_first, self.run.z_lo_um / 1000.0) if self.k_first else self.plan
        ref = getattr(self.plan, "reference_set", None)
        if ref is not None and self.k_first:     # the file's reference set on its layers from the plate (ajslice.refset)
            q.reference_set = ref.at(ref.slot, (self.k_first, self.k_first + self.plan.n_layers))
        if self.run.index > 1:
            from .lisp.bands import later_file_plan
            q = later_file_plan(q, first_file or f"{self.name.rsplit('_', 1)[0]}_R1.lsp")
        return q


def _whole(p: Placed, k0: int, k1: int) -> bool:
    top = float(p.mesh.bounds[1, 2]) * 1000.0
    return (k0 == 0 and k1 == p.n_layers and not any(p.move_um) and p.rounding_um == 0.0
            and abs(p.bottom(k1) - top) <= CONTACT_TOL_UM)


def run_mesh(run: Run, placed: Sequence[Placed], prepared_mesh):
    """The material of one run: each (body, layers) piece of the body's mesh, set on its ink's grid (shifted by its
    rounding) and cut at its first layer's bottom and its last layer's top.  When every piece is a whole body, not
    moved, already on the grid, the pieces are the model's own triangles in the model's order."""
    import trimesh
    by = {p.n: p for p in placed}
    if all(_whole(by[b], k0, k1) for b, k0, k1 in run.blocks):
        faces = np.sort(np.concatenate([by[b].body.faces for b, _, _ in run.blocks]))
        if len(faces) == len(prepared_mesh.faces):
            return prepared_mesh
        return prepared_mesh.submesh([faces], append=True, repair=False)
    parts = []
    for b, k0, k1 in run.blocks:
        p = by[b]
        m = p.mesh.copy()
        dz = (p.z_start_um - float(p.mesh.bounds[0, 2]) * 1000.0) / 1000.0     # onto the grid (incl. float noise)
        if dz != 0.0:
            m.apply_translation([0, 0, dz])
        parts.append(MM.cut_piece(m, p.bottom(k0) / 1000.0, p.bottom(k1) / 1000.0))
    return trimesh.util.concatenate(parts)


def slice_runs(runs: Sequence[Run], placed: Sequence[Placed], prepared, *, name: str, source: str,
               settings: Optional[dict] = None, workers: Optional[int] = None, progress=None) -> list[RunResult]:
    from .pipeline import slice_mesh_obj
    kw = dict(settings or {})
    for k in ("name", "z0_mm", "center_xy"):
        kw.pop(k, None)
    P, note = prepared
    by = {p.n: p for p in placed}
    out = []
    for r in runs:
        prof = by[r.blocks[0][0]].profile
        nm = f"{name}_R{r.index}"
        res = slice_mesh_obj(run_mesh(r, placed, P), prof, name=nm, center_xy=False, source_stl=source,
                             progress=progress, workers=workers, **kw)
        res.plan.name = nm
        whole_model = len(runs) == 1 and all(_whole(by[b], k0, k1) for b, k0, k1 in r.blocks) \
            and len(r.blocks) == len(placed)
        res.plan.scale_note = note if whole_model else (
            f"{note}; run {r.index} of {len(runs)} ({r.ink}): "
            + ", ".join(f"body {b} layers {k0 + 1}-{k1}" for b, k0, k1 in r.blocks)
            + f", from {r.z_lo_um:.6g} µm (layer k = 0 there) (ours)")
        want = int(round((r.z_hi_um - r.z_lo_um) / prof.layer_height_um))
        if res.plan.n_layers != want:
            raise RuntimeError(f"run {r.index}: the slicer made {res.plan.n_layers} layers where the schedule gives "
                               f"{want} ({r.z_lo_um:g}–{r.z_hi_um:g} µm) — not written; report this")
        out.append(RunResult(r, res, nm, prof, lost_layers(r, res.plan, by)))
    return out


def lost_layers(r: Run, plan, by: dict) -> list:
    """FAIL findings for run-file layers that print nothing where the bodies' own slices have material (the run's
    pieces sliced together lost a layer — seen with two touching bodies, see the AJ-MM2 report)."""
    out = []
    h = by[r.blocks[0][0]].h
    have = {L.k: bool(L.polygons) for L in plan.layers}
    for b, k0, k1 in r.blocks:
        p = by[b]
        for k in range(k0, k1):
            kr = int(round((p.bottom(k) - r.z_lo_um) / h))
            L = next((x for x in p.result.plan.layers if x.k == k), None)
            if L is not None and L.polygons and not have.get(kr, False):
                out.append(Flag(Severity.FAIL, "RUN_LAYER_LOST",
                                f"run {r.index} ({r.ink}) layer {kr} ({p.bottom(k):.4g} µm) prints nothing, but body "
                                f"{b} alone has material there (layer {k}): the run's pieces sliced together lost "
                                "it — not printable as written; report this", k=kr))
    return out


def replace_run_findings(runs_res: Sequence[RunResult], placed: Sequence[Placed], joints: Sequence[Joint]) -> None:
    """Row X: a run file's own findings of the SUPERSEDED_CODES on a layer a joint check judged (a body resting on
    another body: the run's slice may not see the body under it) are replaced by that joint check, as the body's own
    are; with several bodies in the run, only a finding inside the resting body's layer (or one with no place when the
    run holds that body alone)."""
    by = {p.n: p for p in placed}
    for rr in runs_res:
        rr.replaced = []
        h = float(rr.profile.layer_height_um)
        mine = {b for b, _, _ in rr.run.blocks}
        for jt in joints:
            if jt.upper not in mine:
                continue
            B = by[jt.upper]
            kr = int(round((B.bottom(jt.k) - rr.run.z_lo_um) / h))
            fp = B.footprint(jt.k)
            zone = None if fp is None else fp.buffer(float(B.profile.droplet_mm))
            for f in rr.plan.flags:
                if f.code not in SUPERSEDED_CODES or not (f.k == kr or (f.code == "OVERHANG" and f.k == kr - 1)):
                    continue
                if f.xy_mm is None:
                    ok = len(mine) == 1
                else:
                    from shapely.geometry import Point
                    ok = zone is not None and zone.covers(Point(f.xy_mm))
                if ok and all(f is not g for g in rr.replaced):
                    rr.replaced.append(f)


def _key(f: Flag, z_um: Optional[float]):
    xy = None if f.xy_mm is None else (round(f.xy_mm[0] * 1e4), round(f.xy_mm[1] * 1e4))
    return (f.severity, f.code, None if z_um is None else round(z_um, 3), xy)


def judged_findings(placed, joints, pairs, runs_res=()) -> dict:
    """The findings that decide: each body's own (less those a joint check superseded), the joints', the pairs',
    a run file that lost a layer, and (row X) each run file's own findings less those a joint check replaced and
    those that are already a body's own finding (same severity, code, height and place)."""
    sup = {(j.upper, id(f)) for j in joints for f in j.superseded}
    own = {p.n: [f for f in p.result.plan.flags if (p.n, id(f)) not in sup] for p in placed}
    seen = {_key(f, None if f.k is None else p.bottom(f.k)) for p in placed for f in own[p.n]}
    runs = {}
    for rr in runs_res:
        h = float(rr.profile.layer_height_um)
        runs[rr.run.index] = [f for f in rr.own
                              if _key(f, None if f.k is None else rr.run.z_lo_um + f.k * h) not in seen]
    return {"own": own, "joints": [f for j in joints for f in j.findings],
            "pairs": [f for pr in pairs for f in pr.findings] + [f for rr in runs_res for f in rr.lost],
            "runs": runs}


def _counts(flags) -> tuple[int, int]:
    return MM._flag_counts(flags)


def n_fail(judged: dict) -> int:
    return (sum(_counts(v)[0] for v in judged["own"].values()) + _counts(judged["joints"])[0]
            + _counts(judged["pairs"])[0] + sum(_counts(v)[0] for v in judged.get("runs", {}).values()))


def run_sheet(name, placed, runs_res, sched, joints, pairs, notes, files, summaries, demo_note="") -> str:
    from .lisp.emit import LAB_ROUTE
    judged = judged_findings(placed, joints, pairs, runs_res)
    L = [f"# {name} — multi-material run sheet (by body)", ""]
    if demo_note:
        L += [f"**{demo_note}**", ""]
    L.append(f"generated by ajslice multi --bodies | {len(placed)} bodies, {len(sched['inks'])} ink(s), "
             f"{len(runs_res)} run file(s) IN ORDER | ink changes {sched['ink_changes']} (least possible "
             f"{sched['lower_bound_changes']}) (ours)")
    L += ["", f"**Lab route (each file):** {LAB_ROUTE}", "",
          f"**Between files:** change the ink {MM.INK_CHANGE_NOTE}. All files share XY 0,0 (the plate frame): "
          f"never re-centre, never move the substrate. RAISE Z is {MM.Z_DATUM} — not cumulative.", "",
          f"_{MM.NOT_DECIDED}._", "", "## Bodies", "",
          "| body | ink / profile | moved dx, dy, dz µm | first layer on the ink's grid | layers | height µm (ours) | "
          "own checks (FAIL / WARN, after the joint checks) |", "|---|---|---|---|---|---|---|"]
    for p in placed:
        f_, w_ = _counts(judged["own"][p.n])
        L.append(f"| {p.n} | {p.profile_ref} ({p.profile.preset_label}) | {p.move_um[0]:g}, {p.move_um[1]:g}, "
                 f"{p.move_um[2]:g} | {p.k0} ({p.z_start_um:.4g} µm; rounding {p.rounding_um:+.4g}) | {p.n_layers} × "
                 f"{p.h:g} µm | {p.z_start_um:.4g}–{p.top_um:.4g} | FAIL {f_} WARN {w_} |")
    L += ["", "## Runs, in order", "",
          "| order | file | ink / profile | bodies (layers) | from–to µm (ours) | RAISE Z before it µm (ours) | tallest "
          "material printed before µm (ours) | est. time (ours) | predicted features (ours) | layer numbers in the file "
          "| the file's own checks (ours) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for rr, f, sm in zip(runs_res, files, summaries):
        r = rr.run
        bl = "; ".join(f"body {b}: {k0 + 1}–{k1}" for b, k0, k1 in r.blocks)
        f_, w_ = _counts(rr.own)
        L.append(f"| {r.index} | {Path(f).name} | {r.ink} | {bl} | {r.z_lo_um:.4g}–{r.z_hi_um:.4g} | "
                 f"+{r.z_lo_um:.4g} | {r.printed_before_um:.4g} | {MM._time_text(sm)} | "
                 f"{rr.plan.predicted_features()} | {rr.k_first}–{rr.k_first + rr.plan.n_layers - 1} | FAIL {f_} "
                 f"WARN {w_}" + (f" ({len(rr.replaced)} replaced by the joint checks)" if rr.replaced else "") + " |")
    for rr in runs_res:
        for x in rr.lost:
            L.append(f"\n**FAIL: {x.message}**")
    L += ["", "The tallest material printed before a run is taken over the whole plate; it is information only "
              "(the nozzle is usually far above the tallest printed feature).", "",
          "Every ink prints in one run, one file (the inks are never alternated). Inside each file "
          "the layers are numbered on its ink's layer grid from the plate (its first layer is k = its start height / "
          "the ink's layer height), so the arc start angle goes on as in one plan from the plate. A run file's own "
          "checks see only that run's material: a finding of theirs on a layer that rests on another body is replaced "
          "by the joint check below (counted in the column above); every other finding of the file counts in the "
          "total.", "",
          "## Where bodies meet (ours)", ""]
    for jt in joints:
        lw = ", ".join(f"body {a} layer {j}" for a, j in jt.lowers)
        L.append(f"- resting: body {jt.upper} layer {jt.k} ({jt.z_um:.4g} µm) on {lw}"
                 f"{' (same ink)' if jt.same_ink else ''}: {jt.worst.upper()} — allowed step "
                 f"{jt.allowed_step_um:.3g} µm; nothing under {jt.unsupported_area_um2:.0f} of "
                 f"{jt.upper_area_um2:.0f} µm²")
        for f in jt.findings[:6]:
            L.append(f"  - {f.severity.value.upper()}: {f.message}")
        if jt.superseded:
            L.append(f"  - replaces {len(jt.superseded)} of the body's own finding(s) on that layer "
                     f"({', '.join(sorted({f.code for f in jt.superseded}))})")
    for pr in pairs:
        d = pr.as_dict()
        if d["side_contact"]:
            L.append(f"- bonded side contact: bodies {pr.a} and {pr.b}, {pr.contact_z_um[0]:.4g}–"
                     f"{pr.contact_z_um[1]:.4g} µm, area {pr.contact_area_um2:.0f} µm² — {BOND_NOTE}")
        for f in pr.findings:
            L.append(f"- {f.severity.value.upper()}: {f.message}")
        if not d["side_contact"] and not pr.findings:
            L.append(f"- bodies {pr.a} and {pr.b}: {pr.min_gap_um:.4g} µm apart at the closest (clearance "
                     f"{pr.clearance_um:.4g} µm): OK")
    if not joints and not pairs:
        L.append("- none")
    if notes:
        L += ["", "**Arithmetic notes (ours):**", ""] + [f"- {n}" for n in notes]
    L += ["", "**Process values and provenance, per ink:**", ""]
    seen = set()
    for p in placed:
        if p.profile_ref in seen:
            continue
        seen.add(p.profile_ref)
        L.append(f"- {p.profile_ref}:")
        L += [f"  - {ln}" for ln in p.profile.provenance_lines(named=True)]
    L += ["", "## Step checklist", ""]
    from .lisp.bands import mark_find_step
    mark = bool(runs_res) and bool(runs_res[0].plan.cal_box_mm) and len(runs_res) > 1
    if mark:
        L += [f"{MM.MARK_ONCE_SHEET} ({Path(files[0]).name}).", ""]
    for i, (rr, f) in enumerate(zip(runs_res, files)):
        r = rr.run
        L.append(f"### {r.index}) {Path(f).name} — {r.ink}")
        L.append("0) open a NEW, empty drawing for this file [VERIFY in AutoCAD]")
        L.append(f"1) APPLOAD `{Path(f).name}` → type `{Path(f).stem}`, Enter → VMTools extension → .prg")
        L.append(f"2) confirm feature count = predicted {rr.plan.predicted_features()} (ours)"
                 + (" + 1 calibration box" if i == 0 and rr.plan.cal_box_mm else ""))
        n = 3
        if i and runs_res[i - 1].run.ink != r.ink:
            L.append(f"{n}) change the ink to {r.ink} {MM.INK_CHANGE_NOTE}")
            n += 1
        if i and mark:                             # Tartnik 1.7a A10: the mark is file 1's only
            L.append(mark_find_step(n, Path(files[0]).name))
            n += 1
        L.append(f"{n}) set scan speed {rr.profile.scan_speed_mm_s:g} mm/s (focus ratio {rr.profile.focus_ratio:g})")
        L.append(f"{n + 1}) RAISE nozzle Z by +{r.z_lo_um:.6g} µm — {MM.Z_DATUM}"
                 + ("  (datum — no raise)" if r.z_lo_um == 0 else ""))
        L.append(f"{n + 2}) run")
        L.append("")
    L.append(f"_{MM.CALC_NOTE}; bodies, rounding, dependencies, the schedule, contacts and gaps._")
    return "\n".join(L) + "\n"


def build_summary(name, source, bodies, placed, runs_res, sched, rests, joints, pairs, notes, files, summaries,
                  demo_note="") -> dict:
    judged = judged_findings(placed, joints, pairs, runs_res)
    bl = []
    for p in placed:
        d = p.body.as_dict()
        f_, w_ = _counts(judged["own"][p.n])
        d.update({"profile": p.profile_ref, "profile_label": p.profile.preset_label, "move_um": list(p.move_um),
                  "layer_height_um": p.h, "first_layer_on_grid": p.k0, "z_start_um": round(p.z_start_um, 6),
                  "rounding_um": round(p.rounding_um, 6), "n_layers": p.n_layers, "top_um": round(p.top_um, 6),
                  "fail": f_, "warn": w_,
                  "own_findings": [_flag_dict(f) for f in judged["own"][p.n] if f.severity != Severity.INFO]})
        bl.append(d)
    runs = []
    for rr, f, sm in zip(runs_res, files, summaries):
        d = rr.run.as_dict()
        f_, w_ = _counts(rr.own)
        d.update({"file": Path(f).name, "predicted_features": rr.plan.predicted_features(),
                  "first_layer_number": rr.k_first, "fail": f_, "warn": w_,
                  "replaced_by_joint_checks": [_flag_dict(x) for x in rr.replaced],
                  "calibration_mark": bool(rr.plan.cal_box_mm) and rr.run.index == 1,
                  "lost_layers": [_flag_dict(x) for x in rr.lost],
                  "est_time": MM._time_text(sm), "z_raise_um": round(rr.run.z_lo_um, 6)})
        runs.append(d)
    return {"tool": "ajslice multi", "name": name, "source": source, "method": "by body (method 1)",
            "bodies": bl, "moves": {str(p.n): list(p.move_um) for p in placed if any(p.move_um)},
            "rests": [r.as_dict() for r in rests], "joints": [j.as_dict() for j in joints],
            "pairs": [p.as_dict() for p in pairs], "schedule": sched, "runs": runs, "notes": list(notes),
            "fail": n_fail(judged), "z_raise_basis": MM.Z_DATUM,
            "ink_change": f"change the ink {MM.INK_CHANGE_NOTE}",
            "not_decided": MM.NOT_DECIDED, "bond": BOND_NOTE,
            "calculations_note": MM.CALC_NOTE, "demonstration": demo_note or None, "files": []}


def write_outputs(out: Path, name: str, source: str, bodies, placed, runs_res, sched, rests, joints, pairs, notes,
                  demo_note: str = "", left_out=()) -> list[Path]:
    from .lisp.emit import emit_lisp
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files, summaries = [], []
    for rr in runs_res:
        rep = rr.result.summary()
        summaries.append(rep)
        files.append(emit_lisp(rr.file_plan(files[0].name if files else None), out, slice_report=rep).path)
    sheet = out / f"{name}_multimat_runsheet.md"
    sheet.write_text(run_sheet(name, placed, runs_res, sched, joints, pairs, notes, files, summaries, demo_note),
                     encoding="utf-8")
    js = out / "multimat_summary.json"
    d = build_summary(name, source, bodies, placed, runs_res, sched, rests, joints, pairs, notes, files, summaries,
                      demo_note)
    if left_out:                                   # only when a body was left out: every other record is unchanged
        d["left_out"] = [{"body": n, "why": why} for n, why in left_out]
    extra = []
    if runs_res and getattr(runs_res[0].plan, "reference_set", None) is not None:   # one reference set per run file
        from . import refset
        fp = [(rr.file_plan(files[0].name), f.name, None) for rr, f in zip(runs_res, files)]
        d["reference_set"] = refset.print_block(fp)
        ref_csv = out / runs_res[0].plan.reference_set.sheet
        ref_csv.write_text(refset.sheet_csv(refset.sheet_rows(runs_res[0].plan, name=name, files=fp)),
                           encoding="utf-8")
        extra = [ref_csv]
    d["files"] = [p.name for p in files] + [sheet.name, js.name] + [p.name for p in extra]
    js.write_text(json.dumps(d, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return files + [sheet, js] + extra


# --------------------------------------------------------------------------- #
# --list-bodies: the table and the numbered picture
# --------------------------------------------------------------------------- #
BODY_COLOURS = ("#2a78b5", "#d9822b", "#3c9a4a", "#b8403c", "#7f5fb0", "#8c6239", "#c45ca2", "#6b6b6b",
                "#a9a22c", "#2aa5b0")


def bodies_table(bodies: Sequence[Body]) -> str:
    L = ["| body | closed | size x × y × z µm | height range µm | volume µm³ | centre x, y, z µm |",
         "|---|---|---|---|---|---|"]
    for b in bodies:
        d = b.as_dict()
        sx, sy, sz = d["size_um"]
        vol = "—" if d["volume_um3"] is None else f"{d['volume_um3']:.4g}"
        cx, cy, cz = d["centre_um"]
        L.append(f"| {b.number} | {'yes' if b.closed else 'no'}{'' if b.shells == 1 else f' ({b.shells - 1} cavity)'}"
                 f" | {sx:.4g} × {sy:.4g} × {sz:.4g} | {d['z_um'][0]:.4g}–{d['z_um'][1]:.4g} | {vol} | "
                 f"{cx:.4g}, {cy:.4g}, {cz:.4g} |")
    return "\n".join(L) + "\n"


def bodies_picture(bodies: Sequence[Body], path: Path, title: str = "") -> Path:
    """Top view and side view (from −y), each body's triangles in its own colour with its number at its centre."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    fig, axs = plt.subplots(1, 2, figsize=(11, 5))
    for ax, (i, j), lab in ((axs[0], (0, 1), "top view (x, y µm)"), (axs[1], (0, 2), "side view from −y (x, z µm)")):
        for b in bodies:
            col = BODY_COLOURS[(b.number - 1) % len(BODY_COLOURS)]
            tri = np.asarray(b.mesh.triangles)[:, :, [i, j]] * 1000.0
            ax.add_collection(PolyCollection(tri, facecolors=col, edgecolors="none", alpha=0.55))
            c = np.asarray(b.centre_mm)[[i, j]] * 1000.0
            ax.text(c[0], c[1], str(b.number), ha="center", va="center", fontsize=13, weight="bold", color="black",
                    bbox=dict(boxstyle="circle,pad=0.25", fc="white", ec=col, lw=2))
        ax.autoscale()
        ax.set_aspect("equal")
        ax.set_title(lab, fontsize=10)
        ax.grid(alpha=0.25)
    fig.suptitle(title or "bodies, numbered (z, then y, then x of each body's centre)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# the whole method, for the CLI and the tests
# --------------------------------------------------------------------------- #
@dataclass
class Outcome:
    name: str
    source: str
    prepared: Any
    bodies: list
    placed: list
    notes: list
    rests: list
    joints: list
    pairs: list
    runs: list
    sched: dict
    runs_res: list
    left_out: list = field(default_factory=list)   # [(body number, why)]: printed nothing, not sliced

    @property
    def fails(self) -> int:
        return n_fail(judged_findings(self.placed, self.joints, self.pairs, self.runs_res))

    def write(self, out: Path, demo_note: str = "") -> list[Path]:
        return write_outputs(out, self.name, self.source, self.bodies, self.placed, self.runs_res, self.sched,
                             self.rests, self.joints, self.pairs, self.notes, demo_note, left_out=self.left_out)


def load_bodies(stl_path, *, target_height_mm=None, scale=None, center_xy=True):
    """(prepared (mesh, note), bodies) — the model repaired, scaled and centred once, then split."""
    from .io.stl import load_mesh
    prepared = MM.prepared_model(load_mesh(stl_path), target_height_mm=target_height_mm, scale=scale,
                                 center_xy=center_xy)
    return prepared, split_bodies(prepared[0])


def plan_by_body(stl_path, body_text: Optional[str], default: Optional[str] = None, moves: Sequence[str] = (), *,
                 name: str = "Sliced_part", target_height_mm=None, scale=None, center_xy=True,
                 settings: Optional[dict] = None, workers: Optional[int] = None, progress=None,
                 loaded=None, write_runs: bool = True, values: Optional[dict] = None) -> Outcome:
    """Bodies → inks and moves → each body sliced → rests, joints, pairs → schedule → one plan per run.  Raises
    BodyError for what cannot be (nothing is written here).  `values`: the user's critical angle, arc diameter and
    layer height for every ink (`multimat.resolve_profile`); None: each ink's preset values, as before."""
    prepared, bodies = loaded or load_bodies(stl_path, target_height_mm=target_height_mm, scale=scale,
                                             center_xy=center_xy)
    bmap = parse_body_map(body_text)
    mv = parse_moves(moves)
    kept, left = sort_out(bodies, bmap, default, mv, values)  # empty shells and layerless bodies print nothing
    refs = assign_profiles(kept, bmap, default)
    placed, notes = place(kept, refs, mv, values)
    notes = left_out_notes(left) + notes
    src = Path(stl_path).name
    slice_bodies(placed, name=name, source=src, settings=settings, workers=workers, progress=progress)
    rests = find_rests(placed)
    hang = hanging(placed, rests)
    if hang:
        raise BodyError(f"bod{'y' if len(hang) == 1 else 'ies'} {', '.join(map(str, hang))} would hang in the air: "
                        "its first layer is above the plate and rests on no other body (set it down with --move "
                        "n:0,0,dz, or move it onto another body)")
    joints = check_joints(placed, rests)
    pairs = check_pairs(placed)
    refuse_overlaps(pairs, placed)                   # Inks do not pass through each other
    runs, sched = schedule(placed, rests)            # one run per ink, or refused
    runs_res = slice_runs(runs, placed, prepared, name=name, source=src, settings=settings, workers=workers,
                          progress=progress) if write_runs else []
    replace_run_findings(runs_res, placed, joints)
    return Outcome(name, src, prepared, bodies, placed, notes, rests, joints, pairs, runs, sched, runs_res, left)
