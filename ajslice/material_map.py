"""
ajslice.material_map — the material map kept with a project: which ink each part of the model prints with (Qt-free:
the app, the multi-material sheet and the views read it; the command line takes what it compiles to).

The map holds

* **bodies** — the parts of the model separated by gaps, found automatically (`detect_bodies`: the multi-material
  body sort-out, `multimat_bodies.split_bodies` on the model prepared as the command line prepares it), numbered as
  the command line numbers them (`multi --list-bodies`); each with an optional **label** the user gives it.  Empty
  shells (no volume) are listed but take no ink.  The facts kept per body (face count, closed, empty) tell a map made
  for another model, or for the model another way up, from this one (`check_bodies`).
* **groups** — a name, an **ink** (a preset id as `multi --bodies` takes it, e.g. ``300-LFP``; the built-in ink records
  are one per preset), a **colour** (display only) and the bodies in it.  A body is in at most one group.
* **Z bands** — bands by height from the plate up, each with an ink and its top (µm above the plate; the last band runs
  to the model's top).  They compile to `multi --segments`: each band's thickness in µm, the last ``top``; the command
  line rounds a thickness to whole layers of its ink and says so (`multimat.plan_segments`).
* a **default ink** — the ink of every body in no group (`multi --default`).
* the **method** the map was last edited for: ``"body"`` (groups) or ``"height"`` (Z bands); the program prints either
  one way or the other (a model is split by body or by height, not both at once).

Compiled (`body_map_text`, `default_ink`, `segments_text`), the map gives exactly the text `ajslice multi` takes, so a
sheet that slices the map writes the files the command line writes for the same text.

Nothing here holds a process value; every height is the model's (µm, ours).  A colour is for the screen only: no result
reads it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

SCHEMA = "ajslice.material_map/1"
METHODS = ("body", "height")

#: the colours new groups and bands take in turn (display only: no result reads a colour; the user can change any)
COLOURS = ("#4C9BE8", "#E8804C", "#5DBB63", "#C86DD7", "#E8C547", "#4CC7C2", "#E85C7A", "#9AA0A6")


class MapError(ValueError):
    """An edit the map refuses (one sentence naming what is wrong; the map is unchanged)."""


# --------------------------------------------------------------------------- #
# the parts of the map
# --------------------------------------------------------------------------- #
@dataclass
class BodyFacts:
    """One body as the body sort-out found it (its number is the command line's), and the user's label."""
    number: int
    faces: int
    closed: bool = True
    empty: bool = False            # an empty shell (no volume): listed, takes no ink, never sliced
    z_um: tuple = (0.0, 0.0)       # its height span at the size it was found (µm), for the panel's text only
    label: str = ""

    def name(self) -> str:
        """The label, else "Body n"."""
        return self.label.strip() or f"Body {self.number}"

    def as_dict(self) -> dict:
        return {"number": int(self.number), "faces": int(self.faces), "closed": bool(self.closed),
                "empty": bool(self.empty), "z_um": [round(float(v), 3) for v in self.z_um], "label": self.label}

    @classmethod
    def from_dict(cls, d: dict) -> "BodyFacts":
        z = d.get("z_um") or (0.0, 0.0)
        return cls(int(d["number"]), int(d.get("faces") or 0), bool(d.get("closed", True)), bool(d.get("empty")),
                   (float(z[0]), float(z[1])), str(d.get("label") or ""))


@dataclass
class Group:
    """A group of bodies printed with one ink."""
    name: str
    ink: Optional[str] = None      # a preset id (`multi --bodies` text); None: not chosen yet (its bodies take the default)
    colour: str = COLOURS[0]
    bodies: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"name": self.name, "ink": self.ink, "colour": self.colour, "bodies": sorted(int(n) for n in self.bodies)}

    @classmethod
    def from_dict(cls, d: dict) -> "Group":
        return cls(str(d.get("name") or ""), (str(d["ink"]) if d.get("ink") else None),
                   str(d.get("colour") or COLOURS[0]), sorted(int(n) for n in (d.get("bodies") or ())))


@dataclass
class ZBand:
    """A band by height: its ink, up to `top_um` above the plate (None: to the model's top)."""
    ink: str
    top_um: Optional[float] = None
    colour: str = COLOURS[0]

    def as_dict(self) -> dict:
        return {"ink": self.ink, "top_um": None if self.top_um is None else float(self.top_um), "colour": self.colour}

    @classmethod
    def from_dict(cls, d: dict) -> "ZBand":
        top = d.get("top_um")
        return cls(str(d.get("ink") or ""), None if top is None else float(top), str(d.get("colour") or COLOURS[0]))


def _num(v: float) -> str:
    """A number as the command line is given it: the short form when it reads back to the same float, else every
    digit (the sheet's own rule, `services.multimat._num_text`)."""
    f = float(v)
    s = f"{f:g}"
    return s if float(s) == f else repr(f)


# --------------------------------------------------------------------------- #
# the map
# --------------------------------------------------------------------------- #
class MaterialMap:
    """The material map of one model (see the module doc).  Every edit either applies or raises MapError."""

    def __init__(self) -> None:
        self.model_sha: Optional[str] = None
        self.bodies: dict[int, BodyFacts] = {}
        self.groups: list[Group] = []
        self.z_bands: list[ZBand] = []
        self.default_ink: Optional[str] = None
        self.method: Optional[str] = None

    # ------------------------------------------------------------------ storage
    def to_dict(self) -> dict:
        return {"schema": SCHEMA, "model_sha": self.model_sha,
                "bodies": [self.bodies[n].as_dict() for n in sorted(self.bodies)],
                "groups": [g.as_dict() for g in self.groups], "z_bands": [b.as_dict() for b in self.z_bands],
                "default_ink": self.default_ink, "method": self.method}

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "MaterialMap":
        """A map from `to_dict` (None or {}: an empty map).  A map of another schema raises MapError."""
        m = cls()
        if not d:
            return m
        if d.get("schema") not in (None, SCHEMA):
            raise MapError(f"not a material map this version reads (schema {d.get('schema')!r}, this version reads "
                           f"{SCHEMA})")
        m.model_sha = d.get("model_sha") or None
        m.bodies = {int(b["number"]): BodyFacts.from_dict(b) for b in d.get("bodies") or ()}
        m.groups = [Group.from_dict(g) for g in d.get("groups") or ()]
        m.z_bands = [ZBand.from_dict(b) for b in d.get("z_bands") or ()]
        m.default_ink = d.get("default_ink") or None
        meth = d.get("method")
        m.method = meth if meth in METHODS else None
        return m

    def copy(self) -> "MaterialMap":
        return MaterialMap.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        return isinstance(other, MaterialMap) and self.to_dict() == other.to_dict()

    def is_empty(self) -> bool:
        """Nothing the user set: no label, no group, no band, no default ink."""
        return not (self.groups or self.z_bands or self.default_ink
                    or any(b.label.strip() for b in self.bodies.values()))

    # ------------------------------------------------------------------ bodies
    def matches(self, model_sha: Optional[str]) -> bool:
        """The map was made for this model (this way up), or for none yet."""
        return self.model_sha is None or model_sha is None or self.model_sha == model_sha

    def set_bodies(self, facts: Iterable[BodyFacts], model_sha: Optional[str] = None) -> None:
        """The bodies the sort-out found for the model `model_sha`.  The labels of a map made for the same model are
        kept; a group keeps only bodies that still exist."""
        old = self.bodies if self.matches(model_sha) else {}
        self.bodies = {}
        for f in facts:
            f = BodyFacts(int(f.number), int(f.faces), bool(f.closed), bool(f.empty), tuple(f.z_um), f.label)
            prev = old.get(f.number)
            if prev is not None and not f.label and prev.faces == f.faces:
                f.label = prev.label
            self.bodies[f.number] = f
        if model_sha is not None:
            self.model_sha = model_sha
        for g in self.groups:
            g.bodies = [n for n in g.bodies if n in self.bodies and not self.bodies[n].empty]

    def check_bodies(self, facts: Iterable[Any]) -> Optional[str]:
        """None when `facts` (BodyFacts, or bodies / sheet rows with `.number` and `.faces`) are the map's bodies by
        number and face count; else one sentence saying how they differ (the map was made for another model or way
        up)."""
        got = {int(getattr(f, "number")): int(len(f.faces) if hasattr(f.faces, "__len__") else f.faces)
               for f in facts}
        want = {n: b.faces for n, b in self.bodies.items()}
        if not want:
            return None
        if set(got) != set(want):
            return (f"The material map lists {len(want)} bodies; this model has {len(got)}: it was made for another "
                    "model or way up")
        diff = sorted(n for n in want if got[n] != want[n])
        if diff:
            return (f"Body {', '.join(map(str, diff))} differs from the material map's (another model or way up): "
                    "the map's body inks are not used")
        return None

    def offered(self) -> list[int]:
        """The body numbers that can take an ink (not empty shells), ascending."""
        return sorted(n for n, b in self.bodies.items() if not b.empty)

    def empty_shells(self) -> list[int]:
        return sorted(n for n, b in self.bodies.items() if b.empty)

    def _body(self, n: int) -> BodyFacts:
        b = self.bodies.get(int(n))
        if b is None:
            raise MapError(f"the model has no body {n} (bodies 1–{len(self.bodies)})" if self.bodies else
                           "no bodies found yet")
        return b

    def label_of(self, n: int) -> str:
        """The body's label, else "Body n"."""
        b = self.bodies.get(int(n))
        return b.name() if b is not None else f"Body {n}"

    def set_label(self, n: int, text: str) -> None:
        self._body(n).label = str(text or "").strip()

    # ------------------------------------------------------------------ groups
    def group(self, name: str) -> Optional[Group]:
        key = str(name or "").strip()
        return next((g for g in self.groups if g.name == key), None)

    def group_names(self) -> list[str]:
        return [g.name for g in self.groups]

    def next_colour(self) -> str:
        used = {g.colour.lower() for g in self.groups} | {b.colour.lower() for b in self.z_bands}
        return next((c for c in COLOURS if c.lower() not in used), COLOURS[len(self.groups) % len(COLOURS)])

    def new_group_name(self) -> str:
        i = len(self.groups) + 1
        while self.group(f"Group {i}") is not None:
            i += 1
        return f"Group {i}"

    def add_group(self, name: Optional[str] = None, ink: Optional[str] = None, colour: Optional[str] = None) -> Group:
        name = str(name or "").strip() or self.new_group_name()
        if self.group(name) is not None:
            raise MapError(f"a group named {name!r} exists already")
        g = Group(name, (str(ink).strip() or None) if ink else None, colour or self.next_colour(), [])
        self.groups.append(g)
        return g

    def remove_group(self, name: str) -> None:
        g = self._group(name)
        self.groups.remove(g)

    def _group(self, name: str) -> Group:
        g = self.group(name)
        if g is None:
            raise MapError(f"no group named {name!r}")
        return g

    def rename_group(self, old: str, new: str) -> None:
        g = self._group(old)
        new = str(new or "").strip()
        if not new:
            raise MapError("a group needs a name")
        if new != g.name and self.group(new) is not None:
            raise MapError(f"a group named {new!r} exists already")
        g.name = new

    def set_group_ink(self, name: str, ink: Optional[str]) -> None:
        self._group(name).ink = (str(ink).strip() or None) if ink else None

    def set_group_colour(self, name: str, colour: str) -> None:
        self._group(name).colour = str(colour)

    def assign(self, n: int, group: Optional[str]) -> None:
        """Body `n` into `group` (out of any other); None: into no group (it takes the default ink)."""
        b = self._body(n)
        if group is not None:
            g = self._group(group)
            if b.empty:
                raise MapError(f"body {n} is an empty shell (no volume): it prints nothing and takes no ink")
        for other in self.groups:
            if b.number in other.bodies:
                other.bodies.remove(b.number)
        if group is not None:
            g.bodies = sorted(set(g.bodies) | {b.number})

    def group_of(self, n: int) -> Optional[Group]:
        return next((g for g in self.groups if int(n) in g.bodies), None)

    def set_default_ink(self, ink: Optional[str]) -> None:
        self.default_ink = (str(ink).strip() or None) if ink else None

    def set_method(self, method: Optional[str]) -> None:
        if method is not None and method not in METHODS:
            raise MapError(f"method {method!r}: 'body' or 'height'")
        self.method = method

    # ------------------------------------------------------------------ inks and colours
    def ink_of_body(self, n: int) -> Optional[str]:
        """The ink body `n` prints with: its group's ink, else the default ink (None: none chosen, or an empty shell)."""
        b = self.bodies.get(int(n))
        if b is not None and b.empty:
            return None
        g = self.group_of(n)
        return (g.ink if g is not None and g.ink else None) or self.default_ink

    def colour_of_ink(self, ink: Optional[str]) -> Optional[str]:
        """The colour that shows `ink`: its first group's, else its first band's, else one of `COLOURS` by the ink's
        place among the map's inks (None for no ink)."""
        if not ink:
            return None
        g = next((g for g in self.groups if g.ink == ink), None)
        if g is not None:
            return g.colour
        b = next((b for b in self.z_bands if b.ink == ink), None)
        if b is not None:
            return b.colour
        inks = self.inks()
        i = inks.index(ink) if ink in inks else len(inks)
        return COLOURS[i % len(COLOURS)]

    def colour_of_body(self, n: int) -> Optional[str]:
        """Its group's colour, else the default ink's colour (None: no ink)."""
        g = self.group_of(n)
        if g is not None:
            return g.colour
        return self.colour_of_ink(self.default_ink)

    def inks(self) -> list[str]:
        """Every ink the map names, in the order it names them (groups, bands, the default)."""
        out: list[str] = []
        for x in [g.ink for g in self.groups] + [b.ink for b in self.z_bands] + [self.default_ink]:
            if x and x not in out:
                out.append(x)
        return out

    # ------------------------------------------------------------------ Z bands
    def set_z_bands(self, bands: Sequence[Any]) -> None:
        """The bands from the plate up: ZBand, or (ink, top_um) / (ink, top_um, colour).  Each top above the one under
        it; only the last may run to the model's top (top None)."""
        out: list[ZBand] = []
        used: list[str] = []
        for i, b in enumerate(bands):
            if not isinstance(b, ZBand):
                t = tuple(b)
                ink, top = t[0], t[1] if len(t) > 1 else None
                colour = t[2] if len(t) > 2 else None
                b = ZBand(str(ink or "").strip(), None if top is None else float(top), colour or "")
            if not b.ink:
                raise MapError(f"band {i + 1}: no ink")
            if b.top_um is not None and not (math.isfinite(b.top_um) and b.top_um > 0):
                raise MapError(f"band {i + 1}: its top must be above the plate (got {b.top_um:g} µm)")
            if out and out[-1].top_um is None:
                raise MapError(f"band {i}: only the last band may run to the top")
            if out and b.top_um is not None and b.top_um <= out[-1].top_um:
                raise MapError(f"band {i + 1}: its top ({b.top_um:g} µm) must be above the band under it "
                               f"({out[-1].top_um:g} µm)")
            if not b.colour:                     # the ink's colour where the map shows it already, else a free one
                b.colour = next((x.colour for x in out if x.ink == b.ink), None) or \
                    next((g.colour for g in self.groups if g.ink == b.ink), None) or \
                    next((c for c in COLOURS if c not in used and c not in {g.colour for g in self.groups}),
                         COLOURS[i % len(COLOURS)])
            used.append(b.colour)
            out.append(b)
        self.z_bands = out

    def split_at(self, z_um: float, ink: Optional[str] = None) -> None:
        """Split the band holding height `z_um` there: the part below keeps its ink, the part above takes `ink` (its
        own ink when None).  No bands yet: two bands, the default ink below (`ink` if no default) and `ink` above."""
        z = float(z_um)
        if not (math.isfinite(z) and z > 0):
            raise MapError(f"a split must be above the plate (got {z:g} µm)")
        if not self.z_bands:
            below = self.default_ink or ink
            if not below or not ink:
                raise MapError("choose an ink for the band above the split")
            self.set_z_bands([(below, z), (ink, None)])
            return
        bands = [ZBand(b.ink, b.top_um, b.colour) for b in self.z_bands]
        lo = 0.0
        for i, b in enumerate(bands):
            top = math.inf if b.top_um is None else b.top_um
            if lo < z < top:
                above = ZBand(ink or b.ink, b.top_um, "" if ink and ink != b.ink else b.colour)
                bands[i] = ZBand(b.ink, z, b.colour)
                bands.insert(i + 1, above)
                self.set_z_bands(bands)
                return
            if abs(z - top) <= 1e-9 or abs(z - lo) <= 1e-9:
                raise MapError(f"there is a split at {z:g} µm already")
            lo = top
        raise MapError(f"{z:g} µm is above the last band's top")

    def bands_z(self, model_height_um: Optional[float] = None) -> list[tuple]:
        """[(z0, z1, ink, colour)] from the plate up (µm); the last band's z1 is `model_height_um` (inf without it)."""
        out, lo = [], 0.0
        for b in self.z_bands:
            hi = b.top_um if b.top_um is not None else (float(model_height_um) if model_height_um else math.inf)
            out.append((lo, hi, b.ink, b.colour))
            lo = hi
        return out

    def ink_at_z(self, z_um: float) -> Optional[str]:
        """The band ink at height `z_um` (a band holds [its bottom, its top)); None without bands or above the last."""
        for z0, z1, ink, _c in self.bands_z():
            if z0 <= float(z_um) < z1:
                return ink
        return None

    def ink_of_layer(self, k: int, layer_height_um: float) -> Optional[str]:
        """The band ink of layer `k` of a plan of `layer_height_um` layers: the band that holds the layer's middle,
        (k + ½) · h — the command line rounds each band to whole layers of its own ink, so a layer near a split may
        print with the other ink there (the sheet's height preview says where)."""
        return self.ink_at_z((int(k) + 0.5) * float(layer_height_um))

    # ------------------------------------------------------------------ compiled: what `ajslice multi` takes
    def body_inks(self) -> dict[int, str]:
        """{body: ink} for every body in a group that has an ink (empty shells never)."""
        out = {}
        for g in self.groups:
            if not g.ink:
                continue
            for n in g.bodies:
                b = self.bodies.get(n)
                if b is not None and not b.empty:
                    out[int(n)] = g.ink
        return dict(sorted(out.items()))

    def body_map_text(self) -> str:
        """`multi --bodies` text: "1:300-LFP,3:300" ("" when no body has an ink of its own)."""
        return ",".join(f"{n}:{ink}" for n, ink in self.body_inks().items())

    def segments_text(self) -> str:
        """`multi --segments` text from the Z bands: each band's thickness in µm, the last "top" ("" without bands)."""
        parts, lo = [], 0.0
        for i, b in enumerate(self.z_bands):
            if b.top_um is None:
                parts.append(f"{b.ink}:top")
                break
            parts.append(f"{b.ink}:{_num(b.top_um - lo)}um")
            lo = b.top_um
        return ",".join(parts)

    def has_body_inks(self) -> bool:
        return bool(self.body_inks()) or bool(self.default_ink and self.offered())

    def has_bands(self) -> bool:
        return bool(self.z_bands)

    def legend(self) -> list[tuple[str, str]]:
        """[(colour, text)] — one line per group (its ink and bodies), then the default ink."""
        out = []
        for g in self.groups:
            n = len(g.bodies)
            out.append((g.colour, f"{g.name}: {g.ink or 'no ink yet'} ({n} bod{'y' if n == 1 else 'ies'})"))
        rest = [n for n in self.offered() if self.group_of(n) is None]
        if rest and self.default_ink:
            out.append((self.colour_of_ink(self.default_ink) or COLOURS[-1],
                        f"No group: the default ink {self.default_ink} ({len(rest)} bod{'y' if len(rest) == 1 else 'ies'})"))
        return out


# --------------------------------------------------------------------------- #
# bodies of a model (the command line's sort-out)
# --------------------------------------------------------------------------- #
def facts_from_bodies(bodies: Sequence[Any]) -> list[BodyFacts]:
    """BodyFacts of `multimat_bodies.Body` objects (the sort-out's own)."""
    from .multimat_bodies import is_empty
    out = []
    for b in bodies:
        lo, hi = b.bounds_um
        out.append(BodyFacts(int(b.number), int(len(b.faces)), bool(b.closed), bool(is_empty(b)),
                             (float(lo[2]), float(hi[2]))))
    return out


def detect_bodies(stl_path: Any, *, target_height_mm: Optional[float] = None, scale: Optional[float] = None,
                  center_xy: bool = True):
    """((prepared mesh, note), bodies) of the model file — `multimat_bodies.load_bodies`, as `multi --list-bodies`
    reads it (repaired, scaled and centred once, then split; the same numbers)."""
    from .multimat_bodies import load_bodies
    return load_bodies(stl_path, target_height_mm=target_height_mm, scale=scale, center_xy=center_xy)


__all__ = ["SCHEMA", "METHODS", "COLOURS", "MapError", "BodyFacts", "Group", "ZBand", "MaterialMap",
           "facts_from_bodies", "detect_bodies"]
