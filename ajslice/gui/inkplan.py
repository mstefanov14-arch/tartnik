"""
ajslice.gui.inkplan — the inks of a multi-material plan as the main views draw them (Tartnik 1.9, rows C2 and C3).
Qt-free: the views, the navigator and the window read it; nothing here slices or writes a file.

* `InkPlan` — the runs of a multi-material result in print order (one ink finished before the next, as the files
  print): by height (`services.multimat.HeightSliceOutcome`, one run per segment, bottom up), by body
  (`BodySliceOutcome`, one run per ink run file, in its order), or a Z split shown on the single-ink plan before it is
  regenerated (`split_preview`: the plan's own layers, coloured by band).  For a result, the runs' own plans are put
  one after the other into ONE display plan (`combine`): layer j of the display is layer j − k0 of the run that holds
  it, its height the run's own (the run's start + its layer), its feature names prefixed by the run ("R2:P000") so two
  runs never share a name.  Playback and the layer slider therefore step through every layer of the first run before
  the second.
* `InkPlanData` — `viewdata.PlanData` of that display plan, with `ink` set: each layer drawn with its run's profile;
  the build-up (`InkBuildupBuffers`) coloured by ink (lower = darker) at each layer's true height.
* `order_line()` — the print order in words ("Ink A (300-LFP) prints first, 20 layers; then ink B (300), 20 layers.").
* Z bands (row C3): `Bands` — a list of (first layer, ink); `split` cuts a band at a layer and gives the part above or
  below to an ink; `segments_text` writes them as the multi-material tool's typed segments ("300-LFP:120,300:top").
  1.9 (one store): the window keeps its Z bands in the material map (µm above the plate, `material_map.ZBand`);
  `bands_from_map` puts them on a plan's layer grid as the command line rounds them, `map_bands` gives a split made on
  that grid back as heights.  An ink plan can take the map's colours (`InkPlan.set_colours`): every view reads them
  through `palette`.

A plan without `ink` (every single-ink plan) draws exactly as before: every hook in the views reads
`getattr(pd, "ink", None)` and does nothing when it is None.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Optional, Sequence

import numpy as np

from . import viewdata as VD

#: the letters inks are called by in the views, in the order the inks first print
INK_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"
#: how much darker the lowest layers of an ink are in the build-up than its top (display only, ours)
BELOW_DIM = 0.45
#: the body colours in the order inks take them: blue, teal, rose, purple, … — the first two apart in hue as far as
#: the palette allows (two inks are the common case; display only, ours)
INK_ORDER = (0, 2, 3, 1, 4, 5)


# --------------------------------------------------------------------------- #
# colours: one per ink, from the app's body palette (token roles, theme-correct)
# --------------------------------------------------------------------------- #
def ink_colors(colors: dict, n: int) -> list[str]:
    """`n` ink colours ('#RRGGBB') from a view colour dict (`viewdata.view_colors`) or a token palette: the app's body
    colours (`design.BODY_MIXES`; a second round half-way to the mesh grey), so a theme change re-tints them."""
    from .design import BODY_MIXES
    c = {k: str(v)[:7] for k, v in colors.items() if isinstance(v, str)}
    body = [VD.mix(c[a], c[b], t) for a, b, t in BODY_MIXES]
    base = [body[i] for i in INK_ORDER if i < len(body)] + [b for i, b in enumerate(body) if i not in INK_ORDER]
    out = []
    for i in range(max(0, int(n))):
        col = base[i % len(base)]
        if i >= len(base):
            col = VD.mix(col, c["mesh"], 0.45)
        out.append(col)
    return out


# --------------------------------------------------------------------------- #
# runs and the ink plan
# --------------------------------------------------------------------------- #
@dataclass
class InkRun:
    """One run of the print: a file (or, in a split preview, a band of the shown plan's layers) of one ink."""
    index: int                    # 1-based, in print order
    ink: str                      # the ink's preset reference ("300-LFP")
    slot: int                     # 0-based ink number (its letter and colour), in the order the inks first print
    k0: int                       # its first layer in the shown order
    n: int                        # its layers
    z0_um: float = 0.0            # its bottom above the plate (µm)
    dz_um: float = 0.0            # its layer height (µm)
    name: str = ""                # the file stem ("<name>_S1" / "<name>_R2"); "" in a split preview
    plan: Any = None              # the run's own plan (None in a split preview: the shown plan's layers)
    bodies: tuple = ()            # the bodies it prints (by body)

    @property
    def letter(self) -> str:
        return INK_LETTERS[self.slot % len(INK_LETTERS)]

    @property
    def label(self) -> str:
        """"ink A (300-LFP)"."""
        return f"ink {self.letter} ({self.ink})"

    @property
    def k1(self) -> int:
        return self.k0 + self.n

    def has(self, k: int) -> bool:
        return self.k0 <= int(k) < self.k1


def _slots(inks: Sequence[str]) -> list[int]:
    seen: dict[str, int] = {}
    out = []
    for ink in inks:
        if ink not in seen:
            seen[ink] = len(seen)
        out.append(seen[ink])
    return out


def _bodies_text(bodies: Sequence[int]) -> str:
    bs = [int(b) for b in bodies]
    if not bs:
        return ""
    if len(bs) == 1:
        return f"body {bs[0]}"
    return "bodies " + ", ".join(str(b) for b in bs[:-1]) + f" and {bs[-1]}"


class InkPlan:
    """The runs of a multi-material plan in print order, and the plan the views show (see the module docstring)."""

    def __init__(self, mode: str, name: str, runs: Sequence[InkRun], plan: Any, source: str = "") -> None:
        self.mode = str(mode)                 # "height" | "body" | "split"
        self.name = str(name)
        self.runs = list(runs)
        self.plan = plan
        self.source = str(source)             # the file the result was sliced from (its name), "" in a split preview
        n = int(plan.n_layers) if plan is not None else 0
        self.n = n
        self._run_of = np.full(n, -1, dtype=np.int64)
        for i, r in enumerate(self.runs):
            self._run_of[max(0, r.k0):min(n, r.k1)] = i
        self.n_inks = (max(r.slot for r in self.runs) + 1) if self.runs else 0
        self.bands: tuple = ()                # a split preview: its bands [(first layer, ink)]
        self.fixed: Optional[list] = None     # 1.9: one colour per ink from the material map (None: the theme's)

    def set_colours(self, by_ink: Optional[dict]) -> bool:
        """1.9: the inks' colours from the material map ({ink: '#RRGGBB'}); only when it gives every ink of the plan a
        colour, else the theme's colours (None).  True when the colours changed."""
        new = None
        if by_ink:
            cols = [by_ink.get(ink) for _slot, ink in self.inks()]
            new = [str(c)[:7] for c in cols] if cols and all(cols) else None
        changed = new != self.fixed
        self.fixed = new
        return changed

    # ------------------------------------------------------------------ lookups
    def run_index(self, k: int) -> int:
        k = int(k)
        return int(self._run_of[k]) if 0 <= k < self.n else -1

    def run_at(self, k: int) -> Optional[InkRun]:
        i = self.run_index(k)
        return self.runs[i] if i >= 0 else None

    def local_k(self, k: int) -> int:
        """Layer k of the display as a layer of its run's own file."""
        r = self.run_at(k)
        return int(k) - r.k0 if r is not None else int(k)

    def slot_at(self, k: int) -> int:
        r = self.run_at(k)
        return r.slot if r is not None else -1

    def inks(self) -> list[tuple[int, str]]:
        """(slot, ink) of every ink, in the order they first print."""
        out: dict[int, str] = {}
        for r in self.runs:
            out.setdefault(r.slot, r.ink)
        return sorted(out.items())

    def palette(self, colors: dict) -> list[str]:
        if self.fixed:                        # 1.9: the material map's colours (the panel's and the model view's)
            return list(self.fixed)
        return ink_colors(colors, max(self.n_inks, 1))

    def color_at(self, k: int, colors: dict) -> Optional[str]:
        s = self.slot_at(k)
        return self.palette(colors)[s] if s >= 0 else None

    def z_bottom_um(self) -> np.ndarray:
        """The bottom of every displayed layer above the plate (µm): a run's start + its layer × its layer height.  In a
        split preview the shown plan's own grid (k × layer height, as the build-up draws it)."""
        z = np.zeros(self.n, dtype=np.float64)
        if self.mode == "split" or self.plan is None:
            dz = float(self.plan.profile.layer_height_um) if self.plan is not None else 0.0
            return np.arange(self.n, dtype=np.float64) * dz
        for r in self.runs:
            j = np.arange(r.n, dtype=np.float64)
            z[r.k0:r.k1] = r.z0_um + j * r.dz_um
        return z

    # ------------------------------------------------------------------ words
    def order_line(self) -> str:
        """The print order in words: "Ink A (300-LFP) prints first, 120 layers; then ink B (300), 80 layers."."""
        if not self.runs:
            return ""
        parts = []
        seen: set = set()
        for i, r in enumerate(self.runs):
            label = r.label if i else r.label[0].upper() + r.label[1:]
            again = " again" if r.slot in seen else ""
            seen.add(r.slot)
            what = f"{r.n:,} layer{'s' if r.n != 1 else ''}"
            bt = _bodies_text(r.bodies)
            if bt:
                what += f" ({bt})"
            parts.append(f"{label} prints first, {what}" if i == 0 else f"then {label}{again}, {what}")
        return "; ".join(parts) + "."

    def run_line(self, k: int) -> str:
        """Layer k's run in words: "ink B (300) · run 2 of 3, its layer 14"."""
        r = self.run_at(k)
        if r is None:
            return ""
        if self.mode == "split":
            return f"{r.label} · band {r.index} of {len(self.runs)}"
        return f"{r.label} · run {r.index} of {len(self.runs)}, its layer {int(k) - r.k0:,}"

    def legend(self, colors: dict, k: Optional[int] = None, kind: str = "line") -> list[tuple[str, str, str]]:
        """One legend entry per ink (the one of layer k marked)."""
        pal = self.palette(colors)
        cur = self.slot_at(k) if k is not None else -1
        out = []
        for slot, ink in self.inks():
            letter = INK_LETTERS[slot % len(INK_LETTERS)]
            out.append((kind, pal[slot], f"ink {letter} ({ink})" + (" — this layer" if slot == cur else "")))
        return out


# --------------------------------------------------------------------------- #
# one display plan from the runs' own plans
# --------------------------------------------------------------------------- #
def _shift_dict(d: Any, k0: int) -> dict:
    return {int(k) + k0: v for k, v in (d or {}).items()}


def combine(name: str, parts: Sequence[tuple[Any, int, float, str]]) -> Any:
    """ONE plan of the runs' plans `parts` = [(plan, k0, z0_um, prefix)], one after the other: layer k of a part is
    layer k0 + k here, at its own height + z0; every feature and flag name gets the part's prefix.  The first part's
    profile, order, calibration square and passes stand for the plan (display only; the files are the parts')."""
    from ..model import BuildPlan, SliceLayer
    layers, cols, paths, flags, design = [], [], [], [], {}
    first = parts[0][0] if parts else None
    for plan, k0, z0_um, pre in parts:
        k0 = int(k0)
        z0_mm = float(z0_um) / 1000.0
        n = int(plan.n_layers)
        dz_mm = float(plan.profile.layer_height_mm)
        own = {int(L.k): L for L in (plan.layers or [])}
        for j in range(n):
            L = own.get(j)
            if L is None:                                   # a plan without its slice layers: the layer grid
                layers.append(SliceLayer(k=k0 + j, z_mm=z0_mm + (j + 0.5) * dz_mm))
            else:
                layers.append(replace(L, k=k0 + j, z_mm=float(L.z_mm) + z0_mm))
        for c in plan.columns:
            cols.append(replace(c, id=pre + str(c.id), centers=[(int(k) + k0, x, y) for (k, x, y) in c.centers],
                                extra_drops=_shift_dict(c.extra_drops, k0),
                                radii=_shift_dict(getattr(c, "radii", None), k0),
                                lean_deg=list(c.lean_deg), flags=list(c.flags)))
        for pf in plan.paths:
            paths.append(replace(pf, k=int(pf.k) + k0, id=(pre + str(pf.id)) if pf.id else ""))
        for f in plan.flags:
            flags.append(replace(f, k=None if f.k is None else int(f.k) + k0,
                                 feature_id=(pre + str(f.feature_id)) if f.feature_id else f.feature_id,
                                 feature_ids=tuple(pre + str(x) for x in (f.feature_ids or ()))))
        design.update(_shift_dict(getattr(plan, "design", None), k0))
    if first is None:
        raise ValueError("no run to show")
    return BuildPlan(name=name, profile=first.profile, layers=layers, columns=cols, paths=paths,
                     passes=int(getattr(first, "passes", 1) or 1), cal_box_mm=first.cal_box_mm, flags=flags,
                     source_stl=first.source_stl, scale_note="", order=getattr(first, "order", "rows") or "rows",
                     growth=None, growth_mode=getattr(first, "growth_mode", "off") or "off", design=design,
                     reference_set=None)


def _check(cancel_token: Any) -> None:
    if cancel_token is not None:
        chk = getattr(cancel_token, "check", None)
        if callable(chk):
            chk()


def from_outcome(outcome: Any, *, cancel_token: Any = None) -> InkPlan:
    """The `InkPlan` of a multi-material result (`services.multimat.HeightSliceOutcome` / `BodySliceOutcome`)."""
    mode = str(getattr(outcome, "mode", ""))
    name = str(getattr(outcome, "name", "") or "")
    src = getattr(outcome, "source_name", "") or ""
    items: list[tuple[str, Any, float, float, str, tuple]] = []   # (ink, plan, z0, dz, file stem, bodies)
    if mode == "height":
        for r in outcome.results:
            s = r.segment
            items.append((str(s.spec.profile_ref), r.plan, float(s.z_start_um), float(s.layer_height_um),
                          str(r.name), ()))
    elif mode == "body":
        for rr in outcome.outcome.runs_res:
            run = rr.run
            bodies = tuple(dict.fromkeys(int(b) for b, _k0, _k1 in run.blocks))
            items.append((str(run.ink), rr.plan, float(run.z_lo_um), float(rr.profile.layer_height_um),
                          str(rr.name), bodies))
    else:
        raise ValueError(f"not a multi-material result (mode {mode!r})")
    if not items:
        raise ValueError("the result has no run to show")
    slots = _slots([it[0] for it in items])
    runs, parts, k0 = [], [], 0
    for i, ((ink, plan, z0, dz, stem, bodies), slot) in enumerate(zip(items, slots), 1):
        _check(cancel_token)
        n = int(plan.n_layers)
        runs.append(InkRun(index=i, ink=ink, slot=slot, k0=k0, n=n, z0_um=z0, dz_um=dz, name=stem, plan=plan,
                           bodies=bodies))
        parts.append((plan, k0, z0, f"R{i}:"))
        k0 += n
    _check(cancel_token)
    return InkPlan(mode, name, runs, combine(f"{name}_inks" if name else "inks", parts), source=src)


def split_preview(plan: Any, bands: Sequence[tuple[int, str]], n: Optional[int] = None,
                  colours: Optional[dict] = None) -> InkPlan:
    """The shown single-ink plan with its layers coloured by Z band (row C3), before the bands are regenerated:
    `bands` = [(first layer, ink)] (see `normalize`).  Without a plan (`n` layers): the bands alone (their words).
    `colours` ({ink: colour}, 1.9): the material map's colours of the inks."""
    n = int(plan.n_layers) if plan is not None else int(n or 0)
    bs = normalize(bands, n)
    slots = _slots([ink for _k, ink in bs])
    runs = []
    dz = float(plan.profile.layer_height_um) if plan is not None else 0.0
    for i, ((k0, ink), slot) in enumerate(zip(bs, slots), 1):
        k1 = bs[i][0] if i < len(bs) else n
        runs.append(InkRun(index=i, ink=ink, slot=slot, k0=k0, n=max(0, k1 - k0), z0_um=k0 * dz, dz_um=dz))
    out = InkPlan("split", plan.name if plan is not None else "", runs, plan)
    out.bands = tuple(bs)
    out.set_colours(colours)
    return out


# --------------------------------------------------------------------------- #
# the views' data
# --------------------------------------------------------------------------- #
class InkBuildupBuffers(VD.BuildupBuffers):
    """The build-up of an ink plan: every layer below k in its ink's colour, lower = darker."""

    def __init__(self, data: Any, ink: InkPlan) -> None:
        super().__init__(data)
        self.ink = ink

    def colors(self, s: int, colors: dict) -> np.ndarray:
        from . import tokens as T
        v, lay, _ = self.buffer(s)
        out = np.empty((len(v), 4), dtype=np.float32)
        if not len(v):
            return out
        pal = self.ink.palette(colors)
        hi = np.array([T.rgbaf(c) for c in pal], dtype=np.float32)
        lo = np.array([T.rgbaf(VD.mix(c, colors["viewport_bottom"], BELOW_DIM)) for c in pal], dtype=np.float32)
        slot = np.array([self.ink.slot_at(j) for j in range(self.n)], dtype=np.int64)
        vs = np.clip(slot[lay], 0, len(pal) - 1)
        zt = max(float(self.data.z_top_um), 1e-3)
        t = np.clip(v[:, 2] / zt, 0.0, 1.0)[:, None]
        out[:] = lo[vs] + (hi[vs] - lo[vs]) * t
        return out


class InkPlanData(VD.PlanData):
    """`PlanData` of an ink plan (`ink` set): a split preview keeps the shown plan's statuses and explanations; a
    result's display plan has none of its own (its runs' flags mark the layers)."""

    def __init__(self, ink: InkPlan, statuses: Sequence = (), ranges: Sequence = (), *, mesh: Any = None,
                 explain: Any = None) -> None:
        super().__init__(ink.plan, statuses, ranges, mesh=mesh, explain=explain)
        self.ink = ink
        self._zb: Optional[np.ndarray] = None

    def z_bottom(self, k: int) -> float:
        if self._zb is None:
            self._zb = self.ink.z_bottom_um()
        k = int(k)
        return float(self._zb[k]) if 0 <= k < len(self._zb) else k * self.dz_um

    def _build_layer(self, k: int) -> VD.LayerGeom:
        r = self.ink.run_at(k)
        prof = getattr(getattr(r, "plan", None), "profile", None)
        if prof is None or prof is self.profile:
            return super()._build_layer(k)
        keep = self.profile                 # the layer at its own run's profile (rotation, sweep, line width)
        self.profile = prof
        try:
            return super()._build_layer(k)
        finally:
            self.profile = keep

    def buildup(self) -> VD.BuildupBuffers:
        if self._buildup is None:
            from ..preview.buildup import build_buildup_data
            data = build_buildup_data(self.plan, self.statuses or None, self.mesh, ghost_faces=VD.GHOST_MAX_FACES)
            if self.ink.mode != "split" and self.n:
                zb = self.ink.z_bottom_um()
                off = np.asarray(data.off, dtype=np.int64)
                pts = np.asarray(data.pts)
                for j in range(self.n):             # each layer at its own height (runs restart lower by body)
                    if off[j + 1] > off[j]:
                        pts[off[j]:off[j + 1], 2] = zb[j]
                data.z_layer_um = zb
                top = max(float(zb[j]) + float(r.dz_um) for r in self.ink.runs for j in (r.k1 - 1,) if r.n)
                data.z_top_um = max(top, float(data.z_top_um) if data.ghost else 0.0, 1e-3)
            self._buildup = InkBuildupBuffers(data, self.ink)
        return self._buildup


def plan_data(ink: InkPlan, *, cancel_token: Any = None, **kw) -> InkPlanData:
    """`InkPlanData` of `ink`, its 2-D index and build-up made (background work: no Qt)."""
    _check(cancel_token)
    pd = InkPlanData(ink, **kw)
    _check(cancel_token)
    pd.buildup()
    _check(cancel_token)
    return pd


def build_view(outcome: Any, *, cancel_token: Any = None) -> InkPlanData:
    """A multi-material result → the data the main views show (background work, cancellable between steps)."""
    ink = from_outcome(outcome, cancel_token=cancel_token)
    return plan_data(ink, cancel_token=cancel_token)


# --------------------------------------------------------------------------- #
# Z bands (row C3)
# --------------------------------------------------------------------------- #
def normalize(bands: Sequence[tuple[int, str]], n: int) -> list[tuple[int, str]]:
    """Bands sorted, inside 0 … n − 1 (a band starting at or above n goes), the first from layer 0, neighbours of one
    ink merged; for two bands at one layer the later one in `bands` holds."""
    d: dict[int, str] = {}
    for k, ink in bands:
        k = max(0, int(k))
        if str(ink) and (k < n or k == 0):
            d[k] = str(ink)
    bs = sorted(d.items())
    if bs and bs[0][0] != 0:
        bs[0] = (0, bs[0][1])
    out: list[tuple[int, str]] = []
    for k, ink in bs:
        if out and out[-1][1] == ink:
            continue
        out.append((k, ink))
    return out


def split(bands: Sequence[tuple[int, str]], n: int, k: int, ink: str, side: str = "above") -> list[tuple[int, str]]:
    """Cut the band holding layer k at k and give the part above it (layers k … the band's top) or below it (the band's
    bottom … k − 1) to `ink`."""
    bs = normalize(bands, n)
    k = max(0, min(int(k), max(n - 1, 0)))
    i = max(j for j, (k0, _ink) in enumerate(bs) if k0 <= k)
    k0, old = bs[i]
    if side == "below":
        mid = [(k0, ink), (k, old)] if k > k0 else [(k0, old)]
    else:
        mid = [(k0, old), (k, ink)] if k > k0 else [(k0, ink)]
    return normalize(bs[:i] + mid + bs[i + 1:], n)


def unsplit(bands: Sequence[tuple[int, str]], n: int, k: int) -> list[tuple[int, str]]:
    """The boundary at layer k removed (the band below it goes on up)."""
    return normalize([b for b in normalize(bands, n) if b[0] != int(k) or b[0] == 0], n)


def is_split(bands: Sequence[tuple[int, str]], main_ink: str) -> bool:
    """A split is on: more than one band, or the one band in another ink than the plan's."""
    return len(bands) > 1 or (len(bands) == 1 and str(bands[0][1]) != str(main_ink))


def segments_text(bands: Sequence[tuple[int, str]], n: int) -> str:
    """The bands as the multi-material tool's typed segments: "300-LFP:120,300:top" (layers of each band; the last
    to the top)."""
    bs = normalize(bands, n)
    parts = []
    for i, (k0, ink) in enumerate(bs):
        if i + 1 < len(bs):
            parts.append(f"{ink}:{bs[i + 1][0] - k0}")
        else:
            parts.append(f"{ink}:top")
    return ",".join(parts)


def solid_colour(ink: InkPlan, colors: dict):
    """1.9: the build-up solid's colour hook (`view3d.BuildupView.set_ink_colors`) for an ink plan shown in the views:
    `fn(k, feature)` → the colour of the ink that prints layer k ('#RRGGBB'), None outside its runs — the colours the
    other views draw (`InkPlan.palette`: the map's, else the theme's).  Called on the solid's own thread: it only
    reads."""
    pal = list(ink.palette(colors))
    slot = np.array([ink.slot_at(k) for k in range(ink.n)], dtype=np.int64)

    def fn(k: int, _feature: Any = None) -> Optional[str]:
        k = int(k)
        s = int(slot[k]) if 0 <= k < len(slot) else -1
        return pal[s] if 0 <= s < len(pal) else None
    fn.palette = tuple(pal)
    return fn


def bands_from_map(z_bands: Sequence[Any], n: int, layer_height_um: float) -> list[tuple[int, str]]:
    """1.9: the material map's Z bands (`material_map.ZBand`: ink, top µm, None = to the top) as bands of a plan of `n`
    layers of `layer_height_um`: from the plate up, each band's thickness rounded to whole layers (half up), as the
    command line rounds a segment given in µm (`multimat.plan_segments`) — the layers each ink prints when the bands
    are sliced at this layer height.  A band thinner than half a layer takes no layer."""
    h = float(layer_height_um)
    if not z_bands or n <= 0 or not h > 0:
        return []
    out: list[tuple[int, str]] = []
    k, lo = 0, 0.0
    for b in z_bands:
        out.append((k, str(b.ink)))
        if b.top_um is None:
            break
        k += int(math.floor((float(b.top_um) - lo) / h + 0.5))
        lo = float(b.top_um)
    return normalize(out, n)


def map_bands(bands: Sequence[tuple[int, str]], n: int, layer_height_um: float) -> list[tuple[str, Optional[float]]]:
    """1.9: bands on a plan's layer grid as the material map's Z bands [(ink, top µm)]: a band ends where the next
    one starts (its first layer × the layer height), the last runs to the top (None)."""
    bs = normalize(bands, n)
    h = float(layer_height_um)
    return [(ink, (bs[i + 1][0] * h) if i + 1 < len(bs) else None) for i, (_k, ink) in enumerate(bs)]


def bands_from_segments(outcome: Any) -> Optional[list[tuple[int, str]]]:
    """The Z bands a by-height result was sliced with, on its first segment's layer grid (None when its segments do not
    share one layer height: their layer numbers would not line up with one plan)."""
    if str(getattr(outcome, "mode", "")) != "height":
        return None
    segs = list(getattr(outcome, "segments", None) or [])
    if not segs:
        return None
    dz = float(segs[0].layer_height_um)
    if any(abs(float(s.layer_height_um) - dz) > 1e-9 for s in segs):
        return None
    return [(int(s.k_start), str(s.spec.profile_ref)) for s in segs]


__all__ = ["INK_LETTERS", "InkRun", "InkPlan", "InkPlanData", "InkBuildupBuffers", "ink_colors", "combine",
           "from_outcome", "split_preview", "plan_data", "build_view", "normalize", "split", "unsplit", "is_split",
           "segments_text", "bands_from_segments", "bands_from_map", "map_bands", "solid_colour"]
