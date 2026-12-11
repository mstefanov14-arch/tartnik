"""
ajslice.generators — parametric BuildPlans for the group's standard structures.

These are the library "templates": they reproduce the hand-written .lsp files
(fixtures/reference_lsp) and are the oracle for the golden tests.  Every
generator returns a BuildPlan in mm.

v1.0 (process rule):
* pads — "Battery pads should end up a fully 2D Dense circle": `pad_2d(pitch="auto")` picks the spiral pitch from the
  printed bead width at the pad's layer count and the coverage model (`preview.coverage`); "group" (100 µm, the
  group's pad PRG) stays a named option and the Python default (golden tests). Every user-facing entry (CLI, coupon,
  app) defaults to "auto".
* wavy walls — "Cut at the circle, like the trim function in AutoCAD": `wavy_wall(trim=True)` cuts every semicircle
  that crosses the electrode circle (inset by half the bead width AT THE PASS COUNT — `line_width_at_um(passes)` /
  2, never less than L/2 — so the bead's outer edge lands on the circle) at the crossing, keeping its centre and
  radius (bulge = tan(Δθ/4)). Like AutoCAD's TRIM every piece inside is kept, also stubs shorter than one line (they
  print as a dot / short dash; the header counts them). `trim=False` (the Python default) reproduces the colleague's
  PRG.
* both set `plan.design[k]` (the area each layer is meant to cover, for the coverage overlay).

v1.1 A5 (process rule note 5: "I should be able to define the number of layers (or desired height)"; 2026-11-02:
"Multilayer pads rotate the arc each layer due to the shutter of the nozzle, to prevent accidental peak build ups"):
* `layers` = the layer count (the v1.0 `passes`, kept as the positional name); the header says "layers: N".
* pads — layer n's spiral AND its outline start are rotated by n × `rotate_deg` about the centre. Default the golden
  angle 360°·(2 − φ) ≈ 137.5° [ASSUMED]: irrational in turns, so no two layers share a start for any layer count.
  `rotate_deg=0` is v1.0 (one drawn layer + N − 1 copy passes in place, as the group's `Pad_2D_4mm_x8.lsp`). A rotated
  pad draws N layers (k = 0 … N − 1, passes = 1): the feature count is the same (2 per layer).
  * The outline: a full AutoCAD CIRCLE has no start point of its own (VMTools started the colleague's at angle 0, the
    spiral's start too — `Circular_electrode_8_mm…prg`, one file [VERIFY]); ajslice draws it as a closed 2-bulge
    LWPOLYLINE whose first vertex is the start, so it rotates with the layer: one entity, one PRG feature, a
    single-centre feature to `prg-check` (as before).
  * The pitch: a rigidly rotated Archimedean spiral is the same spiral shifted radially by (rotation / 360°) of a
    turn, so a rotated layer's turns fall between the turns below — no path is printed on itself. In the coverage
    model (`preview.coverage`: n = layers on which the same path was printed) every rotated layer is a 1-layer bead,
    so `pitch="auto"` uses the 1-layer dense pitch (the preset's measured 1-layer pitch, else the 1-layer bead ×
    (1 − overlap)): every layer is dense by itself, and the layers together cover the disc several times over. The
    N-layer pitch (the bead after N passes on one path) applies to `rotate_deg=0` only.
* wavy walls — the same layer semantics. A wall has to stack on its own path to grow, so per-layer changes are OFF by
  default: `rotate_deg` turns layer n's rows by n × rotate_deg and `phase_deg` slides each row's wave by n × phase_deg
  of its period (2 × x_step); either one moves the wall itself, layer by layer (a lattice, not a wall). A row's shutter
  points are its two ends on the electrode circle; only moving the row moves them, so neither option is a fix for the
  shutter without changing the design — offered for trials, never the default (ours).
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Union

from .model import BuildPlan, Column, PathFeature, ProcessProfile
from .rules.constraints import dx_for_angle

#: the group's pad PRG style: 100 µm per spiral turn (fixtures/reference_lsp/Pad_2D_4mm_x8.lsp)
PAD_GROUP_PITCH_MM = 0.100
#: "auto" pad pitch: bead width × (1 − overlap); the search starts here [ASSUMED] (ours, design specification)
PAD_OVERLAP_DEFAULT = 0.15
#: … and raises the overlap in these steps until the coverage model reports the pad dense (ours)
PAD_OVERLAP_STEP = 0.05
PAD_OVERLAP_MAX = 0.60
PITCH_MODES = ("auto", "group")
#: wavy-wall trim: pieces of a cut row shorter than this many 1-layer line widths are "stubs" — kept like AutoCAD's
#: TRIM keeps them (QA p8; they print as a dot / short dash inside the circle) and counted in the header (ours)
TRIM_MIN_PIECE_L = 1.0
#: … pieces shorter than this (mm) are numerical crumbs of the cut, not stubs: not drawn (ours)
TRIM_CRUMB_MM = 1e-4


def disc(radius_mm: float, center=(0.0, 0.0), tol_mm: float = 0.0005):
    """A circle as a shapely polygon with a chord error ≤ `tol_mm` (vertices on the circle)."""
    from shapely.geometry import Point
    r = float(radius_mm)
    if r <= 0:
        from shapely.geometry import Polygon
        return Polygon()
    step = 2.0 * math.acos(max(-1.0, 1.0 - tol_mm / r)) if r > tol_mm else math.pi / 2
    q = max(8, int(math.ceil((math.pi / 2) / max(step, 1e-6))))
    return Point(float(center[0]), float(center[1])).buffer(r, quad_segs=min(q, 512))


# --------------------------------------------------------------------------- #
# 2D circular pad: outline circle (as closed polyline) + Archimedean spiral
# --------------------------------------------------------------------------- #
#: v1.6 (work-package): the calibration coupon's pad spirals, one bulge arc per this many degrees (ours: path within 0.2 µm of
#: the spiral; fewer calls per pad. AutoCAD's "error 65536" (process rule) came from one oversized command function,
#: not from the file's size: the writer cuts a large command into parts, `lisp.emit.MAX_CALLS_PER_FUNCTION`)
PAD_SPIRAL_STEP_DEG = 30.0


def spiral_path(R: float, pitch_mm: float, step_deg: float = 3.0, center=(0.0, 0.0)) -> tuple[list, list]:
    """The Archimedean spiral of the pads: from radius R inward, `pitch_mm` per turn, one bulge arc per `step_deg`."""
    step = math.radians(step_deg)
    per_rev = int(round(360.0 / step_deg))
    dr = pitch_mm / per_rev
    bulge = math.tan(step / 4.0)
    cx, cy = center
    verts, bulges = [], []
    r, th = R, 0.0
    while r > dr * 2:
        verts.append((cx + r * math.cos(th), cy + r * math.sin(th)))
        bulges.append(bulge)
        r -= dr
        th += step
    if bulges:
        bulges[-1] = 0.0
    return verts, bulges


#: v1.1 A5: the default per-layer rotation of a multi-layer pad — the golden angle 360° × (2 − φ) ≈ 137.5°
#: [ASSUMED] (process rule: "rotate the arc each layer due to the shutter of the nozzle, to prevent accidental peak
#: build ups"; the step is his to change): irrational in turns, so no two layers ever share a start
PAD_ROTATE_DEFAULT_DEG = 180.0 * (3.0 - math.sqrt(5.0))
#: wavy walls: per-layer rotation / phase shift, OFF by default (a wall must stack on its own path — module notes)
WAVY_ROTATE_DEFAULT_DEG = 0.0
WAVY_PHASE_DEFAULT_DEG = 0.0


def _rot(xy, a: float) -> tuple:
    c, s = math.cos(a), math.sin(a)
    return (xy[0] * c - xy[1] * s, xy[0] * s + xy[1] * c)


def _turns(rotate_deg: float) -> bool:
    """True when a per-layer rotation actually turns the layers (not a whole number of turns)."""
    r = float(rotate_deg) % 360.0
    return min(r, 360.0 - r) > 1e-9


def layer_count(passes: Optional[int], layers: Optional[int], default: Optional[int] = None) -> int:
    """The layer count from `layers` (v1.1) or `passes` (v1.0, the same number); both given → they must agree."""
    if layers is not None and passes is not None and int(layers) != int(passes):
        raise ValueError(f"layers ({layers}) and passes ({passes}) are the same setting — give one")
    n = layers if layers is not None else passes if passes is not None else default
    if n is None or int(n) < 1:
        raise ValueError(f"the layer count must be ≥ 1 (got {n})")
    return int(n)


def _pad_plan(diameter_mm: float, passes: int, profile: ProcessProfile, pitch_mm: float, step_deg: float,
              name: str, outline: bool, rotate_deg: float = 0.0) -> BuildPlan:
    R = diameter_mm / 2.0
    verts, bulges = spiral_path(R, pitch_mm, step_deg)
    n = max(1, int(passes))
    rotated = n > 1 and _turns(rotate_deg)
    plan = BuildPlan(name=name, profile=profile, passes=1 if rotated else n)
    d = disc(R)
    for k in range(n if rotated else 1):
        a = math.radians(float(rotate_deg) * k) if rotated else 0.0
        sfx = "" if k == 0 else f"_k{k}"
        # outline: a circle as a 2-vertex closed polyline with bulge 1 (one entity); its first vertex is where the
        # shutter opens — rotated with the layer (a CIRCLE entity has no start of its own)
        if outline:
            ov = [(-R, 0.0), (R, 0.0)] if a == 0.0 else [_rot((-R, 0.0), a), _rot((R, 0.0), a)]
            plan.paths.append(PathFeature(k=k, kind="outline", vertices=ov, bulges=[1.0, 1.0], closed=True,
                                          layer_name="OUTLINE", id="outline" + sfx))
        sv = verts if a == 0.0 else [_rot(v, a) for v in verts]
        plan.paths.append(PathFeature(k=k, kind="fill", vertices=sv, bulges=list(bulges),
                                      closed=False, layer_name="FILL", id="spiral" + sfx))
        plan.design[k] = d
    plan.scale_note = f"pad {diameter_mm} mm, spiral pitch {pitch_mm*1000:.0f} um/rev, {len(verts)} vertices"
    return plan


def pad_rotation_info(n_layers: int, rotate_deg: float, *, outline: bool = True) -> dict:
    """Where each layer's spiral (and outline) starts — {"layers", "rotate_deg", "rotated", "spiral_start_deg" [per
    layer, 0–360], "outline_start_deg", "closest_starts_deg" (the smallest angle between two layers' spiral starts)}."""
    n = max(1, int(n_layers))
    rotated = n > 1 and _turns(rotate_deg)
    sp = [((float(rotate_deg) * k) % 360.0) if rotated else 0.0 for k in range(n)]
    ol = [((s + 180.0) % 360.0) for s in sp] if outline else []
    def _closest(angles):
        srt = sorted(angles)
        return min([b - a for a, b in zip(srt, srt[1:])] + [srt[0] + 360.0 - srt[-1]])
    if rotated and n > 1:
        closest, closest_all = _closest(sp), _closest(sp + ol)
    else:
        closest = closest_all = 0.0 if n > 1 else None
    # (the outline starts opposite its spiral, as in v1.0: no other fixed offset spreads the 2N rim starts better over
    # 2–40 layers — ours, 2026-11-02; the spiral's inner end is at the centre on every layer, rotation or not)
    return {"layers": n, "rotate_deg": float(rotate_deg), "rotated": rotated, "spiral_start_deg": sp,
            "outline_start_deg": ol, "closest_starts_deg": closest, "closest_rim_starts_deg": closest_all,
            "spiral_end": "the centre (r ≈ 2 × pitch / 120) on every layer"}


def pad_rotation_line(info: dict) -> str:
    """The header line on the layers and their rotation (v1.1 A5)."""
    n = info["layers"]
    if n == 1:
        return "layers: 1"
    if not info["rotated"]:
        return (f"layers: {n} = one drawn layer + {n - 1} copy pass(es) in place, NOT rotated (rotate 0: the shutter "
                "opens and closes at the same spot on every layer)")
    gold = abs(info["rotate_deg"] - PAD_ROTATE_DEFAULT_DEG) < 1e-6
    return (f"layers: {n}, drawn one by one; layer n's spiral and outline start rotated by n x "
            f"{info['rotate_deg']:.4g} deg about the centre" + (" (golden angle [ASSUMED])" if gold else "")
            + f" so the shutter on/off points never stack (closest two spiral starts {info['closest_starts_deg']:.1f} "
            f"deg apart, {info['closest_rim_starts_deg']:.1f} deg with the outline starts; the spiral still ends at "
            "the centre on every layer; process rule)")


def auto_pad_pitch(diameter_mm: float, n_layers: int, profile: ProcessProfile, *, step_deg: float = 3.0,
                   outline: bool = True, overlap: Optional[float] = None, rotated: bool = False) -> dict:
    """The "auto" spiral pitch of a pad printed `n_layers` deep (mm + how it was chosen).

    The preset's measured pitch at `n_layers` (coupon v1.0 pitch row: `pad_pitch_by_layers`, else `pad_pitch_um`) when
    it has one; else the printed bead width at `n_layers`
    × (1 − overlap), the overlap starting at PAD_OVERLAP_DEFAULT (15 % [ASSUMED]) and raised until the coverage model
    (`preview.coverage.layer_coverage` on the pad itself) reports the pad dense. `overlap` fixes it (no search).

    v1.1 `rotated=True` (layers rotated one by one, `pad_2d(rotate_deg≠0)`): no path is printed on itself, so each
    layer is a 1-layer bead — the 1-layer answer (every layer dense by itself); the result says so."""
    from .preview.coverage import bead_width_mm, is_dense, layer_coverage
    if rotated:
        info = auto_pad_pitch(diameter_mm, 1, profile, step_deg=step_deg, outline=outline, overlap=overlap)
        info.update(layers=max(1, int(n_layers)), rotated=True, bead_layers=1)
        return info
    n = max(1, int(n_layers))
    w = bead_width_mm(profile, n)

    def check(pitch: float):
        plan = _pad_plan(diameter_mm, n, profile, pitch, step_deg, "AutoPitchCheck", outline)
        cov = layer_coverage(plan, 0)
        return cov

    measured = profile.pad_pitch_at_um(n) if hasattr(profile, "pad_pitch_at_um") else getattr(profile, "pad_pitch_um",
                                                                                               None)
    if measured:
        pitch = float(measured) / 1000.0
        cov = check(pitch)
        src = ("preset pad_pitch_by_layers at %d layer(s) (coupon v1.0 pitch row)" % n
               if getattr(profile, "pad_pitch_by_layers", None) else "preset pad_pitch_um (coupon v1.0 pitch row)")
        return {"mode": "auto", "source": src, "pitch_mm": pitch,
                "bead_um": w * 1000.0, "layers": n, "overlap": None, "coverage": cov.coverage,
                "largest_gap_um": cov.largest_gap_um, "dense": is_dense(cov)}
    o = PAD_OVERLAP_DEFAULT if overlap is None else float(overlap)
    while True:
        pitch = w * (1.0 - o)
        cov = check(pitch)
        if overlap is not None or is_dense(cov) or o >= PAD_OVERLAP_MAX - 1e-9:
            break
        o = min(PAD_OVERLAP_MAX, o + PAD_OVERLAP_STEP)
    return {"mode": "auto", "source": "bead width x (1 - overlap), coverage model (ours) [ASSUMED]",
            "pitch_mm": pitch, "bead_um": w * 1000.0, "layers": n, "overlap": o, "coverage": cov.coverage,
            "largest_gap_um": cov.largest_gap_um, "dense": is_dense(cov)}


def pitch_text(info: dict) -> str:
    """One line on how an auto pitch was chosen (the header's scale note, the CLI)."""
    bl = info.get("bead_layers", info["layers"])
    if info.get("overlap") is None:
        how = f"{info['source']}"
    else:
        how = (f"{info['bead_um']:.1f} um bead at {bl} layer(s) x (1 - {info['overlap']:.0%} overlap), "
               "coverage model (ours) [ASSUMED]")
    if info.get("rotated"):
        how += (f" (each of the {info['layers']} rotated layers is its own 1-layer bead: its turns fall between the "
                "turns below)")
    state = "dense" if info.get("dense") else f"coverage {info['coverage']:.1%}, gap {info['largest_gap_um']:.0f} um"
    return f"auto pitch {info['pitch_mm'] * 1000:.1f} um/rev = {how} -> {state}"


def pad_2d(diameter_mm: float, passes: Optional[int], profile: ProcessProfile,
           pitch_mm: float = PAD_GROUP_PITCH_MM, step_deg: float = 3.0, name: str | None = None,
           outline: bool = True, pitch: Union[str, float, None] = None, *,
           rotate_deg: float = PAD_ROTATE_DEFAULT_DEG, layers: Optional[int] = None) -> BuildPlan:
    """outline=False reproduces the colleague's 2-feature PRG (no boundary circle).

    v1.0 `pitch`: "auto" (dense — `auto_pad_pitch` at `passes` layers), "group" (100 µm, the group's pad PRG), or a
    number in mm. None (default) = `pitch_mm` (100 µm: the reference reproduction the golden tests pin).

    v1.1 A5: `layers` (= `passes`, the layer count); `rotate_deg` — layer n's spiral and outline start rotated by
    n × rotate_deg (default the golden angle, PAD_ROTATE_DEFAULT_DEG ≈ 137.5° [ASSUMED]); 0 = v1.0 (one layer + copy
    passes). A rotated "auto" pad uses the 1-layer dense pitch (module notes). `plan.pad_rotation` has the starts."""
    passes = layer_count(passes, layers)
    name = name or f"Pad_2D_{int(diameter_mm)}mm_x{passes}"
    rotated = passes > 1 and _turns(rotate_deg)
    info = None
    if pitch is None:
        p_mm = float(pitch_mm)
    elif isinstance(pitch, str):
        key = pitch.strip().lower()
        if key == "group":
            p_mm = PAD_GROUP_PITCH_MM
        elif key == "auto":
            info = auto_pad_pitch(diameter_mm, passes, profile, step_deg=step_deg, outline=outline, rotated=rotated)
            p_mm = info["pitch_mm"]
        else:
            try:
                p_mm = float(key)
            except ValueError:
                raise ValueError(f"pitch must be 'auto', 'group' or a number in mm (got {pitch!r})") from None
    else:
        p_mm = float(pitch)
    if not p_mm > 0:
        raise ValueError(f"pad pitch must be > 0 (got {p_mm})")
    plan = _pad_plan(diameter_mm, passes, profile, p_mm, step_deg, name, outline, rotate_deg=rotate_deg)
    if info is not None:
        plan.scale_note += f" ({pitch_text(info)})"
        plan.pad_pitch_info = info                      # not a dataclass field: for the CLI / app
    elif isinstance(pitch, str):
        plan.scale_note += " (group style)"
    rot = pad_rotation_info(passes, rotate_deg, outline=outline)
    plan.pad_rotation = rot                             # not a dataclass field: for the CLI / app (module)
    plan.layer_count = passes
    if passes > 1:
        plan.extra_header.append(pad_rotation_line(rot))
    return plan


# --------------------------------------------------------------------------- #
# Wavy wall: semicircle chains, rows symmetric about X, chord-clipped to circle
# --------------------------------------------------------------------------- #
def _seg_circle_params(p0, p1, b, Rt: float) -> list[float]:
    """Parameters t in (0, 1) where segment p0→p1 (bulge b) crosses the circle |p| = Rt (t along the sweep / chord)."""
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    c = math.hypot(dx, dy)
    out = []
    if c < 1e-15:
        return out
    if abs(b) < 1e-12:
        A = dx * dx + dy * dy
        B = 2 * (x0 * dx + y0 * dy)
        C = x0 * x0 + y0 * y0 - Rt * Rt
        disc_ = B * B - 4 * A * C
        if disc_ < 0:
            return out
        sq = math.sqrt(disc_)
        for t in ((-B - sq) / (2 * A), (-B + sq) / (2 * A)):
            if 1e-12 < t < 1 - 1e-12:
                out.append(t)
        return sorted(out)
    theta = 4.0 * math.atan(b)
    r = c / (2.0 * abs(math.sin(theta / 2.0)))
    h = c * (1.0 - b * b) / (4.0 * b)
    cx, cy = (x0 + x1) / 2 - dy / c * h, (y0 + y1) / 2 + dx / c * h
    a0 = math.atan2(y0 - cy, x0 - cx)
    d = math.hypot(cx, cy)
    if d < 1e-15 or d > r + Rt or d < abs(Rt - r):
        return out
    # points on both circles: angle on the arc's circle (about its centre) of the intersections
    cosv = (r * r + d * d - Rt * Rt) / (2 * r * d)
    cosv = max(-1.0, min(1.0, cosv))
    base = math.atan2(-cy, -cx)                       # direction from the arc centre to the origin
    for s in (+1, -1):
        phi = base + s * math.acos(cosv)
        # fraction of the signed sweep from a0 to phi
        dphi = (phi - a0) % (2 * math.pi) if theta > 0 else -((a0 - phi) % (2 * math.pi))
        t = dphi / theta
        if 1e-12 < t < 1 - 1e-12:
            out.append(t)
    return sorted(set(out))


def _seg_point(p0, p1, b, t: float) -> tuple:
    x0, y0 = p0
    x1, y1 = p1
    if abs(b) < 1e-12:
        return (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
    dx, dy = x1 - x0, y1 - y0
    c = math.hypot(dx, dy)
    theta = 4.0 * math.atan(b)
    r = c / (2.0 * abs(math.sin(theta / 2.0)))
    h = c * (1.0 - b * b) / (4.0 * b)
    cx, cy = (x0 + x1) / 2 - dy / c * h, (y0 + y1) / 2 + dx / c * h
    a = math.atan2(y0 - cy, x0 - cx) + theta * t
    return (cx + r * math.cos(a), cy + r * math.sin(a))


def trim_to_circle(vertices: Sequence, bulges: Sequence, Rt: float) -> list[tuple[list, list]]:
    """AutoCAD-style trim of an open polyline (bulge arcs) to the disc |p| ≤ Rt: the parts outside are cut away at
    the crossings; a cut arc keeps its centre and radius with a shorter sweep (bulge = tan(Δθ/4), same sign).
    Returns the inside pieces in order as (vertices, bulges) — bulges[-1] = 0."""
    pieces: list[tuple[list, list]] = []
    cur_v: list = []
    cur_b: list = []
    for i in range(len(vertices) - 1):
        p0, p1 = tuple(vertices[i]), tuple(vertices[i + 1])
        b = float(bulges[i]) if i < len(bulges) else 0.0
        ts = [0.0] + _seg_circle_params(p0, p1, b, Rt) + [1.0]
        theta = 4.0 * math.atan(b)
        for ta, tb in zip(ts, ts[1:]):
            if tb - ta < 1e-12:
                continue
            mid = _seg_point(p0, p1, b, (ta + tb) / 2.0)
            a = _seg_point(p0, p1, b, ta) if ta > 0 else p0
            e = _seg_point(p0, p1, b, tb) if tb < 1 else p1
            if math.hypot(*mid) <= Rt + 1e-12:
                sub_b = math.tan(theta * (tb - ta) / 4.0) if abs(b) > 1e-12 else 0.0
                if not cur_v:
                    cur_v = [a]
                cur_b.append(sub_b)
                cur_v.append(e)
            elif cur_v:
                pieces.append((cur_v, cur_b + [0.0]))
                cur_v, cur_b = [], []
    if cur_v and len(cur_v) >= 2:
        pieces.append((cur_v, cur_b + [0.0]))
    return pieces


def _piece_length(verts, bulges) -> float:
    total = 0.0
    for i in range(len(verts) - 1):
        c = math.dist(verts[i], verts[i + 1])
        b = bulges[i]
        if abs(b) > 1e-12 and c > 0:
            th = 4.0 * math.atan(abs(b))
            total += c * (th / 2.0) / math.sin(th / 2.0)
        else:
            total += c
    return total


def wavy_wall(diameter_mm: float, passes: Optional[int], profile: ProcessProfile,
              y_spacing_mm: float = 0.175, x_step_mm: float = 0.100,
              name: str | None = None, outline: bool = True, trim: Union[bool, str] = False, *,
              layers: Optional[int] = None, rotate_deg: float = WAVY_ROTATE_DEFAULT_DEG,
              phase_deg: float = WAVY_PHASE_DEFAULT_DEG) -> BuildPlan:
    """outline=False reproduces the colleague's 440-feature 4 mm PRG exactly.

    v1.0 `trim` (process rule: "Cut at the circle, like the trim function in AutoCAD"): True / "inset" cuts every
    row at the electrode circle inset by half the printed bead width at `passes` layers (`line_width_at_um(passes)`,
    at least L — the bead's outer edge on the circle at that height; QA p8: 20 passes of 300-LFP are a 126 µm bead);
    "contour" cuts at the circle itself; False (default) keeps the v0.x rows (the reference reproduction). Every
    piece inside is kept (stubs shorter than one line too, counted in the header).

    v1.1 A5: `layers` (= `passes`); `rotate_deg` (layer n's rows turned by n × rotate_deg about the centre) and
    `phase_deg` (layer n's waves slid along their rows by n × phase_deg of the 2 × x_step period; needs `trim`, the
    slid rows are cut at the circle) — both 0 by default: either one moves the wall itself (module notes)."""
    passes = layer_count(passes, layers)
    if _turns(rotate_deg) or _turns(phase_deg):
        return _wavy_layers(diameter_mm, passes, profile, y_spacing_mm, x_step_mm, name, outline, trim,
                            float(rotate_deg), float(phase_deg))
    plan = _wavy_v10(diameter_mm, passes, profile, y_spacing_mm, x_step_mm, name, outline, trim)
    plan.layer_count = passes
    if passes > 1:
        plan.extra_header.append(f"layers: {passes} = one drawn layer + {passes - 1} copy pass(es) in place (the wall "
                                 "stacks on its own path; per-layer rotate / phase off)")
    return plan


def _wavy_layers(diameter_mm: float, passes: int, profile: ProcessProfile, y_spacing_mm: float, x_step_mm: float,
                 name: Optional[str], outline: bool, trim, rotate_deg: float, phase_deg: float) -> BuildPlan:
    """A wavy wall drawn layer by layer: layer n's rows slid by n × phase_deg of the wave period and turned by
    n × rotate_deg (both about the centre), each layer trimmed at the circle like the v1.0 rows (`_wavy_v10`)."""
    if _turns(phase_deg) and not trim:
        raise ValueError("a per-layer phase shift needs trim (the slid rows are cut at the electrode circle)")
    period = 2.0 * x_step_mm
    base = None
    plan = BuildPlan(name=name or f"WavyWall_{int(diameter_mm)}mm_x{passes}", profile=profile, passes=1)
    L = profile.line_width_mm
    R = diameter_mm / 2.0
    for k in range(passes):
        shift = ((phase_deg * k) % 360.0) / 360.0 * period
        one = _wavy_v10(diameter_mm, passes, profile, y_spacing_mm, x_step_mm, None, outline, trim, shift=shift)
        base = base or one
        a = math.radians((rotate_deg * k) % 360.0)
        for pf in one.paths:
            v = pf.vertices if a == 0.0 else [_rot(p, a) for p in pf.vertices]
            plan.paths.append(PathFeature(k=k, kind=pf.kind, vertices=v, bulges=list(pf.bulges), closed=pf.closed,
                                          layer_name=pf.layer_name, id=pf.id + ("" if k == 0 else f"_k{k}")))
        lay = [pf for pf in plan.paths if pf.k == k]
        plan.design[k] = _wavy_design_paths(lay, R, L, outline)
    plan.scale_note = base.scale_note
    plan.layer_count = passes
    plan.extra_header.append(
        f"layers: {passes}, drawn one by one; layer n's rows turned by n x {rotate_deg:g} deg and slid by n x "
        f"{phase_deg:g} deg of the {period * 1000:.0f} um wave (the wall moves layer by layer: a trial, not the "
        "default — a wall stacks on its own path)")
    plan.wavy_layers_info = {"layers": passes, "rotate_deg": rotate_deg, "phase_deg": phase_deg}
    return plan


def _wavy_v10(diameter_mm: float, passes: int, profile: ProcessProfile,
              y_spacing_mm: float = 0.175, x_step_mm: float = 0.100,
              name: str | None = None, outline: bool = True, trim: Union[bool, str] = False,
              shift: float = 0.0) -> BuildPlan:
    """The v1.0 wavy wall (one layer + `passes` copy passes); `shift` (mm, v1.1) slides every row's wave along x —
    with `trim` the rows are drawn two periods longer on both sides and cut at the circle."""
    R = diameter_mm / 2.0
    arc_r = x_step_mm / 2.0
    name = name or f"WavyWall_{int(diameter_mm)}mm_x{passes}"
    plan = BuildPlan(name=name, profile=profile, passes=passes)
    if outline:
        plan.paths.append(PathFeature(k=0, kind="outline", vertices=[(-R, 0.0), (R, 0.0)],
                                      bulges=[1.0, 1.0], closed=True, layer_name="OUTLINE", id="outline"))
    if trim not in (False, None, True, "inset", "contour"):
        raise ValueError(f"trim must be False, True / 'inset' or 'contour' (got {trim!r})")
    L = profile.line_width_mm
    w_pass = max(L, profile.line_width_at_um(max(1, int(passes))) / 1000.0)    # the bead at this pass count
    Rt = (R if trim == "contour" else R - w_pass / 2.0) if trim else None
    y = -R + y_spacing_mm / 2.0
    row = 0
    n_cut = n_pieces = n_small = 0
    while y <= R - y_spacing_mm / 2.0:
        chord = math.sqrt(max(0.0, R * R - y * y))
        if chord >= x_step_mm:
            n_arcs = int(2 * (chord - arc_r) / x_step_mm) + 1
            half = (n_arcs - 1) * x_step_mm / 2.0
            if half + arc_r > chord:
                n_arcs -= 1; half = (n_arcs - 1) * x_step_mm / 2.0
            x0 = -half - arc_r
            if shift and Rt is not None:               # v1.1 phase shift: 2 periods more each side, slid, then cut
                x0, n_arcs = x0 - 4 * x_step_mm + float(shift), n_arcs + 8
            verts = [(x0 + i * x_step_mm, y) for i in range(n_arcs + 1)]
            bulges = [(1.0 if i % 2 == 0 else -1.0) for i in range(n_arcs)] + [0.0]
            if Rt is None:
                plan.paths.append(PathFeature(k=0, kind="wall", vertices=verts, bulges=bulges,
                                              closed=False, layer_name="PATH", id=f"row{row}"))
            else:
                pieces = trim_to_circle(verts, bulges, Rt)
                if len(pieces) != 1 or len(pieces[0][0]) != len(verts) or any(
                        abs(abs(b) - 1.0) > 1e-12 for b in pieces[0][1][:-1]):
                    n_cut += 1
                kept = [(v, b) for v, b in pieces if _piece_length(v, b) >= TRIM_CRUMB_MM]
                n_small += sum(1 for v, b in kept if _piece_length(v, b) < TRIM_MIN_PIECE_L * L)
                for j, (v, b) in enumerate(kept):
                    pid = f"row{row}" if len(kept) == 1 else f"row{row}_{chr(ord('a') + j) if j < 26 else j}"
                    plan.paths.append(PathFeature(k=0, kind="wall", vertices=v, bulges=b, closed=False,
                                                  layer_name="PATH", id=pid))
                n_pieces += len(kept)
            row += 1
        y += y_spacing_mm
    plan.scale_note = f"wavy wall {diameter_mm} mm, {row} rows @ {y_spacing_mm*1000:.0f} um, r={arc_r*1000:.0f} um"
    if Rt is not None:
        inset = "circle" if trim == "contour" else (f"circle inset by half the {w_pass * 1000:.0f} um bead at "
                                                     f"{int(passes)} pass(es)")
        plan.scale_note += (f"; trimmed at the {inset} (r {Rt * 1000:.1f} um): {n_cut} row(s) cut, {n_pieces} piece(s)"
                            + (f", {n_small} of them shorter than one line width (kept, like AutoCAD's trim: they "
                               "print as a dot / short dash inside the circle)" if n_small else ""))
    plan.design = {0: _wavy_design(plan, R, L, outline)}
    return plan


def _wavy_design(plan: BuildPlan, R: float, L: float, outline: bool):
    """The wavy wall's intended area: its traces at the 1-layer line width, inside the electrode circle (+ L/2 with
    the outline bead on the circle) — gaps between rows are the design's channels, not coverage gaps."""
    return _wavy_design_paths(plan.paths, R, L, outline)


def _wavy_design_paths(paths, R: float, L: float, outline: bool):
    import shapely
    from shapely.geometry import LineString
    from .preview.coverage import bulge_polyline
    bands = []
    for pf in paths:
        pts = bulge_polyline(pf.vertices, pf.bulges, pf.closed)
        if len(pts) >= 2:
            bands.append(shapely.buffer(LineString(pts), L / 2.0, quad_segs=4))
    if not bands:
        from shapely.geometry import Polygon
        return Polygon()
    return shapely.intersection(shapely.union_all(bands), disc(R + (L / 2.0 if outline else 0.0)))


# --------------------------------------------------------------------------- #
# Pillar grids: columns × replicate rows, one Arc per layer, k global
# --------------------------------------------------------------------------- #
def pillar_grid(profile: ProcessProfile, layers: int, cell_gap_mm: float, rows: int,
                col_dx_mm: Sequence[float] | None = None, col_angles_deg: Sequence[float] | None = None,
                col_radius_mm: Sequence[float] | None = None, name: str = "PILLAR_GRID") -> BuildPlan:
    """Either give per-column drift (col_dx_mm) or per-column lean angle (deg from the substrate).

    Columns are laid out left→right in the order given.  Keep dx ASCENDING in the lean
    direction (the group's sweep order): leaning columns then diverge; a descending order
    makes neighbours converge and `rules.check_convergence` warns (CONVERGE).
    """
    if (col_dx_mm is None) == (col_angles_deg is None):
        raise ValueError("pillar_grid: give exactly one of col_dx_mm or col_angles_deg")
    if layers < 1 or rows < 1:
        raise ValueError(f"pillar_grid: layers and rows must be >= 1 (got {layers}, {rows})")
    if col_dx_mm is None:
        col_dx_mm = [dx_for_angle(a, profile.layer_height_mm) for a in col_angles_deg]
    n_cols = len(col_dx_mm)
    plan = BuildPlan(name=name, profile=profile, passes=1, cal_box_mm=None)
    for ci, dx in enumerate(col_dx_mm):
        r = (col_radius_mm[ci] if col_radius_mm else profile.arc_r_mm)
        for ri in range(rows):
            ox, oy = ci * cell_gap_mm, ri * cell_gap_mm
            centers = [(k, ox + k * dx, oy) for k in range(layers)]
            plan.columns.append(Column(id=f"C{ci}R{ri}", centers=centers, radius_mm=r,
                                       base_xy=(ox, oy), layer_name=f"PILLAR_C{ci}"))
    plan.layers = []  # parametric: no slice polygons
    plan.scale_note = f"{n_cols} cols x {rows} rows, cell {cell_gap_mm*1000:.0f} um, {layers} layers"
    return plan


# --------------------------------------------------------------------------- #
# v1.2 (process rule: "Each parameter study, should add an option to add a 4 layer, 2D pad below it";
# 02:54 "a circular pad around it is sufficient"): a circular base pad under any directly built plan
# --------------------------------------------------------------------------- #
BASE_PAD_LAYERS_DEFAULT = 4


def _plan_footprint_points(plan: BuildPlan) -> list:
    """Every xy the plan prints or means to cover (paths, column centres ± radius, design areas)."""
    import shapely
    pts: list = []
    for pf in plan.paths:
        pts.extend((float(x), float(y)) for x, y in pf.vertices)
    for c in plan.columns:
        r = float(c.radius_mm)
        ring = [(r * math.cos(t), r * math.sin(t)) for t in (2.0 * math.pi * i / 32 for i in range(32))]
        for _k, x, y in c.centers:
            pts.extend((x + dx, y + dy) for dx, dy in ring)
    for g in plan.design.values():
        if g is not None and not g.is_empty:
            pts.extend(map(tuple, shapely.get_coordinates(g).tolist()))
    return pts


def _expand_passes(plan: BuildPlan) -> None:
    """Turn `passes` copies (one drawn layer stack repeated in place) into explicit layers, so layers can be added
    below without the pad being repeated too. Same deposition; more entities in the file."""
    import copy as _copy
    n_rep = int(plan.passes or 1)
    if n_rep <= 1:
        return
    n0 = max(1, plan.n_layers)
    paths0, cols0, design0 = list(plan.paths), list(plan.columns), dict(plan.design)
    for i in range(1, n_rep):
        for pf in paths0:
            q = _copy.copy(pf)
            q.k = pf.k + i * n0
            q.id = f"{pf.id}_p{i}"
            plan.paths.append(q)
        for k, g in design0.items():
            plan.design[k + i * n0] = g
    for c in cols0:
        c.centers = [(k + i * n0, x, y) for i in range(n_rep) for (k, x, y) in c.centers]
    plan.passes = 1


def add_base_pad(plan: BuildPlan, profile: ProcessProfile | None = None, *, layers: int = BASE_PAD_LAYERS_DEFAULT,
                 pitch: Union[str, float, None] = "auto", margin_mm: float | None = None) -> dict:
    """Put a circular 2D pad of `layers` layers under `plan` (in place) and lift everything else by `layers`.

    The pad is the smallest circle enclosing everything the plan prints, grown by one line width (`margin_mm`
    default), filled with the dense spiral of `pad_2d` (pitch "auto", layers rotated as pad_2d does).
    Returns {"layers", "diameter_um", "center_mm"} (also stored as plan.extra_header lines)."""
    import shapely
    from shapely import affinity
    from shapely.geometry import MultiPoint
    p = profile or plan.profile
    n = int(layers)
    if n < 1 or n > 2000:
        raise ValueError(f"base pad: layers must be 1–2000 (got {layers})")
    pts = _plan_footprint_points(plan)
    if not pts:
        raise ValueError("base pad: the plan prints nothing to put a pad under")
    circ = shapely.minimum_bounding_circle(MultiPoint(pts))
    c = circ.centroid
    r = float(shapely.minimum_bounding_radius(MultiPoint(pts)))
    m = float(margin_mm) if margin_mm is not None else float(p.line_width_mm)
    dia = 2.0 * (r + m)
    _expand_passes(plan)
    pad = pad_2d(dia, None, p, pitch=pitch, layers=n, name="BasePad")
    if pad.passes > 1:                                  # an unrotated pad repeats one layer in place: make it explicit
        _expand_passes(pad)
    cx, cy = float(c.x), float(c.y)
    for pf in plan.paths:
        pf.k += n
    for col in plan.columns:
        col.centers = [(k + n, x, y) for (k, x, y) in col.centers]
    for lyr in plan.layers or []:
        if hasattr(lyr, "k"):
            lyr.k += n
    plan.design = {k + n: g for k, g in plan.design.items()}
    pad_paths = []
    for pf in pad.paths:
        pf.vertices = [(x + cx, y + cy) for x, y in pf.vertices]
        pf.id = "PAD_" + pf.id
        pad_paths.append(pf)
    plan.paths = pad_paths + list(plan.paths)
    for k, g in pad.design.items():
        plan.design[k] = affinity.translate(g, cx, cy)
    info = {"layers": n, "diameter_um": dia * 1000.0, "center_mm": (cx, cy)}
    plan.extra_header.append(f"base pad: Ø {dia * 1000:.0f} µm circle, {n} layer(s) (layers 0–{n - 1}); the design "
                             f"starts on layer {n}; {pad.scale_note}")
    plan.extra_header += [ln for ln in pad.extra_header]
    return info
