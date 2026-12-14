"""
ajslice.orient — suggest turning the model before it is sliced (v1.6 work-package; D8, process rule: "Yes" — Tartnik
suggests turning the model; it never turns it silently).

A model is often drawn the way it stands on a desk, not the way it builds best by aerosol jet: a bracket with its arm in
the air has a flat ceiling under the arm, the same bracket lying on its side has none. This module finds the ways up
worth trying, scores each one cheaply from the mesh, and confirms the best one or two with a real slice. It only
ever *suggests*: the CLI turns the model on `--orient best`, the app on the *Turn it* button (an undoable edit).

1. **Candidate ways up** (`candidate_poses`): the six axis flips (as loaded, upside down, ±X and ±Y down) and the
   resting faces of the convex hull — every hull facet whose centre of mass falls inside it (a stable pose), largest
   first, at most `STABLE_POSES_MAX`. Two poses with the same side down are one (turning about the vertical changes no
   layer's shape). A pose is named by its *down* direction in the file's own axes and turned by the smallest rotation
   that points that direction down (`Pose.matrix`).
2. **Cheap score** (`score_poses`, numpy only, no slicing), at the asked scale:
   - *flat ceiling*: down-facing surface so flat that one layer would jut past the one below by more than the
     slicer's FAIL step (`slicer.support.FLAT_STEP_ALLOWED` × the allowed step): tan(inclination) < tan(critical) / that
     factor — a flat overhang, an immediate FAIL whatever its size;
   - *below the critical angle*: down-facing surface below `critical_angle_deg` (the same test as
     `slicer.overhang.mesh_overhang`);
   - both leave out the faces on the build plate (within half a layer of the lowest point: the first layer prints them
     on the substrate);
   - the layer count at the asked size (same rule as `pipeline.layer_count`).
   Ranked by flat ceiling, then below-critical surface — both counted in droplet footprints (π · (droplet / 2)²), so a
   difference smaller than `SURFACE_MARGIN_DROPS` footprints is no difference — then the layer count.
3. **Confirm** (`suggest`): a pose is worth slicing only when its cheap score beats *as loaded*. The best `N_CONFIRM`
   are sliced for real (the caller's slice function, so the CLI keeps the result it will write); a pose is suggested
   only when it has fewer FAIL layers than as loaded, or as many and fewer WARN layers.

The size is the physical size asked for the model as loaded: turning keeps the scale factor, so a part 300 µm tall
standing up is 60 µm tall lying down (the review's T09 compares poses the same way). Only a uniform scale is turned
(a size-to-fit with "scale height separately" is not).

Every number here is ours (computed by ajslice), never a measurement.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from .assumptions import Assumption, register

#: at most this many resting faces of the convex hull are scored, largest base first — a cost cap (a round hull has
#: thousands of tiny resting faces that all score alike), not a physical value [ASSUMED] (ours)
STABLE_POSES_MAX = 12
#: the cheap score's resolution: two ways up whose flat or below-critical surface differ by less than this many droplet
#: footprints (π · (droplet / 2)² at the asked size) score the same — a smaller difference cannot change what the
#: printer deposits [ASSUMED] (ours)
SURFACE_MARGIN_DROPS = 1.0
#: how many of the best-scored ways up a real slice confirms (work-package brief: "the best one or two")
N_CONFIRM = 2
#: two down directions closer than this (1 − cos) are the same pose — float noise of the hull's normals
SAME_POSE_TOL = 1e-9

register(Assumption(
    "STABLE_POSES_MAX", __name__, lambda: STABLE_POSES_MAX, "poses",
    "how many resting faces of the model's convex hull are tried as other ways up (largest first), besides the six "
    "axis flips", "ours, a cost cap (v1.6 work-package) [ASSUMED]", ""))
register(Assumption(
    "SURFACE_MARGIN_DROPS", __name__, lambda: SURFACE_MARGIN_DROPS, "droplet footprints",
    "how much less surface too flat to print another way up must have before a slice checks it",
    "ours (v1.6 work-package) [ASSUMED]", ""))

_DOWN = np.array([0.0, 0.0, -1.0])
_AXIS_NAMES = ((np.array([1.0, 0.0, 0.0]), "X"), (np.array([0.0, 1.0, 0.0]), "Y"), (np.array([0.0, 0.0, 1.0]), "Z"))


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float).reshape(3)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else np.array([0.0, 0.0, -1.0])


def _deg_text(a: float) -> str:
    return f"{a:.0f}°" if abs(a - round(a)) < 0.05 else f"{a:.1f}°"


def _side_name(d: np.ndarray) -> Optional[str]:
    """'+Y' when `d` is a file axis (within float noise), else None."""
    for ax, nm in _AXIS_NAMES:
        c = float(np.dot(d, ax))
        if c > 1.0 - 1e-9:
            return f"+{nm}"
        if c < -1.0 + 1e-9:
            return f"−{nm}"
    return None


@dataclass(frozen=True)
class Pose:
    """One way up: `down` is the direction, in the file's own axes, that points down after the turn (as loaded:
    (0, 0, −1)). `source`: "as loaded", "axis flip" or "resting face"."""
    down: tuple
    source: str = "axis flip"

    @property
    def d(self) -> np.ndarray:
        return _unit(self.down)

    @property
    def angle_deg(self) -> float:
        return math.degrees(math.acos(float(np.clip(np.dot(self.d, _DOWN), -1.0, 1.0))))

    @property
    def axis(self) -> np.ndarray:
        """The rotation axis of the smallest turn that points `down` down (X for upside down)."""
        a = np.cross(self.d, _DOWN)
        n = float(np.linalg.norm(a))
        return a / n if n > 1e-12 else np.array([1.0, 0.0, 0.0])

    def is_as_loaded(self) -> bool:
        return self.angle_deg < 1e-6

    def matrix(self) -> np.ndarray:
        """4 × 4 rotation about the origin (the pipeline centres and bases the model after it)."""
        import trimesh
        if self.is_as_loaded():
            return np.eye(4)
        return trimesh.transformations.rotation_matrix(math.radians(self.angle_deg), self.axis)

    def apply(self, mesh):
        """A turned copy of `mesh` (the mesh itself is never changed)."""
        m = mesh.copy()
        if not self.is_as_loaded():
            m.apply_transform(self.matrix())
        return m

    def _about(self) -> str:
        ax = self.axis
        nm = _side_name(ax)
        if nm is not None:
            # v1.6.0 (blind QA Q2-11): when no side of the file faces down, the axis keeps its sign — "46.6° about +X"
            # and "46.6° about −X" are two different turns; with a side down that side already tells them apart
            return f"about {nm if _side_name(self.d) is None else nm.lstrip('+−')}"
        c = [round(float(v), 2) + 0.0 for v in ax]                       # + 0.0: no "−0.00"
        return f"about the axis ({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f})".replace("-", "−")

    def short(self) -> str:
        """'90° about X' | 'upside down' | 'as loaded'."""
        if self.is_as_loaded():
            return "as loaded"
        if self.angle_deg > 180.0 - 1e-6:
            return "upside down"
        return f"{_deg_text(self.angle_deg)} {self._about()}"

    def text(self) -> str:
        """'turned 90° about X (+Y side down)' | 'turned upside down (180° about X)' | 'as loaded'."""
        if self.is_as_loaded():
            return "as loaded"
        if self.angle_deg > 180.0 - 1e-6:
            return "turned upside down (180° about X)"
        side = _side_name(self.d)
        return f"turned {self.short()}" + (f" ({side} side down)" if side else "")

    def as_dict(self) -> dict:
        return {"text": self.text(), "down": [round(float(v), 6) for v in self.d], "angle_deg": round(self.angle_deg, 3),
                "axis": [round(float(v), 6) for v in self.axis], "source": self.source,
                "matrix": [[round(float(v), 12) for v in row] for row in self.matrix()]}


AS_LOADED = Pose((0.0, 0.0, -1.0), "as loaded")
#: the six axis flips, in the order ties are broken: as loaded, upside down, ±Y down (turned about X), ±X down (about Y)
AXIS_FLIPS = (AS_LOADED, Pose((0.0, 0.0, 1.0)), Pose((0.0, 1.0, 0.0)), Pose((0.0, -1.0, 0.0)),
              Pose((1.0, 0.0, 0.0)), Pose((-1.0, 0.0, 0.0)))


def header_line(pose: Pose) -> str:
    """The line the .lsp header and the summary carry for a slice of a turned model (a plain "-" for the sign: the
    header is ASCII, where "−" would print as "?")."""
    if pose.is_as_loaded():
        return "orientation: as loaded, no better way up found (ours)"
    return f"orientation: {pose.text().replace('−', '-')} before slicing (ours); the model file is unchanged"


def resting_faces(mesh, max_n: int = STABLE_POSES_MAX) -> tuple[list[Pose], list[str]]:
    """The convex hull's resting faces: hull facets (coplanar hull triangles merged) that the centre of mass falls
    inside when projected along the facet's normal — a stable pose — largest first (ties: lowest face index), at most
    `max_n`. Vectorised (trimesh's `compute_stable_poses` takes seconds on a round hull). ([], [note]) when the hull
    cannot be built (a flat or degenerate mesh)."""
    try:
        hull = mesh.convex_hull
        com = np.asarray(mesh.center_mass if mesh.is_volume else hull.center_mass, dtype=float)
        tri = np.asarray(hull.triangles, dtype=float)
        nrm = np.asarray(hull.face_normals, dtype=float)
        area = np.asarray(hull.area_faces, dtype=float)
    except Exception as exc:                             # qhull on a flat / degenerate point set
        return [], [f"no resting faces ({exc.__class__.__name__}: {exc}); axis flips only"]
    if len(tri) == 0:
        return [], ["no resting faces (empty hull); axis flips only"]
    # the centre of mass projected on each face's plane, then a barycentric inside test (with a little float slack)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    p = com[None, :] - np.einsum("ij,ij->i", com[None, :] - a, nrm)[:, None] * nrm
    v0, v1, v2 = b - a, c - a, p - a
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    d20 = np.einsum("ij,ij->i", v2, v0)
    d21 = np.einsum("ij,ij->i", v2, v1)
    den = d00 * d11 - d01 * d01
    ok = np.abs(den) > 1e-300
    den = np.where(ok, den, 1.0)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    eps = 1e-9
    inside = ok & (v >= -eps) & (w >= -eps) & (v + w <= 1.0 + eps)
    groups: list[np.ndarray] = [np.asarray(g, dtype=np.int64) for g in hull.facets]
    in_facet = np.zeros(len(tri), dtype=bool)
    for g in groups:
        in_facet[g] = True
    groups += [np.array([i]) for i in np.nonzero(~in_facet)[0]]
    cands = []
    for g in groups:
        if inside[g].any():
            cands.append((-float(area[g].sum()), int(g.min()), _unit(nrm[g[0]])))
    cands.sort(key=lambda t: (t[0], t[1]))
    return [Pose(tuple(float(x) for x in n), "resting face") for _, _, n in cands[:max_n]], []


def candidate_poses(mesh, max_stable: int = STABLE_POSES_MAX) -> tuple[list[Pose], list[str]]:
    """As loaded first, the other five axis flips, then the hull's resting faces — duplicates (same side down) merged,
    the first kept. Deterministic."""
    rest, notes = resting_faces(mesh, max_stable)
    out: list[Pose] = []
    for p in list(AXIS_FLIPS) + rest:
        if any(float(np.dot(p.d, q.d)) > 1.0 - SAME_POSE_TOL for q in out):
            continue
        out.append(p)
    return out, notes


@dataclass
class PoseScore:
    """The cheap score of one way up at the asked size (ours): surfaces in µm², counted off the build plate."""
    pose: Pose
    index: int
    n_layers: int
    height_um: float
    flat_um2: float          # down-facing surface flatter than the slicer's FAIL step (a flat ceiling)
    below_um2: float         # down-facing surface below the critical angle (includes the flat ceiling)
    total_um2: float
    drop_um2: float          # one droplet footprint, the score's resolution

    def key(self) -> tuple:
        """(flat, below) in droplet footprints (÷ SURFACE_MARGIN_DROPS), then layers, then the candidate order."""
        unit = max(self.drop_um2 * SURFACE_MARGIN_DROPS, 1e-12)
        return (int(round(self.flat_um2 / unit)), int(round(self.below_um2 / unit)), self.n_layers, self.index)

    def as_dict(self) -> dict:
        return {"pose": self.pose.text(), "source": self.pose.source, "layers": self.n_layers,
                "height_um": round(self.height_um, 3), "flat_ceiling_um2": round(self.flat_um2, 1),
                "below_critical_um2": round(self.below_um2, 1),
                "below_critical_share": round(self.below_um2 / self.total_um2, 6) if self.total_um2 > 0 else 0.0}


def score_poses(mesh, profile, scale: float, poses: Optional[list[Pose]] = None, cancel=None) -> list[PoseScore]:
    """Score every pose (as loaded first) at the uniform `scale` of the file as loaded: no slicing, numpy only.
    `cancel` (anything with `check()`) is checked before each pose; None checks nothing."""
    from .model import ANGLE_EPS_DEG
    from .slicer.slice import layer_heights, z_tolerance_layers     # pipeline.layer_count's rule, per pose
    from .slicer.support import FLAT_STEP_ALLOWED
    if poses is None:
        poses, _ = candidate_poses(mesh)
    s = float(scale)
    V = np.asarray(mesh.vertices, dtype=float)
    F = np.asarray(mesh.faces, dtype=np.int64)
    N = np.asarray(mesh.face_normals, dtype=float)
    A = np.asarray(mesh.area_faces, dtype=float) * (s * 1000.0) ** 2          # µm²
    total = float(A.sum())
    crit = float(profile.critical_angle_deg)
    h_mm = float(profile.layer_height_mm)
    tan_flat = math.tan(math.radians(crit)) / float(FLAT_STEP_ALLOWED)
    drop = math.pi * (float(profile.droplet_um) / 2.0) ** 2
    out = []
    for i, p in enumerate(poses):
        if cancel is not None:
            cancel.check()
        up = -p.d
        z = V @ up                                                         # height in file units, this way up
        nz = N @ up
        zmin, zmax = float(z.min()), float(z.max())
        on_plate = np.all(z[F] <= zmin + 0.5 * h_mm / s, axis=1)           # printed on the substrate by layer 0
        down = (-nz > 1e-9) & ~on_plate
        incl = np.degrees(np.arccos(np.clip(-nz, -1.0, 1.0)))              # 0 = flat ceiling, 90 = vertical
        below = down & (incl < crit - ANGLE_EPS_DEG)
        flat = down & (np.tan(np.radians(incl)) < tan_flat)
        H = (zmax - zmin) * s
        tol = z_tolerance_layers(h_mm, max(abs(zmin), abs(zmax)) * s)
        n = len(layer_heights(0.0, H, h_mm, tol)) if H > 0 else 0
        out.append(PoseScore(p, i, n, H * 1000.0, float(A[flat].sum()), float(A[below].sum()), total, drop))
    return out


@dataclass
class Checked:
    """A way up confirmed by a real slice: its layers and its FAIL / WARN layer counts (ours). `result` is the
    SliceResult when the caller keeps it (the CLI writes it)."""
    pose: Pose
    n_layers: int
    fail: int
    warn: int
    result: Any = field(default=None, repr=False)

    def key(self) -> tuple:
        return (self.fail, self.warn, self.n_layers)

    def as_dict(self) -> dict:
        return {"pose": self.pose.text(), "layers": self.n_layers, "fail_layers": self.fail, "warn_layers": self.warn}


def checked_from(pose: Pose, res) -> Checked:
    """Checked from a SliceResult (its per-layer verdicts)."""
    c = res.layer_status_counts()
    return Checked(pose, len(res.plan.layers), int(c.get("fail", 0)), int(c.get("warn", 0)), res)


def slice_counts(mesh, profile, scale: float, **kw) -> Callable[[Pose], Checked]:
    """The default confirm: `pipeline.slice_mesh_obj` of the turned mesh at `scale` (serial unless `workers`), the
    result not kept."""
    from .pipeline import slice_mesh_obj

    def fn(pose: Pose) -> Checked:
        kw.setdefault("workers", 1)
        r = slice_mesh_obj(pose.apply(mesh), profile, scale=scale, **kw)
        c = checked_from(pose, r)
        c.result = None
        return c
    return fn


@dataclass
class OrientSuggestion:
    """What `suggest` found. `best` is the way up to suggest (None: no better way up); `unconfirmed` a better cheap
    score that no slice checked (too big to slice without asking)."""
    scores: list
    ranked: list
    as_loaded: Optional[Checked] = None
    checked: list = field(default_factory=list)
    best: Optional[Checked] = None
    unconfirmed: Optional[PoseScore] = None
    reason: str = ""
    notes: list = field(default_factory=list)
    scoring_s: float = 0.0
    slicing_s: float = 0.0

    @property
    def pose(self) -> Optional[Pose]:
        if self.best is not None:
            return self.best.pose
        return self.unconfirmed.pose if self.unconfirmed is not None else None

    def counts_text(self) -> str:
        """'0 of 30 layers fail (now 1)' (+ ', 0 warn (now 11)' when the FAIL count is the same)."""
        b, a = self.best, self.as_loaded
        if b is None or a is None:
            return ""
        t = f"{b.fail} of {b.n_layers} layers fail (now {a.fail})"
        if b.fail == a.fail:
            t += f", {b.warn} warn (now {a.warn})"
        return t

    def line(self) -> str:
        """The CLI's one line (ours)."""
        if self.best is not None:
            return f"{self.best.pose.text()[0].upper()}{self.best.pose.text()[1:]}: {self.counts_text()} (ours) — " \
                   "--orient best"
        if self.unconfirmed is not None:
            p = self.unconfirmed.pose.text()
            return f"{p[0].upper()}{p[1:]} may print better: less surface too flat to print (ours, not checked by a " \
                   f"slice: {self.reason}) — --orient best"
        return "No better way up found"

    def as_dict(self) -> dict:
        return {"suggested": None if self.pose is None else self.pose.as_dict(),
                "confirmed_by_slice": self.best is not None, "line": self.line(), "reason": self.reason,
                "as_loaded": None if self.as_loaded is None else self.as_loaded.as_dict(),
                "checked": [c.as_dict() for c in self.checked],
                "scored": [s.as_dict() for s in self.scores], "notes": list(self.notes),
                "scoring_seconds": round(self.scoring_s, 3), "slicing_seconds": round(self.slicing_s, 3),
                "basis": "(ours) — flat ceiling and surface below the critical angle from the mesh at the asked size, "
                         "then FAIL / WARN layers of a real slice; the model file is never changed"}


def suggest(mesh, profile, *, scale: float, slice_fn: Optional[Callable[[Pose], Checked]] = None,
            as_loaded: Optional[Checked] = None, confirm: bool = True, layer_limit: Optional[int] = None,
            n_confirm: int = N_CONFIRM, max_stable: int = STABLE_POSES_MAX,
            not_confirmed_reason: str = "", cancel=None) -> OrientSuggestion:
    """Score the ways up of `mesh` at the uniform `scale` (of the file as loaded) and confirm the best one or two.

    `slice_fn(pose) -> Checked` slices one way up (default `slice_counts`); `as_loaded` the as-loaded slice when the
    caller has it. `confirm=False` (too big to slice without asking) only scores: a better cheap score comes back as
    `unconfirmed` with `not_confirmed_reason`. Poses above `layer_limit` layers are not sliced (said in `notes`).
    Deterministic: same mesh, profile and scale → same answer. `cancel` (anything with `check()`, which raises to
    stop) is checked before each pose is scored and before each slice; None checks nothing."""
    t0 = time.perf_counter()
    poses, notes = candidate_poses(mesh, max_stable)
    scores = score_poses(mesh, profile, scale, poses, cancel=cancel)
    a = scores[0]
    ranked = sorted((s for s in scores[1:] if s.key()[:2] < a.key()[:2]), key=PoseScore.key)
    out = OrientSuggestion(scores=scores, ranked=ranked, notes=list(notes), scoring_s=time.perf_counter() - t0)
    if not ranked:
        out.reason = (f"as loaded has the least surface too flat to print of the {len(scores)} ways up scored (ours)")
        return out
    if not confirm:
        out.unconfirmed = ranked[0]
        out.reason = not_confirmed_reason or "not sliced"
        return out
    fn = slice_fn or slice_counts(mesh, profile, scale)
    t1 = time.perf_counter()
    if cancel is not None and as_loaded is None:
        cancel.check()
    out.as_loaded = as_loaded if as_loaded is not None else fn(AS_LOADED)
    al = out.as_loaded
    if al.fail == 0 and al.warn == 0:
        out.reason = f"as loaded already prints: 0 of {al.n_layers} layers fail or warn (ours)"
        out.slicing_s = time.perf_counter() - t1
        return out
    todo = []
    for s in ranked:
        if layer_limit is not None and s.n_layers > layer_limit:
            out.notes.append(f"{s.pose.text()}: {s.n_layers:,} layers, above the {layer_limit:,}-layer limit — not "
                             "sliced")
            continue
        todo.append(s)
        if len(todo) >= n_confirm:
            break
    for s in todo:
        if cancel is not None:
            cancel.check()
        out.checked.append(fn(s.pose))
    out.slicing_s = time.perf_counter() - t1
    better = [c for c in out.checked if (c.fail, c.warn) < (al.fail, al.warn)]
    if better:
        out.best = min(better, key=lambda c: (c.key(), out.checked.index(c)))
        return out
    if out.checked:
        tried = "; ".join(f"{c.pose.text()}: {c.fail} of {c.n_layers} fail, {c.warn} warn" for c in out.checked)
        out.reason = (f"no way up checked by a slice prints better than as loaded ({al.fail} of {al.n_layers} fail, "
                      f"{al.warn} warn) — {tried} (ours)")
    else:
        out.reason = "the ways up that score better are above the layer limit — not sliced"
    return out
