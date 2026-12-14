"""
ajslice.slicer.overhang — surface overhang analysis + column lean summary.

Angle convention (SPEC rule 3): measured FROM THE SUBSTRATE, 90° = vertical.
For a mesh face with outward unit normal n, `down_angle = acos(n · -Z)` is the
angle between the normal and straight-down.  A plane's inclination from the
horizontal equals the angle between its normal and the vertical, so for a
down-facing face (n·-Z > 0) the inclination from the substrate IS `down_angle`:
a ceiling has n = -Z → 0° (worst), a 60°-leaning underside → 60°, a vertical
wall → 90° (its normal is horizontal, n·-Z = 0, so it is not down-facing).
A face is an unsupported overhang when it faces down and its inclination is
below the critical angle.  Up-facing faces never need support.

NOTE: the module brief wrote the inclination as `90 − down_angle`; that formula
is inverted (it flags vertical walls and passes ceilings), so it is not used.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import trimesh

from ..model import ANGLE_EPS_DEG, Column, ProcessProfile, printed_arc_radius_for
from ..rules.constraints import lean_angle_deg

log = logging.getLogger(__name__)


@dataclass
class OverhangReport:
    critical_deg: float
    fraction_below: float                 # unsupported area / total area
    area_below_mm2: float
    area_total_mm2: float
    face_mask: np.ndarray                 # bool per face: True = unsupported overhang
    per_face_angle_deg: np.ndarray        # inclination from substrate (90 = vertical wall,
                                          # 0 = horizontal); NaN for up-facing faces
    verdict: str = ""
    fail_fraction: float = 0.01
    n_faces_below: int = 0
    worst_angle_deg: float = 90.0
    notes: list[str] = field(default_factory=list)
    # where it fails (v0.2): failing faces grouped into edge-connected regions, largest first
    regions: list[dict] = field(default_factory=list)       # top `max_regions` by area
    n_regions: int = 0
    worst_face: Optional[int] = None                         # min inclination (ties → largest area)
    worst_xyz_mm: Optional[tuple[float, float, float]] = None   # centroid of the worst face
    worst_region: Optional[dict] = None                      # the region that contains the worst face

    @property
    def printable(self) -> bool:
        return self.fraction_below <= self.fail_fraction

    def summary(self) -> str:
        return (f"{self.verdict}: {self.fraction_below:.2%} of surface area "
                f"({self.area_below_mm2:.4g} mm², {self.n_faces_below} faces) is below "
                f"{self.critical_deg:.0f}° from the substrate (limit {self.fail_fraction:.0%})")


def face_inclination_deg(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    """(inclination_deg, faces_down) for every face.

    inclination = angle(n, −Z) for down-facing faces (0 = flat ceiling,
    90 = vertical), NaN for up-facing / vertical faces."""
    n = np.asarray(mesh.face_normals, dtype=float)
    dot_down = np.clip(-n[:, 2], -1.0, 1.0)             # n · (0,0,-1)
    faces_down = dot_down > 1e-9
    down_angle = np.degrees(np.arccos(dot_down))
    incl = np.full(len(n), np.nan)
    incl[faces_down] = down_angle[faces_down]
    return incl, faces_down


def mesh_overhang(mesh: trimesh.Trimesh, critical_deg: float,
                  profile: Optional[ProcessProfile] = None,
                  fail_fraction: Optional[float] = None,
                  ignore_base: bool = True, base_tol_mm: float = 1e-6,
                  max_regions: int = 10, ignore_faces: Optional[np.ndarray] = None,
                  ignore_reason: str = "of squared-off edge fillets ignored (printed as a sharp edge)") -> OverhangReport:
    """Fraction of surface area that is an unsupported overhang.

    A face fails when it faces down AND its inclination from the substrate is
    below `critical_deg`.  Faces lying ON the substrate (all vertices at
    z ≈ min z) are supported by the substrate and excluded when `ignore_base`.
    Verdict uses `fail_fraction` (default `profile.surface_fail_fraction`, else 1 %).
    Failing faces are grouped into edge-connected regions (`regions`, largest first) and the
    worst face (lowest inclination) is located (`worst_face`, `worst_xyz_mm`, `worst_region`).
    """
    if fail_fraction is None:
        fail_fraction = profile.surface_fail_fraction if profile is not None else 0.01
    incl, faces_down = face_inclination_deg(mesh)
    areas = np.asarray(mesh.area_faces, dtype=float)
    # below critical by more than float noise (ProcessProfile.below_critical, model.ANGLE_EPS_DEG)
    mask = faces_down & (np.nan_to_num(incl, nan=90.0) < critical_deg - ANGLE_EPS_DEG)
    notes: list[str] = []
    if ignore_base and len(mesh.faces):
        z = mesh.vertices[:, 2][mesh.faces]                     # (n, 3)
        on_base = np.all(z <= mesh.bounds[0][2] + base_tol_mm, axis=1)
        n_base = int(np.count_nonzero(mask & on_base))
        if n_base:
            notes.append(f"{n_base} down-facing base faces rest on the substrate (ignored)")
        mask &= ~on_base
    if ignore_faces is not None and len(ignore_faces) == len(mask):
        # v0.4.2: faces of squared-off 3D edge fillets (slicer.fillets) — no longer part of what is printed
        n_ig = int(np.count_nonzero(mask & ignore_faces))
        if n_ig:
            notes.append(f"{n_ig} down-facing face(s) {ignore_reason}")
        mask &= ~np.asarray(ignore_faces, dtype=bool)
    total = float(areas.sum())
    below = float(areas[mask].sum())
    frac = below / total if total > 0 else 0.0
    verdict = "printable" if frac <= fail_fraction else "fix needed"
    worst = float(np.nanmin(incl[mask])) if mask.any() else 90.0
    rep = OverhangReport(critical_deg=float(critical_deg), fraction_below=frac, area_below_mm2=below,
                         area_total_mm2=total, face_mask=mask, per_face_angle_deg=incl, verdict=verdict,
                         fail_fraction=float(fail_fraction), n_faces_below=int(mask.sum()),
                         worst_angle_deg=worst, notes=notes)
    if mask.any():
        _locate(mesh, rep, areas, total, max_regions)
    log.info(rep.summary())
    return rep


def _locate(mesh: trimesh.Trimesh, rep: OverhangReport, areas: np.ndarray, total: float,
            max_regions: int) -> None:
    """Group failing faces into edge-connected regions; find the worst face (lowest inclination,
    ties within 0.05° → largest area) and the region that holds it."""
    mask, incl = rep.face_mask, rep.per_face_angle_deg
    idx = np.nonzero(mask)[0]
    adj = np.asarray(mesh.face_adjacency)
    both = mask[adj[:, 0]] & mask[adj[:, 1]] if len(adj) else np.zeros(0, dtype=bool)
    comps = trimesh.graph.connected_components(adj[both] if len(adj) else np.zeros((0, 2), int),
                                               nodes=idx, min_len=1)
    centers = np.asarray(mesh.triangles_center)
    tri_z = mesh.vertices[:, 2][mesh.faces]
    owner = np.full(len(mask), -1)
    regions = []
    for c in comps:
        c = np.asarray(c, dtype=int)
        a = float(areas[c].sum())
        w = areas[c] / a if a > 0 else np.full(len(c), 1.0 / len(c))
        cxyz = (centers[c] * w[:, None]).sum(axis=0)
        regions.append({"area_mm2": a, "area_fraction": a / total if total > 0 else 0.0,
                        "n_faces": int(len(c)), "min_angle_deg": float(np.nanmin(incl[c])),
                        "xy_mm": (float(cxyz[0]), float(cxyz[1])),
                        "z_range_mm": (float(tri_z[c].min()), float(tri_z[c].max())), "_faces": c})
    regions.sort(key=lambda r: -r["area_mm2"])
    for rid, r in enumerate(regions):
        r["id"] = f"R{rid}"
        owner[r["_faces"]] = rid
    a_min = float(np.nanmin(incl[idx]))
    ties = idx[incl[idx] <= a_min + 0.05]
    wf = int(ties[np.argmax(areas[ties])])
    rep.worst_face = wf
    rep.worst_xyz_mm = tuple(float(v) for v in centers[wf])
    for r in regions:
        r.pop("_faces")
    rep.worst_region = dict(regions[owner[wf]]) if owner[wf] >= 0 else None
    rep.regions = regions[:max_regions]
    rep.n_regions = len(regions)


def face_colors(report: OverhangReport, ok=(120, 160, 200, 255), bad=(220, 60, 40, 255),
                up=(200, 200, 200, 255)) -> np.ndarray:
    """RGBA per face for mesh previews: up-facing grey, supported blue, failing red."""
    n = len(report.face_mask)
    col = np.tile(np.asarray(ok, dtype=np.uint8), (n, 1))
    col[np.isnan(report.per_face_angle_deg)] = up
    col[report.face_mask] = bad
    return col


def lean_basis(layer_height_um: float) -> str:
    """The sentence every lean number must carry."""
    return (f"lean = atan(layer height / per-layer XY step) with the user's layer-height ESTIMATE "
            f"{layer_height_um:g} µm [ASSUMED]; 90° = vertical, measured from the substrate")


def column_lean_report(columns: list[Column], critical_deg: Optional[float] = None,
                       layer_height_mm: Optional[float] = None,
                       strut_width_mm: Optional[dict] = None, profile=None) -> list[dict]:
    """Per-column summary: min / mean lean, where the minimum occurs, total drift and its angle.

    Uses `Column.lean_deg` when populated (rules.check_columns is authoritative after
    run_all_checks; classify fills it before); otherwise recomputes from `centers` with
    `layer_height_mm`.  The step i (centers[i] → centers[i+1]) is reported at its upper layer,
    like the ANGLE flags: `min_lean_k` = k of centers[i+1], `min_lean_xy_um` its XY.
    Every row carries `basis` (the layer-height estimate is [ASSUMED]).  With `profile` and a fitted growth range (or
    a growth margin) the recomputed and effective leans are taken at the growth the checks judge them at
    (`ProcessProfile.lean_dz_mm`), and `basis` says which.
    """
    out: list[dict] = []
    basis = lean_basis(layer_height_mm * 1000.0) if layer_height_mm is not None else \
        "lean from Column.lean_deg; layer height = user estimate [ASSUMED]"
    judged = profile.lean_growth_text("pillar") if profile is not None and layer_height_mm is not None else None
    if judged is not None:
        layer_height_mm = profile.lean_dz_mm(layer_height_mm, "pillar")
        basis = (f"lean = atan(growth per layer / per-layer XY step), {judged}; 90° = vertical, measured from the "
                 "substrate")
    for c in columns:
        leans = list(c.lean_deg)
        if not leans and layer_height_mm is not None and len(c.centers) > 1:
            leans = [lean_angle_deg(x1 - x0, y1 - y0, (k1 - k0) * layer_height_mm)
                     for (k0, x0, y0), (k1, x1, y1) in zip(c.centers, c.centers[1:])]
        (k0, x0, y0), (k1, x1, y1) = c.centers[0], c.centers[-1]
        drift = math.hypot(x1 - x0, y1 - y0)
        n_lay = k1 - k0 + 1
        eff = (lean_angle_deg(x1 - x0, y1 - y0, (k1 - k0) * layer_height_mm)
               if layer_height_mm is not None and k1 > k0 else (min(leans) if leans else 90.0))
        min_lean = min(leans) if leans else 90.0
        if leans:
            i = int(np.argmin(leans))
            km, xm, ym = c.centers[i + 1]
        else:
            km, xm, ym = k0, x0, y0
        row = {
            "id": c.id, "layer_name": c.layer_name, "k_start": k0, "k_end": k1 + 1, "n_layers": n_lay,
            "n_arcs": c.n_drops, "radius_um": c.radius_mm * 1000.0,
            "base_xy_mm": (x0, y0), "tip_xy_mm": (x1, y1), "drift_um": drift * 1000.0,
            "base_xy_um": (round(x0 * 1000.0, 2), round(y0 * 1000.0, 2)),
            "min_lean_deg": min_lean, "mean_lean_deg": float(np.mean(leans)) if leans else 90.0,
            "min_lean_k": int(km), "min_lean_xy_um": (round(xm * 1000.0, 2), round(ym * 1000.0, 2)),
            "effective_lean_deg": eff,
            "ok": (min_lean >= critical_deg - ANGLE_EPS_DEG) if critical_deg is not None else None,
            "basis": basis,
        }
        if getattr(c, "radii", None):                    # v1.6: a drop size per layer — its range
            rr = [c.radius_at(k) for (k, _, _) in c.centers]
            row["radius_um_range"] = (min(rr) * 1000.0, max(rr) * 1000.0)
        if strut_width_mm and c.id in strut_width_mm:
            row["modelled_width_um"] = round(strut_width_mm[c.id] * 1000.0, 2)
            # v1.6 (M1 / D1): the drop model's printed width when the profile is given (2·ArcR held only under
            # the old ArcR = D/2 convention)
            pr = printed_arc_radius_for(profile, c.radius_mm) if profile is not None else c.radius_mm
            row["printed_width_um"] = round(2.0 * pr * 1000.0, 2)
        out.append(row)
    return out
