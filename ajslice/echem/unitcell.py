"""
ajslice.echem.unitcell — one periodic lattice cell in 3D: voxels, the through-thickness diffusion solve, and the check
against the TauFactor table (v1.3, item 4; ours).

The cell is built the way the table was (design notes, C3): the struts are the centre lines of one periodic cell
(node = body-centred, diamond = diamond cubic with [001] up, x = corner pillar + crossing struts) stretched in z so the
struts lean at the strut angle; a voxel is solid when its centre is within r of a centre line, with r set so the solid
share is the asked density.  The solve is `fv.solve` with c = 1 on the top face, c = 0 on the bottom face and periodic
sides — TauFactor's PeriodicSolver set-up — so the electrolyte's tortuosity factor τ = ε D0 / D_eff matches the table
(`hsa.load_lookup`, `tau_z_pore`) within a few per cent at 48–64 voxels a side.

A second solve lets the electrolyte through the printed struts too, at D0 · ε_wall^α (the porosity inside a printed
line, Bruggeman): the through-thickness transport of the whole cell, walls included.
"""
from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np

from . import fv

CELLS = ("node", "diamond", "x")
#: voxels across one cell (the brief: 48–64); 48 keeps one solve near a second on two CPUs (ours)
N_DEFAULT = 48
N_RANGE = (32, 64)


def stretch(cell: str, angle_deg: float) -> float:
    """h / a of the cell whose struts lean at `angle_deg` from the substrate: node and diamond √2 tan θ (their struts
    run along the plan diagonal), x tan θ (its struts run along a cell edge)."""
    t = math.tan(math.radians(float(angle_deg)))
    if cell in ("node", "diamond"):
        return math.sqrt(2.0) * t
    if cell == "x":
        return t
    raise ValueError(f"no 3D unit cell for {cell!r} (one of {', '.join(CELLS)})")


def segments(cell: str, a: float, h: float) -> list:
    """Centre-line segments (A, B) of one periodic cell [0, a] × [0, a] × [0, h], coordinates (x, y, z)."""
    S = []
    if cell == "node":
        c = (0.5 * a, 0.5 * a, 0.5 * h)
        for (i, j) in ((0, 0), (1, 0), (0, 1), (1, 1)):
            S.append(((i * a, j * a, 0.0), c))
            S.append((c, (i * a, j * a, h)))
    elif cell == "diamond":
        fcc = [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0)]
        q = (.25, .25, .25)
        V = [(-.25, -.25, -.25), (.25, .25, -.25), (.25, -.25, .25), (-.25, .25, .25)]
        for f in fcc:
            b = tuple(f[k] + q[k] for k in range(3))
            for v in V:
                e = tuple(b[k] + v[k] for k in range(3))
                S.append(((b[0] * a, b[1] * a, b[2] * h), (e[0] * a, e[1] * a, e[2] * h)))
    elif cell == "x":
        S += [((0, 0, 0), (0, 0, h)), ((0, 0, 0), (a, 0, h)), ((a, 0, 0), (0, 0, h)),
              ((0, 0, 0), (0, a, h)), ((0, a, 0), (0, 0, h))]
    else:
        raise ValueError(f"no 3D unit cell for {cell!r} (one of {', '.join(CELLS)})")
    return [(np.array(A, float), np.array(B, float)) for A, B in S]


def _seg_dist(P: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    AB = B - A
    L2 = float(AB @ AB)
    AP = P - A
    t = np.clip((AP @ AB) / L2, 0.0, 1.0) if L2 > 0 else np.zeros(P.shape[:-1])
    Q = A + t[..., None] * AB
    return np.sqrt(((P - Q) ** 2).sum(-1))


def distance_field(cell: str, n: int, nh: int) -> np.ndarray:
    """D[z, y, x] (voxels): distance from each voxel centre to the nearest strut centre line of an infinite array of
    `cell` (n × n × nh voxels per cell), clipped at half the larger cell size."""
    a, h = float(n), float(nh)
    cutoff = 0.5 * max(a, h)
    xs = np.arange(n) + 0.5
    zs = np.arange(nh) + 0.5
    D = np.full((nh, n, n), cutoff, dtype=np.float32)
    for A, B in segments(cell, a, h):
        for ix in (-1, 0, 1):
            for iy in (-1, 0, 1):
                for iz in (-1, 0, 1):
                    off = np.array([ix * a, iy * a, iz * h])
                    A2, B2 = A + off, B + off
                    lo = np.minimum(A2, B2) - cutoff
                    hi = np.maximum(A2, B2) + cutoff
                    i0, i1 = max(0, int(math.floor(lo[0] - 0.5))), min(n, int(math.ceil(hi[0] - 0.5)) + 1)
                    j0, j1 = max(0, int(math.floor(lo[1] - 0.5))), min(n, int(math.ceil(hi[1] - 0.5)) + 1)
                    k0, k1 = max(0, int(math.floor(lo[2] - 0.5))), min(nh, int(math.ceil(hi[2] - 0.5)) + 1)
                    if i0 >= i1 or j0 >= j1 or k0 >= k1:
                        continue
                    Z, Y, X = np.meshgrid(zs[k0:k1], xs[j0:j1], xs[i0:i1], indexing="ij")
                    P = np.stack([X, Y, Z], -1).astype(np.float32)
                    d = _seg_dist(P, A2.astype(np.float32), B2.astype(np.float32))
                    sub = D[k0:k1, j0:j1, i0:i1]
                    np.minimum(sub, d, out=sub)
    return D


def voxels(cell: str, rho: float, angle_deg: float, n: int = N_DEFAULT) -> dict:
    """The solid voxels of one cell at density `rho`: {"solid" bool[z, y, x], "n", "nh", "r_vox", "rho_real",
    "angle_real" (the angle after rounding the height to whole voxels, never below the asked one), "a_over_d"}."""
    if cell not in CELLS:
        raise ValueError(f"no 3D unit cell for {cell!r} (one of {', '.join(CELLS)})")
    if not 0.0 < float(rho) < 1.0:
        raise ValueError(f"density must be between 0 and 1 (got {rho})")
    n = int(min(max(int(n), N_RANGE[0]), N_RANGE[1]))
    n += n % 2
    s = stretch(cell, angle_deg)
    nh = 2 * int(math.ceil(s * n / 2.0 - 1e-9))               # even, rounded up: the angle is at least the asked one
    D = distance_field(cell, n, nh)
    r = float(np.quantile(D.astype(np.float64), float(rho)))
    solid = D <= r
    s_real = nh / n
    if cell == "x":
        ang = math.degrees(math.atan(s_real))
    else:
        ang = math.degrees(math.atan(s_real / math.sqrt(2.0)))
    return {"solid": solid, "n": n, "nh": nh, "r_vox": r, "rho_real": float(solid.mean()), "angle_real": ang,
            "a_over_d": n / (2.0 * r) if r > 0 else float("inf"), "distance": D}


def table_values(cell: str, rho: float, angle_deg: float) -> dict:
    """The TauFactor table's values for the cell (`hsa.lookup`: interpolated in ρ and the angle)."""
    from .. import hsa
    return hsa.lookup(cell, rho, angle_deg)


def unit_cell(cell: str, rho: float, angle_deg: float, *, n: int = N_DEFAULT, eps_wall: Optional[float] = None,
              alpha: Optional[float] = None, walls: bool = True, keep_field: bool = True) -> dict:
    """Solve one cell (see the module docstring).  Returns {"cell", "rho", "angle_deg", "n", "nh", "rho_real",
    "angle_real", "eps" (electrolyte share, channels), "deff_ratio" (D_eff / D0, channels only), "tau" (ε D0 / D_eff),
    "table" {"tau", "deff_ratio", "rho"}, "dev_tau" (tau / table − 1), "walls" {"eps", "deff_ratio", "tau",
    "d_wall"} (walls at D0 ε_wall^α), "c" (z, y, x concentration, channels only, when keep_field), "solid", "seconds"}."""
    from .. import hsa
    t0 = time.perf_counter()
    eps_wall = hsa.EPS_WALL_DEFAULT if eps_wall is None else float(eps_wall)
    alpha = hsa.ALPHA_DEFAULT if alpha is None else float(alpha)
    vx = voxels(cell, rho, angle_deg, n)
    solid = vx["solid"]
    nh, n_ = vx["nh"], vx["n"]
    pore = (~solid).astype(float)
    s1 = fv.solve(pore, (1.0, 1.0, 1.0), (False, True, True))
    area = float(n_ * n_)
    deff = s1.flux * nh / area
    eps = float(pore.mean())
    tau = eps / deff if deff > 0 else float("inf")
    tab = table_values(cell, rho, angle_deg)
    out = {"cell": cell, "rho": float(rho), "angle_deg": float(angle_deg), "n": n_, "nh": nh,
           "rho_real": vx["rho_real"], "angle_real": vx["angle_real"], "a_over_d": vx["a_over_d"],
           "eps": eps, "deff_ratio": deff, "tau": tau,
           "table": {"tau": tab.get("tau_z_pore"), "deff_ratio": tab.get("Deff_z_pore"), "rho": float(rho),
                     "flags": tab.get("flags", [])},
           "dev_tau": (tau / float(tab["tau_z_pore"]) - 1.0) if tab.get("tau_z_pore") else None,
           "dev_deff": (deff / float(tab["Deff_z_pore"]) - 1.0) if tab.get("Deff_z_pore") else None,
           "mismatch": s1.mismatch, "method": s1.method, "solid": solid}
    out["r_vox"] = vx["r_vox"]
    if keep_field:
        out["c"] = s1.c.astype(np.float32)
        out["distance"] = vx["distance"]
    if walls:
        dw = eps_wall ** alpha
        Dw = np.where(solid, dw, 1.0)
        s2 = fv.solve(Dw, (1.0, 1.0, 1.0), (False, True, True))
        deff_w = s2.flux * nh / area
        eps_w = eps + (1.0 - eps) * eps_wall
        out["walls"] = {"eps": eps_w, "deff_ratio": deff_w, "tau": eps_w / deff_w if deff_w > 0 else float("inf"),
                        "d_wall": dw, "eps_wall": eps_wall, "alpha": alpha}
        if keep_field:
            out["c_walls"] = s2.c.astype(np.float32)
    out["seconds"] = time.perf_counter() - t0
    return out


def mid_slice(res: dict, which: str = "c") -> np.ndarray:
    """The x–z plane through the middle of the cell (y = n / 2): concentration with NaN in the struts (the fallback
    picture without OpenGL)."""
    c = res.get(which)
    if c is None:
        return np.zeros((1, 1))
    return np.asarray(c[:, c.shape[1] // 2, :])


def surface_mesh(res: dict, step: int = 2) -> Optional[dict]:
    """The struts' surface of a solved cell as a triangle mesh {"verts" (m, 3) x, y, z voxels, "faces" (k, 3)} — the
    3D view's picture (marching cubes on the distance field at r; scikit-image).  None without the field."""
    D, r = res.get("distance"), res.get("r_vox")
    if D is None or r is None:
        return None
    from skimage.measure import marching_cubes
    pad = np.pad(np.asarray(D, dtype=np.float32), 1, mode="constant", constant_values=float(np.max(D)) + 1.0)
    try:
        v, f, _n, _val = marching_cubes(pad, level=float(r), step_size=int(step), allow_degenerate=False)
    except (ValueError, RuntimeError):
        return None
    v = v - 1.0
    v = np.clip(v, 0.0, None)
    return {"verts": v[:, ::-1].astype(np.float32), "faces": f.astype(np.int32)}
