"""
ajslice.echem.fv — one steady-state diffusion solve on a pixel / voxel grid (finite volumes; numpy + scipy only; ours).

    sol = solve(D, spacing, periodic=(False, False))        D[z, …]: local diffusivity / D0 (0 = no transport)

* Axis 0 is the flow direction z: row 0 is the current collector (c = 0 on its outer face), the last row the separator
  side (c = 1 on its outer face).  The Dirichlet value sits on the outer face of the first / last row (half a cell away),
  as in TauFactor's solvers.
* Between two neighbours the face conductance is the harmonic mean of their D (series of two half cells) × face area /
  spacing, so a channel next to a porous wall and a wall next to solid are both exact for a 1D series.
* The other axes have no flux through their outer faces (2D cut), or are periodic (`periodic`, the unit cell).
* Groups of cells with no path to either face are left out (their concentration is NaN, `isolated`).  A group that
  touches only one face takes that face's value and carries no flux (a dead end).

Returns concentration, face-averaged flux density at the cell centres, the total flux through the top and the bottom
(they agree to the solver tolerance) and the timing.  Units follow `spacing` (µm in the app): the flux density is in
D0 × (1 / spacing unit) for a unit concentration difference.

    sol = solve_sink(D, K, spacing, top=None)                1.9 (E3m): the same grid with a first-order sink

`solve_sink` solves ∇·(D ∇c) = K c with c = 1 on the upper face of the cells marked `top` (default: the last row) and
no flux through every other outer face — the current collector (row 0's lower face) included.  K ≥ 0 per cell, in
1 / spacing unit² (the sink rate over D0).  A group of cells with no path to a `top` face holds c = 0 when any of its
cells has a sink (all consumed, nothing supplied) and NaN when none has (`unsupplied`).  It returns the flux in
through the `top` faces and the total the sink takes (they agree to the solver tolerance).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components

#: direct sparse solve up to this many unknowns in 2D (SuperLU, exact); CG with a Jacobi preconditioner above it and
#: in 3D (ours, measured on the test fixtures: the direct solve of a 2D cut of 200 k pixels takes ≈ 0.6 s)
DIRECT_MAX_2D = 400_000
CG_RTOL = 1e-8


@dataclass
class FVSolution:
    c: np.ndarray                      # concentration, NaN where nothing conducts or the cell is isolated
    j: list                            # flux density per axis at the cell centres (axis 0 negative = downward)
    flux_top: float                    # total flux in through the top face (per unit depth in 2D)
    flux_bottom: float                 # total flux out through the bottom face
    conducting: np.ndarray             # D > 0
    isolated: np.ndarray               # conducting, but no path to either face
    n_unknowns: int = 0
    method: str = ""
    seconds: float = 0.0
    info: dict = field(default_factory=dict)

    @property
    def flux(self) -> float:
        return 0.5 * (self.flux_top + self.flux_bottom)

    @property
    def mismatch(self) -> float:
        m = max(abs(self.flux_top), abs(self.flux_bottom))
        return abs(self.flux_top - self.flux_bottom) / m if m > 0 else 0.0


def harmonic(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """2ab / (a + b), 0 where either is 0."""
    s = a + b
    out = np.zeros(np.broadcast(a, b).shape, dtype=float)
    m = (a > 0) & (b > 0)
    out[m] = 2.0 * (a * b)[m] / s[m]
    return out


def _pairs(idx: np.ndarray, D: np.ndarray, ax: int, periodic: bool):
    """(i, j, harmonic D) of the neighbour pairs along `ax` (both conducting)."""
    n = idx.shape[ax]
    if n < 2:
        return None
    if periodic:
        a, b = idx, np.roll(idx, -1, axis=ax)
        da, db = D, np.roll(D, -1, axis=ax)
    else:
        sl0 = [slice(None)] * idx.ndim
        sl1 = [slice(None)] * idx.ndim
        sl0[ax], sl1[ax] = slice(0, n - 1), slice(1, n)
        a, b, da, db = idx[tuple(sl0)], idx[tuple(sl1)], D[tuple(sl0)], D[tuple(sl1)]
    m = (a >= 0) & (b >= 0)
    return a[m], b[m], harmonic(da[m], db[m])


def solve(D: np.ndarray, spacing: Sequence[float], periodic: Optional[Sequence[bool]] = None, *,
          method: str = "auto", rtol: float = CG_RTOL, maxiter: int = 20000) -> FVSolution:
    """Steady diffusion with c = 1 above the last row and c = 0 below the first (see the module docstring).
    `D[z, …]` ≥ 0 (D / D0), `spacing` the cell size per axis, `periodic` one flag per axis (axis 0 never)."""
    t0 = time.perf_counter()
    D = np.asarray(D, dtype=float)
    nd = D.ndim
    h = [float(s) for s in spacing]
    if len(h) != nd:
        raise ValueError(f"spacing needs one value per axis ({nd}), got {len(h)}")
    per = [False] + [bool(p) for p in (periodic or [False] * nd)[1:]]
    vol = float(np.prod(h))
    cond = D > 0
    n = int(cond.sum())
    idx = -np.ones(D.shape, dtype=np.int64)
    idx[cond] = np.arange(n)
    rows, cols, vals = [], [], []
    for ax in range(nd):
        pr = _pairs(idx, D, ax, per[ax])
        if pr is None:
            continue
        a, b, g = pr
        g = g * vol / (h[ax] * h[ax])                    # harmonic D × face area / spacing
        rows += [a, b]
        cols += [b, a]
        vals += [g, g]
    area0 = vol / h[0]
    gb = np.zeros(D.shape)
    gt = np.zeros(D.shape)
    gb[0] = 2.0 * D[0] * area0 / h[0]                     # half a cell to the outer face
    gt[-1] = 2.0 * D[-1] * area0 / h[0]
    gb_v, gt_v = gb[cond], gt[cond]
    if rows:
        r_ = np.concatenate(rows)
        c_ = np.concatenate(cols)
        v_ = np.concatenate(vals)
    else:
        r_ = c_ = np.zeros(0, dtype=np.int64)
        v_ = np.zeros(0)
    G = sp.csr_matrix((v_, (r_, c_)), shape=(n, n))
    # groups with no path to a face: singular -> left out
    ncomp, lab = connected_components(G, directed=False)
    has_bc = np.zeros(ncomp, dtype=bool)
    np.logical_or.at(has_bc, lab, (gb_v + gt_v) > 0)
    keep = has_bc[lab]
    sel = np.flatnonzero(keep)
    m = sel.size
    x = np.full(n, np.nan)
    meth = ""
    info: dict = {"components": int(ncomp)}
    if m:
        Gs = G[sel][:, sel]
        deg = np.asarray(Gs.sum(axis=1)).ravel() + gb_v[sel] + gt_v[sel]
        A = (sp.diags(deg) - Gs).tocsr()
        rhs = gt_v[sel] * 1.0
        use_direct = method == "direct" or (method == "auto" and nd == 2 and m <= DIRECT_MAX_2D)
        if use_direct:
            xs = spla.spsolve(A.tocsc(), rhs, permc_spec="MMD_AT_PLUS_A")
            meth = "direct"
        else:
            M = sp.diags(1.0 / deg)
            x0 = np.zeros(m)
            # a linear start between the faces (fewer CG steps)
            zc = np.indices(D.shape)[0][cond][sel]
            x0[:] = (zc + 0.5) / D.shape[0]
            xs, cg_info = spla.cg(A, rhs, x0=x0, rtol=rtol, maxiter=maxiter, M=M)
            info["cg_info"] = int(cg_info)
            meth = "cg"
        x[sel] = xs
    c = np.full(D.shape, np.nan)
    c[cond] = x
    isolated = np.zeros(D.shape, dtype=bool)
    isolated[cond] = ~keep
    # fluxes (face values averaged to the cell centres; 0 through closed faces)
    cz = np.where(np.isfinite(c), c, 0.0)
    j = []
    for ax in range(nd):
        nax = D.shape[ax]
        jc = np.zeros(D.shape)
        if nax >= 2:
            if per[ax]:
                dn = np.roll(D, -1, axis=ax)
                cn = np.roll(cz, -1, axis=ax)
                face = -harmonic(D, dn) * (cn - cz) / h[ax]          # face between i and i+1 (wrapping)
                face = np.where(np.isfinite(c) & np.isfinite(np.roll(c, -1, axis=ax)), face, 0.0)
                jc = 0.5 * (face + np.roll(face, 1, axis=ax))
            else:
                sl0 = [slice(None)] * nd
                sl1 = [slice(None)] * nd
                sl0[ax], sl1[ax] = slice(0, nax - 1), slice(1, nax)
                s0, s1 = tuple(sl0), tuple(sl1)
                ok = np.isfinite(c[s0]) & np.isfinite(c[s1])
                face = np.where(ok, -harmonic(D[s0], D[s1]) * (cz[s1] - cz[s0]) / h[ax], 0.0)
                pad_lo = [(0, 0)] * nd
                pad_hi = [(0, 0)] * nd
                pad_lo[ax] = (1, 0)
                pad_hi[ax] = (0, 1)
                below = np.pad(face, pad_lo)                         # the face on the low side of each cell
                above = np.pad(face, pad_hi)                         # the face on the high side
                if ax == 0:                                          # the two Dirichlet faces
                    fin = np.isfinite(c)
                    below[0] = np.where(fin[0], -2.0 * D[0] * (cz[0] - 0.0) / h[0], 0.0)
                    above[-1] = np.where(fin[-1], -2.0 * D[-1] * (1.0 - cz[-1]) / h[0], 0.0)
                jc = 0.5 * (below + above)
        j.append(jc)
    fin = np.isfinite(c)
    flux_top = float(np.sum(np.where(fin[-1], gt[-1] * (1.0 - cz[-1]), 0.0)))
    flux_bot = float(np.sum(np.where(fin[0], gb[0] * cz[0], 0.0)))
    return FVSolution(c=c, j=j, flux_top=flux_top, flux_bottom=flux_bot, conducting=cond, isolated=isolated,
                      n_unknowns=m, method=meth, seconds=time.perf_counter() - t0, info=info)


# --------------------------------------------------------------------------- #
# 1.9 (E3m): the same grid with a first-order sink and a closed bottom (the penetration mode)
# --------------------------------------------------------------------------- #
@dataclass
class SinkSolution:
    c: np.ndarray                      # concentration (1 on the top faces), NaN where nothing conducts or no supply
    j: list                            # flux density per axis at the cell centres (axis 0 negative = downward)
    flux_in: float                     # total flux in through the top faces (per unit depth in 2D)
    sink: float                        # total the sink takes, Σ K c × cell volume
    conducting: np.ndarray             # D > 0
    unsupplied: np.ndarray             # conducting, but no path to a top face
    n_unknowns: int = 0
    method: str = ""
    seconds: float = 0.0
    info: dict = field(default_factory=dict)

    @property
    def mismatch(self) -> float:
        m = max(abs(self.flux_in), abs(self.sink))
        return abs(self.flux_in - self.sink) / m if m > 0 else 0.0


def solve_sink(D: np.ndarray, K: np.ndarray, spacing: Sequence[float], periodic: Optional[Sequence[bool]] = None, *,
               top: Optional[np.ndarray] = None, method: str = "auto", rtol: float = CG_RTOL,
               maxiter: int = 20000) -> SinkSolution:
    """∇·(D ∇c) = K c, c = 1 on the upper face of the `top` cells, no flux elsewhere (see the module docstring).
    `D[z, …]` ≥ 0 (D / D0), `K` ≥ 0 (same shape or a scalar, 1 / spacing unit²), `spacing` per axis, `periodic` one
    flag per axis (axis 0 never), `top` a boolean mask (default: the last row)."""
    t0 = time.perf_counter()
    D = np.asarray(D, dtype=float)
    nd = D.ndim
    K = np.broadcast_to(np.asarray(K, dtype=float), D.shape)
    h = [float(s) for s in spacing]
    if len(h) != nd:
        raise ValueError(f"spacing needs one value per axis ({nd}), got {len(h)}")
    if np.any(K < 0):
        raise ValueError("the sink rate K must be ≥ 0")
    per = [False] + [bool(p) for p in (periodic or [False] * nd)[1:]]
    vol = float(np.prod(h))
    cond = D > 0
    n = int(cond.sum())
    idx = -np.ones(D.shape, dtype=np.int64)
    idx[cond] = np.arange(n)
    rows, cols, vals = [], [], []
    for ax in range(nd):
        pr = _pairs(idx, D, ax, per[ax])
        if pr is None:
            continue
        a, b, g = pr
        g = g * vol / (h[ax] * h[ax])                    # harmonic D × face area / spacing
        rows += [a, b]
        cols += [b, a]
        vals += [g, g]
    if top is None:
        top = np.zeros(D.shape, dtype=bool)
        top[-1] = True
    top = np.asarray(top, dtype=bool) & cond
    area0 = vol / h[0]
    gt = np.where(top, 2.0 * D * area0 / h[0], 0.0)       # half a cell to the top face
    kv = np.where(cond, K * vol, 0.0)
    gt_v, kv_v = gt[cond], kv[cond]
    if rows:
        r_ = np.concatenate(rows)
        c_ = np.concatenate(cols)
        v_ = np.concatenate(vals)
    else:
        r_ = c_ = np.zeros(0, dtype=np.int64)
        v_ = np.zeros(0)
    G = sp.csr_matrix((v_, (r_, c_)), shape=(n, n))
    ncomp, lab = connected_components(G, directed=False)
    has_top = np.zeros(ncomp, dtype=bool)
    np.logical_or.at(has_top, lab, gt_v > 0)
    has_sink = np.zeros(ncomp, dtype=bool)
    np.logical_or.at(has_sink, lab, kv_v > 0)
    keep = has_top[lab]
    sel = np.flatnonzero(keep)
    m = sel.size
    x = np.full(n, np.nan)
    x[~keep & has_sink[lab]] = 0.0                        # consumed, nothing supplied
    meth = ""
    info: dict = {"components": int(ncomp)}
    if m:
        Gs = G[sel][:, sel]
        deg = np.asarray(Gs.sum(axis=1)).ravel() + gt_v[sel] + kv_v[sel]
        A = (sp.diags(deg) - Gs).tocsr()
        rhs = gt_v[sel] * 1.0
        use_direct = method == "direct" or (method == "auto" and nd == 2 and m <= DIRECT_MAX_2D)
        if use_direct:
            xs = spla.spsolve(A.tocsc(), rhs, permc_spec="MMD_AT_PLUS_A")
            meth = "direct"
        else:
            M = sp.diags(1.0 / deg)
            xs, cg_info = spla.cg(A, rhs, x0=np.ones(m), rtol=rtol, maxiter=maxiter, M=M)
            info["cg_info"] = int(cg_info)
            meth = "cg"
        x[sel] = xs
    c = np.full(D.shape, np.nan)
    c[cond] = x
    unsupplied = np.zeros(D.shape, dtype=bool)
    unsupplied[cond] = ~keep
    # fluxes (face values averaged to the cell centres; 0 through closed faces, the collector's included)
    fin = np.isfinite(c)
    cz = np.where(fin, c, 0.0)
    j = []
    for ax in range(nd):
        nax = D.shape[ax]
        jc = np.zeros(D.shape)
        if per[ax] and nax >= 2:
            dn = np.roll(D, -1, axis=ax)
            cn = np.roll(cz, -1, axis=ax)
            face = -harmonic(D, dn) * (cn - cz) / h[ax]
            face = np.where(fin & np.roll(fin, -1, axis=ax), face, 0.0)
            jc = 0.5 * (face + np.roll(face, 1, axis=ax))
        elif nax >= 2 or ax == 0:
            if nax >= 2:
                sl0 = [slice(None)] * nd
                sl1 = [slice(None)] * nd
                sl0[ax], sl1[ax] = slice(0, nax - 1), slice(1, nax)
                s0, s1 = tuple(sl0), tuple(sl1)
                ok = fin[s0] & fin[s1]
                face = np.where(ok, -harmonic(D[s0], D[s1]) * (cz[s1] - cz[s0]) / h[ax], 0.0)
                pad_lo = [(0, 0)] * nd
                pad_hi = [(0, 0)] * nd
                pad_lo[ax] = (1, 0)
                pad_hi[ax] = (0, 1)
                below = np.pad(face, pad_lo)
                above = np.pad(face, pad_hi)
            else:
                below = np.zeros(D.shape)
                above = np.zeros(D.shape)
            if ax == 0:                                          # the top faces held at c = 1
                above = np.where(top & fin, -2.0 * D * (1.0 - cz) / h[0], above)
            jc = 0.5 * (below + above)
        j.append(jc)
    flux_in = float(np.sum(np.where(top & fin, gt * (1.0 - cz), 0.0)))
    taken = float(np.sum(np.where(fin, kv * cz, 0.0)))
    return SinkSolution(c=c, j=j, flux_in=flux_in, sink=taken, conducting=cond, unsupplied=unsupplied,
                        n_unknowns=m, method=meth, seconds=time.perf_counter() - t0, info=info)
