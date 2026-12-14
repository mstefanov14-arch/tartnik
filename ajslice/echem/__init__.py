"""
ajslice.echem — the Echem tab's numbers: how the electrolyte reaches the bottom of a printed electrode (v1.3, item 4).

Qt-free and PyBaMM-free (numpy / scipy / shapely only).  The tab (`gui/echem_page.py`) runs these in a worker thread.

    diffusion.diffusion_map(design, profile, axis="x", pos=None)   a vertical cut: concentration, flux, flow lines,
                                                                   dead-end pores, tau, eps, D_eff / D0
    unitcell.unit_cell(cell, rho, angle_deg)                       one periodic lattice cell in 3D (voxels), checked
                                                                   against the TauFactor table (`hsa.load_lookup`)
    design.describe(design, profile)                               the design as tiers, its table cell and its battery
                                                                   design (for `battery.tiers` / `battery.model`)
    mathpanel.lines(info, cut=None, cell=None)                     the equations with this design's numbers in them

Every number is a model / geometry result (ours), not a measurement and not calibrated to AJ-printed LFP.
Definitions (TauFactor's, Cooper et al. 2016): tortuosity factor tau = eps D0 / D_eff; eps the share of the volume the
electrolyte can use; D_eff the effective diffusivity through the thickness from a steady state with c = 1 at the
separator side (top) and c = 0 at the current collector (bottom), no flux through the sides.
"""
from __future__ import annotations

__all__ = ["diffusion", "unitcell", "design", "mathpanel"]
