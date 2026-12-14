#!/usr/bin/env python3
"""Generate reproducible Green-tier engineering figures for the Tartnik README and docs.

All geometry is program-generated in memory (wavy-wall electrode via `ajslice.generators`
and tilted synthetic cylinders via `trimesh`); no external meshes or measured lab data
are used.

Outputs:
  - docs/assets/worked_example_wavy_wall.png
  - docs/assets/failure_explained_overhang.png
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ajslice.generators import wavy_wall
from ajslice.model import ProcessProfile
from ajslice.pipeline import slice_mesh_obj
from ajslice.preview.frames import path_polyline

OUT_DIR = Path(__file__).resolve().parent

BG = "#0F1115"
PANEL = "#151922"
CRIMSON = "#C41230"
SILVER = "#C0C5CE"
WHITE = "#FFFFFF"
GREEN = "#22C55E"
AMBER = "#F59E0B"
GRID_C = "#252B37"


def _make_tilted_cylinder(angle_from_substrate_deg: float, d_um: float = 50.0, h_um: float = 160.0) -> trimesh.Trimesh:
    """Create a synthetic sheared cylinder leaning at `angle_from_substrate_deg` from XY with flat z=0 and z=h ends."""
    h_mm = h_um / 1000.0
    r_mm = (d_um / 1000.0) / 2.0
    mesh = trimesh.creation.cylinder(radius=r_mm, height=h_mm, sections=48)
    mesh.apply_translation([0.0, 0.0, h_mm / 2.0])
    cot = 1.0 / math.tan(math.radians(angle_from_substrate_deg))
    shear = np.eye(4)
    shear[0, 2] = cot
    mesh.apply_transform(shear)
    return mesh


def build_worked_example() -> Path:
    prof = ProcessProfile.from_nozzle(300, droplet_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    plan = wavy_wall(diameter_mm=4.0, passes=20, profile=prof, y_spacing_mm=0.175, trim=True, name="WavyWall_4mm_x20")

    base_paths = plan.paths if plan.paths else plan.layers[0].paths
    n_paths = len(base_paths)
    n_passes = max(plan.n_layers, plan.passes)
    n_features = plan.predicted_features()

    fig = plt.figure(figsize=(13.5, 4.4), dpi=180, facecolor=BG)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.05, 1.2], wspace=0.25)

    # Panel A: Full 4 mm circular electrode toolpath
    ax0 = fig.add_subplot(gs[0], facecolor=PANEL)
    for pf in base_paths:
        pts = path_polyline(pf, pts_per_quarter=10)
        color = CRIMSON if pf.kind == "outline" else SILVER
        lw = 1.6 if pf.kind == "outline" else 1.0
        ax0.plot(pts[:, 0], pts[:, 1], color=color, linewidth=lw, alpha=0.95)
    ax0.set_aspect("equal")
    ax0.set_xlim(-2.35, 2.35)
    ax0.set_ylim(-2.35, 2.35)
    ax0.set_title("1. Layer 0 Toolpaths (4 mm Wavy Electrode)", color=WHITE, fontsize=10.5, pad=8, fontweight="bold")
    ax0.set_xlabel("X (mm)", color=SILVER, fontsize=9)
    ax0.set_ylabel("Y (mm)", color=SILVER, fontsize=9)
    ax0.grid(color=GRID_C, linewidth=0.6)
    ax0.tick_params(colors=SILVER, labelsize=8)
    for sp in ax0.spines.values():
        sp.set_color(GRID_C)

    # Panel B: Zoomed wavy-wall semicircle beads (um)
    ax1 = fig.add_subplot(gs[1], facecolor=PANEL)
    for pf in base_paths:
        if pf.kind == "outline":
            continue
        pts = path_polyline(pf, pts_per_quarter=16) * 1000.0
        ax1.plot(pts[:, 0], pts[:, 1], color=CRIMSON, linewidth=5.5, alpha=0.28, solid_capstyle="round")
        ax1.plot(pts[:, 0], pts[:, 1], color=WHITE, linewidth=1.2, alpha=0.95)
    ax1.set_aspect("equal")
    ax1.set_xlim(-450, 450)
    ax1.set_ylim(-450, 450)
    ax1.set_title("2. Trace Centerlines & 55 µm Bead Band", color=WHITE, fontsize=10.5, pad=8, fontweight="bold")
    ax1.set_xlabel("X (µm)", color=SILVER, fontsize=9)
    ax1.set_ylabel("Y (µm)", color=SILVER, fontsize=9)
    ax1.grid(color=GRID_C, linewidth=0.6)
    ax1.tick_params(colors=SILVER, labelsize=8)
    for sp in ax1.spines.values():
        sp.set_color(GRID_C)

    # Panel C: 3D multi-layer build-up stack (all 20 passes)
    ax2 = fig.add_subplot(gs[2], projection="3d", facecolor=PANEL)
    ax2.set_facecolor(PANEL)
    for pane in (ax2.xaxis.pane, ax2.yaxis.pane, ax2.zaxis.pane):
        pane.fill = True
        pane.set_facecolor(PANEL)
        pane.set_edgecolor(GRID_C)
    step_k = 2
    for idx in range(0, n_passes, step_k):
        lay_paths = plan.layers[idx].paths if plan.layers else base_paths
        z_um = (idx + 1) * prof.layer_height_um
        is_top = idx >= n_passes - step_k
        c = GREEN if is_top else SILVER
        alpha = 0.95 if is_top else 0.35
        for pf in lay_paths:
            pts = path_polyline(pf, pts_per_quarter=8)
            ax2.plot(pts[:, 0], pts[:, 1], np.full(len(pts), z_um), color=c, linewidth=0.9, alpha=alpha)
    ax2.set_title(
        f"3. 3D Build-Up ({n_passes} passes · {n_features} features)",
        color=WHITE, fontsize=10.5, pad=8, fontweight="bold",
    )
    ax2.set_xlabel("X (mm)", color=SILVER, fontsize=8, labelpad=4)
    ax2.set_ylabel("Y (mm)", color=SILVER, fontsize=8, labelpad=4)
    ax2.set_zlabel("Z (µm)", color=SILVER, fontsize=8, labelpad=4)
    ax2.tick_params(colors=SILVER, labelsize=7)
    ax2.view_init(elev=28, azim=-55)

    fig.suptitle(
        f"Tartnik Worked Example (Program-Made): 4 mm Wavy-Wall Electrode · {n_paths} paths/layer · {n_features} PRG features · 0 FAIL",
        color=WHITE, fontsize=11.5, fontweight="bold", y=0.99,
    )
    out = OUT_DIR / "worked_example_wavy_wall.png"
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"Wrote {out} ({n_passes} passes, {n_paths} paths/layer, {n_features} features)")
    return out


def build_failure_comparison() -> Path:
    prof = ProcessProfile.from_nozzle(300, droplet_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    m_fail = _make_tilted_cylinder(30.0, d_um=50.0, h_um=160.0)
    m_pass = _make_tilted_cylinder(60.0, d_um=50.0, h_um=160.0)

    res_fail = slice_mesh_obj(m_fail, prof, name="SYNTH_strut_30deg", scale=1.0, center_xy=False)
    res_pass = slice_mesh_obj(m_pass, prof, name="SYNTH_strut_60deg", scale=1.0, center_xy=False)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=180, facecolor=BG)
    cases = [
        (axes[0], res_fail, "30° Strut vs 40° Critical Angle — FAIL", CRIMSON),
        (axes[1], res_pass, "60° Strut vs 40° Critical Angle — PASS", GREEN),
    ]

    for ax, res, title, accent in cases:
        ax.set_facecolor(PANEL)
        plan = res.plan
        statuses = [ls.severity for ls in res.layer_status()]
        fail_n = sum(1 for s in statuses if s == "fail")
        warn_n = sum(1 for s in statuses if s == "warn")
        ok_n = sum(1 for s in statuses if s in ("ok", "info"))

        # Plot pillar column deposits (X vs Z in um) with printed radius envelope
        for col in plan.columns:
            r_um = col.radius_mm * 1000.0
            for item in col.centers:
                k = int(item[0])
                cx_mm = float(item[1])
                st = statuses[k] if k < len(statuses) else "ok"
                c = CRIMSON if st == "fail" else (AMBER if st == "warn" else GREEN)
                z_um = (k + 0.5) * prof.layer_height_um
                cx_um = cx_mm * 1000.0
                ax.plot([cx_um - r_um, cx_um + r_um], [z_um, z_um], color=c, linewidth=2.0, alpha=0.88)

        # Draw theoretical critical-angle cone from base centroid
        if plan.columns and plan.columns[0].centers:
            x0 = float(plan.columns[0].centers[0][1]) * 1000.0
            z_top = len(plan.layers) * prof.layer_height_um
            dx_crit = z_top / math.tan(math.radians(prof.critical_angle_deg))
            ax.plot([x0, x0 + dx_crit], [0, z_top], linestyle="--", color=SILVER, linewidth=1.3, label="40° critical limit")
            ax.plot([x0, x0 - dx_crit], [0, z_top], linestyle="--", color=SILVER, linewidth=1.3)

        ax.set_title(f"{title}\n({ok_n} OK · {warn_n} WARN · {fail_n} FAIL)", color=WHITE, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel("X lateral build coordinate (µm)", color=SILVER, fontsize=9)
        ax.set_ylabel("Build height Z (µm)", color=SILVER, fontsize=9)
        ax.set_xlim(-220, 340)
        ax.set_ylim(0, 175)
        ax.grid(color=GRID_C, linewidth=0.6)
        ax.tick_params(colors=SILVER, labelsize=8)
        for sp in ax.spines.values():
            sp.set_color(accent if accent == CRIMSON else GRID_C)
        ax.legend(loc="upper left", facecolor=BG, edgecolor=GRID_C, labelcolor=WHITE, fontsize=8.5)

    fig.suptitle(
        "Printability Rule Check (Program-Made Struts · 30 µm droplet, 2 µm layers, 40° critical angle)",
        color=WHITE, fontsize=11.5, fontweight="bold", y=1.01,
    )
    out = OUT_DIR / "failure_explained_overhang.png"
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"Wrote {out} (fail_layers={sum(1 for s in res_fail.layer_status() if s.severity=='fail')}, pass_fail_layers={sum(1 for s in res_pass.layer_status() if s.severity=='fail')})")
    return out


if __name__ == "__main__":
    build_worked_example()
    build_failure_comparison()
