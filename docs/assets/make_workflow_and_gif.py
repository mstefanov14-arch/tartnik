#!/usr/bin/env python3
"""Generate the Tartnik workflow overview PNG and animated build-up GIF.

All geometry is program-generated in memory via `ajslice.lattice.lattice`
(pillar-strut hexagonal micro-lattice) and verified through `check_lattice`
and `emit_lisp`; no external meshes or measured lab data are used.

Outputs:
  - docs/assets/tartnik_workflow_overview.png
  - docs/assets/watch_it_print_demo.gif
"""
from __future__ import annotations

import io
import math
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Polygon as MplPolygon, Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ajslice.lattice import lattice as build_lattice
from ajslice.lisp import emit_lisp
from ajslice.model import ProcessProfile, Severity, printed_arc_radius_for

OUT_DIR = Path(__file__).resolve().parent

# Palette matching docs/assets/make_worked_example_fig.py (color-blind-safe accents)
BG = "#0F1115"
PANEL = "#151922"
CRIMSON = "#C41230"
SILVER = "#C0C5CE"
WHITE = "#FFFFFF"
GREEN = "#22C55E"
CYAN = "#38BDF8"
AMBER = "#F59E0B"
GRID_C = "#252B37"
MUTED = "#8B93A1"


def build_demo_plan():
    """Build and verify a program-made pillar-strut hex micro-lattice via ajslice."""
    prof = ProcessProfile.from_nozzle(
        300,
        droplet_um=30.0,
        layer_height_um=2.0,
        critical_angle_deg=40.0,
    )
    plan = build_lattice(
        "pillar_strut",
        prof,
        cell_um=260.0,
        nx=2,
        ny=2,
        nz=2,
        cell_shape="hex",
        cell="x",
        strut_angle_deg=52.0,
        name="MicroLattice_Hex_2x2x2",
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        emit_res = emit_lisp(plan, tmpdir)
        lisp_lines = len(emit_res.text.splitlines())
        lisp_features = emit_res.predicted_features
        lisp_arcs = emit_res.n_arcs

    fail_n = sum(1 for f in plan.flags if f.severity == Severity.FAIL)
    warn_n = sum(1 for f in plan.flags if f.severity == Severity.WARN)
    info_n = sum(1 for f in plan.flags if f.severity == Severity.INFO)

    stats = {
        "n_layers": plan.n_layers,
        "height_um": float(plan.lattice_info["height_um"]),
        "n_columns": len(plan.columns),
        "n_pillars": int(plan.lattice_info["counts"]["pillars"]),
        "n_struts": int(plan.lattice_info["counts"]["struts"]),
        "predicted_features": int(plan.predicted_features()),
        "lisp_features": int(lisp_features),
        "lisp_lines": int(lisp_lines),
        "cell_um": float(plan.lattice_info["cell_um"]),
        "footprint_um": (
            float(plan.lattice_info["footprint_mm"][0]) * 1000.0,
            float(plan.lattice_info["footprint_mm"][1]) * 1000.0,
        ),
        "strut_angle_deg": float(plan.lattice_info["strut_angle_built_deg"][0]),
        "step_per_layer_um": float(plan.lattice_info["step_per_layer_um"]),
        "max_dx_um": float(prof.max_dx_mm() * 1000.0),
        "critical_angle_deg": float(prof.critical_angle_deg),
        "layer_height_um": float(prof.layer_height_um),
        "droplet_um": float(prof.droplet_um),
        "arc_r_um": float(prof.arc_r_mm * 1000.0),
        "printed_r_um": float(printed_arc_radius_for(prof, prof.arc_r_mm) * 1000.0),
        "fail_n": fail_n,
        "warn_n": warn_n,
        "info_n": info_n,
        "tiers_layers": list(plan.lattice_info["tiers_layers"]),
    }
    assert stats["predicted_features"] == stats["lisp_features"]
    assert fail_n == 0 and warn_n == 0
    return prof, plan, stats


def _style_2d_axis(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=WHITE, fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel, color=SILVER, fontsize=8.8, labelpad=4)
    ax.set_ylabel(ylabel, color=SILVER, fontsize=8.8, labelpad=4)
    ax.grid(color=GRID_C, linewidth=0.6, alpha=0.9)
    ax.tick_params(colors=SILVER, labelsize=8.0)
    for sp in ax.spines.values():
        sp.set_color(GRID_C)
        sp.set_linewidth(0.9)


def _split_columns(plan):
    pillars = [c for c in plan.columns if c.id.startswith("POST")]
    struts = [c for c in plan.columns if not c.id.startswith("POST")]
    return pillars, struts


def build_overview_png(prof: ProcessProfile, plan, stats: dict) -> Path:
    """Render the 3-panel workflow overview PNG (~1500x520 px)."""
    pillars, struts = _split_columns(plan)
    z_step = stats["layer_height_um"]
    r_print_um = stats["printed_r_um"]

    # 12.5 x 4.333 in @ 120 dpi = 1500 x 520 px exact
    fig = plt.figure(figsize=(12.5, 4.333), dpi=120, facecolor=BG)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.15], wspace=0.26)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.79, bottom=0.14)

    fig.text(
        0.5,
        0.945,
        "Tartnik Deterministic Pipeline: Parametric Micro-Lattice → Checked .lsp Toolpath",
        ha="center",
        va="center",
        color=WHITE,
        fontsize=12.5,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.885,
        (
            f"300 µm nozzle · {stats['droplet_um']:.0f} µm droplet · "
            f"{stats['layer_height_um']:.1f} µm/layer · Hex X-Cell 2×2×2 "
            f"({stats['footprint_um'][0]:.0f} × {stats['footprint_um'][1]:.0f} × {stats['height_um']:.0f} µm)"
        ),
        ha="center",
        va="center",
        color=SILVER,
        fontsize=9.0,
    )

    # ------------------------------------------------------------------ #
    # Panel 1: Parametric Micro-Lattice Input (XY µm)
    # ------------------------------------------------------------------ #
    ax0 = fig.add_subplot(gs[0])
    _style_2d_axis(ax0, "1. Parametric Micro-Lattice Input", "X (µm)", "Y (µm)")

    fp = plan.lattice_info.get("footprint")
    if fp is not None and not fp.is_empty:
        fx, fy = fp.exterior.xy
        ax0.plot(
            np.asarray(fx) * 1000.0,
            np.asarray(fy) * 1000.0,
            color=MUTED,
            linestyle="--",
            linewidth=1.0,
            alpha=0.85,
            label="Envelope",
        )

    for col in struts:
        xs = np.array([c[1] for c in col.centers]) * 1000.0
        ys = np.array([c[2] for c in col.centers]) * 1000.0
        ax0.plot(xs, ys, color=CYAN, linewidth=1.35, alpha=0.82, zorder=2)

    for col in pillars:
        x0, y0 = col.base_xy[0] * 1000.0, col.base_xy[1] * 1000.0
        circ = Circle((x0, y0), radius=r_print_um, facecolor=CRIMSON, edgecolor=WHITE, linewidth=0.9, alpha=0.95, zorder=4)
        ax0.add_patch(circ)

    ax0.set_aspect("equal")
    ax0.set_xlim(-430, 430)
    ax0.set_ylim(-350, 390)

    # Clean non-overlapping parameter readout in top headroom
    ax0.text(
        0.03,
        0.96,
        f"a = {stats['cell_um']:.0f} µm · {stats['n_pillars']} pillars · {stats['n_struts']} struts",
        transform=ax0.transAxes,
        ha="left",
        va="top",
        color=WHITE,
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=GRID_C, linewidth=0.8),
    )
    leg1 = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CRIMSON, markeredgecolor=WHITE, markersize=6, label="Pillar node"),
        Line2D([0], [0], color=CYAN, linewidth=1.6, label="X-strut"),
    ]
    ax0.legend(handles=leg1, loc="lower right", facecolor=BG, edgecolor=GRID_C, labelcolor=SILVER, fontsize=7.6, framealpha=0.92)

    # ------------------------------------------------------------------ #
    # Panel 2: Per-Layer Printability Check (XZ µm + critical angle)
    # ------------------------------------------------------------------ #
    ax1 = fig.add_subplot(gs[1])
    _style_2d_axis(ax1, "2. Per-Layer Printability Check", "X (µm)", "Build height Z (µm)")

    for col in pillars:
        ks = np.array([c[0] for c in col.centers])
        xs = np.array([c[1] for c in col.centers]) * 1000.0
        zs = (ks + 0.5) * z_step
        ax1.plot(xs, zs, color=SILVER, linewidth=1.4, alpha=0.45, zorder=2)

    for col in struts:
        ks = np.array([c[0] for c in col.centers])
        xs = np.array([c[1] for c in col.centers]) * 1000.0
        zs = (ks + 0.5) * z_step
        ax1.plot(xs, zs, color=GREEN, linewidth=1.15, alpha=0.72, zorder=3)

    # Overlay critical angle reference cone from leftmost tier-0 post
    anchor_x = min(c.base_xy[0] for c in pillars) * 1000.0
    z_cone = 250.0
    dx_crit = z_cone / math.tan(math.radians(stats["critical_angle_deg"]))
    ax1.plot(
        [anchor_x, anchor_x + dx_crit],
        [0.0, z_cone],
        linestyle="--",
        color=AMBER,
        linewidth=1.5,
        zorder=5,
        label=f"{stats['critical_angle_deg']:.0f}° limit",
    )

    ax1.set_xlim(-430, 430)
    ax1.set_ylim(0, 860)

    # PASS badge in dedicated top headroom above 670 µm
    ax1.text(
        0.03,
        0.96,
        f"PASS · {stats['fail_n']} FAIL · {stats['warn_n']} WARN",
        transform=ax1.transAxes,
        ha="left",
        va="top",
        color=GREEN,
        fontsize=8.3,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#0D2818", edgecolor=GREEN, linewidth=1.0),
    )
    ax1.text(
        0.97,
        0.96,
        f"Strut {stats['strut_angle_deg']:.1f}° ≥ {stats['critical_angle_deg']:.0f}°\n"
        f"Step {stats['step_per_layer_um']:.2f} ≤ {stats['max_dx_um']:.2f} µm",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        color=SILVER,
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=BG, edgecolor=GRID_C, linewidth=0.8),
    )
    ax1.legend(loc="lower right", facecolor=BG, edgecolor=GRID_C, labelcolor=AMBER, fontsize=7.6, framealpha=0.92)

    # ------------------------------------------------------------------ #
    # Panel 3: Predicted .lsp Toolpath & 3D Bead Build-Up
    # ------------------------------------------------------------------ #
    ax2 = fig.add_subplot(gs[2], projection="3d", facecolor=PANEL)
    ax2.set_facecolor(PANEL)
    for pane in (ax2.xaxis.pane, ax2.yaxis.pane, ax2.zaxis.pane):
        pane.fill = True
        pane.set_facecolor(PANEL)
        pane.set_edgecolor(GRID_C)

    # Plot pillars and two-tier struts in 3D µm coordinates
    for col in pillars:
        ks = np.array([c[0] for c in col.centers])
        xs = np.array([c[1] for c in col.centers]) * 1000.0
        ys = np.array([c[2] for c in col.centers]) * 1000.0
        zs = (ks + 0.5) * z_step
        ax2.plot(xs, ys, zs, color=SILVER, linewidth=1.2, alpha=0.55)

    mid_k = stats["tiers_layers"][0]
    for col in struts:
        ks = np.array([c[0] for c in col.centers])
        xs = np.array([c[1] for c in col.centers]) * 1000.0
        ys = np.array([c[2] for c in col.centers]) * 1000.0
        zs = (ks + 0.5) * z_step
        is_top_tier = ks[0] >= mid_k
        c = CYAN if is_top_tier else GREEN
        ax2.plot(xs, ys, zs, color=c, linewidth=1.05, alpha=0.88)

    # Highlight top-layer deposited Arc drops
    top_k = stats["n_layers"] - 1
    top_pts = []
    for col in plan.columns:
        xy = col.center_at(top_k)
        if xy is not None:
            top_pts.append((xy[0] * 1000.0, xy[1] * 1000.0, (top_k + 0.5) * z_step))
    if top_pts:
        tp = np.array(top_pts)
        ax2.scatter(tp[:, 0], tp[:, 1], tp[:, 2], color=CRIMSON, edgecolors=WHITE, s=22, linewidths=0.6, zorder=10)

    ax2.set_title("3. Predicted .lsp Toolpath & 3D Build-Up", color=WHITE, fontsize=10.5, fontweight="bold", pad=6)
    ax2.set_xlabel("X (µm)", color=SILVER, fontsize=8.0, labelpad=3)
    ax2.set_ylabel("Y (µm)", color=SILVER, fontsize=8.0, labelpad=3)
    ax2.set_zlabel("Z (µm)", color=SILVER, fontsize=8.0, labelpad=2)
    ax2.set_xlim(-380, 380)
    ax2.set_ylim(-300, 300)
    ax2.set_zlim(0, 720)
    ax2.set_xticks([-300, -150, 0, 150, 300])
    ax2.set_yticks([-200, 0, 200])
    ax2.tick_params(colors=SILVER, labelsize=7.0, pad=1)
    ax2.view_init(elev=24, azim=-52)

    # Clean 2D overlay text on ax2 (top-left) for exact BuildPlan / .lsp stats
    ax2.text2D(
        0.02,
        0.96,
        (
            f"Z = {stats['height_um']:.0f} µm ({stats['n_layers']} layers)\n"
            f"PRG: {stats['predicted_features']:,} features · ArcR {stats['arc_r_um']:.0f} µm"
        ),
        transform=ax2.transAxes,
        ha="left",
        va="top",
        color=WHITE,
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=CRIMSON, linewidth=0.9),
    )

    out_path = OUT_DIR / "tartnik_workflow_overview.png"
    fig.savefig(out_path, dpi=120, facecolor=BG)
    plt.close(fig)
    return out_path


def build_animated_gif(prof: ProcessProfile, plan, stats: dict) -> Path:
    """Render smooth layer-by-layer cumulative build-up GIF (< 8s, < 2 MB)."""
    pillars, struts = _split_columns(plan)
    n_layers = stats["n_layers"]
    z_step = stats["layer_height_um"]
    r_print_um = stats["printed_r_um"]
    total_features = stats["predicted_features"]

    # 22 progressive build frames + 4 hold frames at completion = 26 frames (~4.9s)
    build_ks = np.linspace(15, n_layers - 1, 22, dtype=int).tolist()
    build_ks[-1] = n_layers - 1
    frame_specs = [(k, 160) for k in build_ks] + [(n_layers - 1, 350)] * 4

    # Precompute column arrays in um for fast slicing
    col_arrays = []
    for col in plan.columns:
        ks = np.array([c[0] for c in col.centers], dtype=int)
        xs = np.array([c[1] for c in col.centers], dtype=float) * 1000.0
        ys = np.array([c[2] for c in col.centers], dtype=float) * 1000.0
        zs = (ks + 0.5) * z_step
        is_post = col.id.startswith("POST")
        col_arrays.append((is_post, ks, xs, ys, zs))

    fp = plan.lattice_info.get("footprint")
    fp_xy = None
    if fp is not None and not fp.is_empty:
        fx, fy = fp.exterior.xy
        fp_xy = (np.asarray(fx) * 1000.0, np.asarray(fy) * 1000.0)

    mid_k = stats["tiers_layers"][0]
    frames: list[Image.Image] = []
    durations: list[int] = []

    for f_idx, (k_curr, dur_ms) in enumerate(frame_specs):
        fig = plt.figure(figsize=(9.0, 4.9), dpi=100, facecolor=BG)
        gs = fig.add_gridspec(2, 2, width_ratios=[1.65, 1.0], height_ratios=[1.12, 0.88], wspace=0.18, hspace=0.34)
        fig.subplots_adjust(left=0.04, right=0.97, top=0.79, bottom=0.08)

        z_curr = (k_curr + 1) * z_step
        cum_features = plan.predicted_features(k_start=0, k_end=k_curr + 1)
        pct = 100.0 * (k_curr + 1) / n_layers

        fig.text(
            0.04,
            0.94,
            "Tartnik Watch-It-Print: Layer-by-Layer Bead Build-Up",
            ha="left",
            va="center",
            color=WHITE,
            fontsize=12.0,
            fontweight="bold",
        )
        fig.text(
            0.04,
            0.885,
            f"Hex X-Cell Micro-Lattice · 300 µm nozzle · {stats['droplet_um']:.0f} µm droplet · {z_step:.1f} µm/layer",
            ha="left",
            va="center",
            color=SILVER,
            fontsize=8.6,
        )
        # Top-right PASS badge
        fig.text(
            0.97,
            0.915,
            f"PASS · {stats['fail_n']} FAIL · {stats['warn_n']} WARN",
            ha="right",
            va="center",
            color=GREEN,
            fontsize=8.8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#0D2818", edgecolor=GREEN, linewidth=1.0),
        )

        # Left: 3D cumulative build-up
        ax3 = fig.add_subplot(gs[:, 0], projection="3d", facecolor=PANEL)
        ax3.set_facecolor(PANEL)
        for pane in (ax3.xaxis.pane, ax3.yaxis.pane, ax3.zaxis.pane):
            pane.fill = True
            pane.set_facecolor(PANEL)
            pane.set_edgecolor(GRID_C)

        # Ghost outline at z=0
        if fp_xy is not None:
            ax3.plot(fp_xy[0], fp_xy[1], np.zeros_like(fp_xy[0]), color=GRID_C, linewidth=1.0, linestyle="--")

        active_pts = []
        front_lo = max(0, k_curr - 10)
        for is_post, ks, xs, ys, zs in col_arrays:
            m = ks <= k_curr
            if not np.any(m):
                continue
            ks_m, xs_m, ys_m, zs_m = ks[m], xs[m], ys[m], zs[m]
            if is_post:
                ax3.plot(xs_m, ys_m, zs_m, color=SILVER, linewidth=1.25, alpha=0.55)
            else:
                tier_c = CYAN if ks_m[0] >= mid_k else GREEN
                ax3.plot(xs_m, ys_m, zs_m, color=tier_c, linewidth=1.15, alpha=0.85)

            # Highlight active deposition front
            mf = ks_m >= front_lo
            if np.any(mf) and ks_m[-1] == k_curr:
                ax3.plot(xs_m[mf], ys_m[mf], zs_m[mf], color=CRIMSON, linewidth=2.0, alpha=0.95)
                active_pts.append((xs_m[-1], ys_m[-1], zs_m[-1]))

        if active_pts:
            ap = np.array(active_pts)
            ax3.scatter(ap[:, 0], ap[:, 1], ap[:, 2], color=CRIMSON, edgecolors=WHITE, s=26, linewidths=0.65, zorder=12)

        ax3.set_xlim(-380, 380)
        ax3.set_ylim(-300, 300)
        ax3.set_zlim(0, 700)
        ax3.set_xticks([-300, -150, 0, 150, 300])
        ax3.set_yticks([-200, 0, 200])
        ax3.set_xlabel("X (µm)", color=SILVER, fontsize=8.0, labelpad=4)
        ax3.set_ylabel("Y (µm)", color=SILVER, fontsize=8.0, labelpad=4)
        ax3.set_zlabel("Z (µm)", color=SILVER, fontsize=8.0, labelpad=2)
        ax3.tick_params(colors=SILVER, labelsize=7.2, pad=1)
        ax3.view_init(elev=24, azim=-52)
        ax3.set_title(f"3D Cumulative Build (Z = {z_curr:.0f} µm)", color=WHITE, fontsize=9.8, fontweight="bold", pad=6)

        # Top-Right: Current Layer XY Cross-Section
        ax_xy = fig.add_subplot(gs[0, 1])
        _style_2d_axis(ax_xy, f"Active Layer {k_curr + 1} Toolpath (XY)", "X (µm)", "Y (µm)")
        if fp_xy is not None:
            ax_xy.plot(fp_xy[0], fp_xy[1], color=GRID_C, linewidth=0.9, linestyle="--")
        for col in plan.columns:
            xy = col.center_at(k_curr)
            if xy is not None:
                is_post = col.id.startswith("POST")
                fc = WHITE if is_post else CRIMSON
                ec = CYAN if is_post else WHITE
                circ = Circle((xy[0] * 1000.0, xy[1] * 1000.0), radius=r_print_um, facecolor=fc, edgecolor=ec, linewidth=0.7, alpha=0.9)
                ax_xy.add_patch(circ)
        ax_xy.set_aspect("equal")
        ax_xy.set_xlim(-420, 420)
        ax_xy.set_ylim(-320, 320)

        # Bottom-Right: Telemetry HUD Card
        ax_hud = fig.add_subplot(gs[1, 1], facecolor=PANEL)
        ax_hud.set_xlim(0, 1)
        ax_hud.set_ylim(0, 1)
        ax_hud.axis("off")
        card = FancyBboxPatch(
            (0.02, 0.04),
            0.96,
            0.92,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            facecolor=PANEL,
            edgecolor=GRID_C,
            linewidth=1.1,
        )
        ax_hud.add_patch(card)

        ax_hud.text(0.08, 0.80, f"Layer:   {k_curr + 1:3d} / {n_layers}", color=WHITE, fontsize=9.8, fontweight="bold", family="monospace")
        ax_hud.text(0.08, 0.60, f"Height:  {z_curr:5.1f} / {stats['height_um']:.1f} µm", color=CYAN, fontsize=9.4, fontweight="bold", family="monospace")
        ax_hud.text(0.08, 0.40, f"PRG:     {cum_features:,} / {total_features:,}", color=SILVER, fontsize=9.0, family="monospace")

        # Progress bar
        bar_bg = Rectangle((0.08, 0.16), 0.84, 0.12, facecolor=BG, edgecolor=GRID_C, linewidth=0.8)
        bar_fg = Rectangle((0.08, 0.16), 0.84 * (pct / 100.0), 0.12, facecolor=GREEN, edgecolor="none")
        ax_hud.add_patch(bar_bg)
        ax_hud.add_patch(bar_fg)
        ax_hud.text(0.92, 0.80, f"{pct:4.0f}%", ha="right", color=GREEN, fontsize=9.5, fontweight="bold", family="monospace")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, facecolor=BG)
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf).convert("RGB").quantize(colors=128, method=Image.Quantize.MEDIANCUT)
        frames.append(img)
        durations.append(dur_ms)

    out_gif = OUT_DIR / "watch_it_print_demo.gif"
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return out_gif


def main() -> None:
    prof, plan, stats = build_demo_plan()
    png_path = build_overview_png(prof, plan, stats)
    gif_path = build_animated_gif(prof, plan, stats)

    print("=== ajslice BuildPlan Metrics ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"PNG: {png_path} ({png_path.stat().st_size:,} bytes)")
    print(f"GIF: {gif_path} ({gif_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
