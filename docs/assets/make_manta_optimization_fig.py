#!/usr/bin/env python3
"""Generate the 3-way Articulated Manta Ray design-optimization comparison figure.

Parses actual AutoLISP (.lsp) toolpath coordinates emitted by `ajslice 1.8.3`
for three variants of an articulated manta ray under the 300 um AJ300 profile
(droplet 30 um, layer height 2 um, critical angle 40 deg, scan speed 0.25 mm/s):

  1. As Designed (unoptimized): 54 layers, 474 features, FAIL 7 (1 OVERHANG, 6 SUPPORT)
  2. Optimized — Separate Bodies (Jointed): 185 layers, 3,348 features, 0 FAIL,
     5/5 pin-and-loop mating links printed apart (min gap 130 um, min lean 43.0 deg)
  3. Optimized — Full Dense (Rigid): 185 layers, 1,170 features, 0 FAIL,
     5/5 links bridged into one rigid solid (IoU 0.92, min lean 40.9 deg)

Output:
  - docs/assets/manta_optimization_comparison.png
"""
from __future__ import annotations

import argparse
import math
import pathlib
import re
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np

# Tartnik Sputnik brand palette (matching make_worked_example_fig.py & make_workflow_and_gif.py)
BG = "#0F1115"
PANEL = "#151922"
PANEL_3D = (21 / 255.0, 25 / 255.0, 34 / 255.0, 1.0)
CRIMSON = "#C41230"
CRIMSON_SOFT = "#E63950"
SILVER = "#C0C5CE"
WHITE = "#FFFFFF"
GREEN = "#22C55E"
CYAN = "#38BDF8"
AMBER = "#F59E0B"
GRID_C = "#252B37"
MUTED = "#8B93A1"

K_RE = re.compile(r"^\s*;\s*k=(\d+)")
LAYER_RE = re.compile(r'"_s"\s+"([^"]+)"')
PT_RE = re.compile(r"\(cons 10 \(list\s+([-\d.]+)\s+([-\d.]+)(?:\s+([-\d.]+))?\)\)")
ARC_R_RE = re.compile(r"\(cons 40\s+([-\d.]+)\)")
CLOSED_RE = re.compile(r"\(cons 70\s+(\d+)\)")


@dataclass
class LspPlanData:
    layers: dict[int, list[tuple]]
    layer_height_mm: float = 0.002

    @property
    def max_k(self) -> int:
        return max(self.layers.keys()) if self.layers else 0

    @property
    def n_layers(self) -> int:
        return len(self.layers)


def parse_lsp(path: pathlib.Path) -> LspPlanData:
    """Parse LWPOLYLINE and Arc entities grouped by global layer index k."""
    text = path.read_text(encoding="utf-8")
    layers: dict[int, list[tuple]] = {}
    cur_k = -1
    cur_layer = ""
    in_poly = False
    poly_closed = False
    poly_pts: list[tuple[float, float]] = []

    def _flush() -> None:
        nonlocal in_poly, poly_pts
        if in_poly and poly_pts:
            layers.setdefault(cur_k, []).append(
                ("poly", cur_layer, (np.asarray(poly_pts, dtype=float), poly_closed))
            )
        in_poly = False
        poly_pts = []

    for line in text.splitlines():
        m = K_RE.match(line)
        if m:
            _flush()
            cur_k = int(m.group(1))
            continue
        m = LAYER_RE.search(line)
        if m:
            _flush()
            cur_layer = m.group(1)
            continue
        if cur_k < 0:
            continue
        if '"LWPOLYLINE"' in line:
            _flush()
            in_poly = True
            mc = CLOSED_RE.search(line)
            poly_closed = bool(int(mc.group(1))) if mc else False
            continue
        if in_poly:
            mc = CLOSED_RE.search(line)
            if mc:
                poly_closed = bool(int(mc.group(1)))
            mp = PT_RE.search(line)
            if mp:
                poly_pts.append((float(mp.group(1)), float(mp.group(2))))
            elif line.strip() == "))":
                _flush()
            continue
        if '"Arc"' in line:
            mp = PT_RE.search(line)
            mr = ARC_R_RE.search(line)
            if mp and mr:
                layers.setdefault(cur_k, []).append(
                    ("arc", cur_layer, (float(mp.group(1)), float(mp.group(2)), float(mr.group(1))))
                )

    _flush()
    return LspPlanData(layers=layers)


def _arc_circle_pts(x: float, y: float, r: float, n: int = 20) -> np.ndarray:
    th = np.linspace(0.0, 2.0 * math.pi, n)
    return np.column_stack([x + r * np.cos(th), y + r * np.sin(th)])


def _build_3d_segments(
    plan: LspPlanData,
    k_stride: int = 1,
    include_fill_base: bool = True,
) -> tuple[list[np.ndarray], list[float], list[np.ndarray], list[np.ndarray]]:
    """Collect 3D line segments (mm, with z in um) for outlines, paths, and arcs."""
    out_segs: list[np.ndarray] = []
    out_z_norm: list[float] = []
    path_segs: list[np.ndarray] = []
    arc_segs: list[np.ndarray] = []

    ks = sorted(plan.layers.keys())
    max_k = max(ks) if ks else 1
    sel_ks = set(ks[::k_stride]) | {ks[0], ks[-1]}

    for k in ks:
        z_um = k * (plan.layer_height_mm * 1000.0)
        z_norm = k / max(max_k, 1)
        is_sel = k in sel_ks
        for kind, lname, data in plan.layers[k]:
            if kind == "arc":
                x, y, r = data
                xy = _arc_circle_pts(x, y, r, n=18)
                seg = np.column_stack([xy[:, 0], xy[:, 1], np.full(len(xy), z_um)])
                arc_segs.append(seg)
            elif kind == "poly":
                pts, closed = data
                if len(pts) < 2:
                    continue
                if lname == "OUTLINE" and is_sel:
                    if closed:
                        pts = np.vstack([pts, pts[0:1]])
                    seg = np.column_stack([pts[:, 0], pts[:, 1], np.full(len(pts), z_um)])
                    out_segs.append(seg)
                    out_z_norm.append(z_norm)
                elif lname == "PATH" and is_sel:
                    seg = np.column_stack([pts[:, 0], pts[:, 1], np.full(len(pts), z_um)])
                    path_segs.append(seg)
                elif lname == "FILL" and include_fill_base and k == ks[0]:
                    seg = np.column_stack([pts[:, 0], pts[:, 1], np.full(len(pts), z_um)])
                    out_segs.append(seg)
                    out_z_norm.append(0.0)

    return out_segs, out_z_norm, path_segs, arc_segs


def _hex_to_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)])


def _height_colors(z_norms: list[float], low_hex: str, mid_hex: str, high_hex: str, alpha: float = 0.85) -> np.ndarray:
    c0, c1, c2 = _hex_to_rgb(low_hex), _hex_to_rgb(mid_hex), _hex_to_rgb(high_hex)
    out = np.zeros((len(z_norms), 4), dtype=float)
    for i, t in enumerate(z_norms):
        if t < 0.5:
            u = t * 2.0
            rgb = c0 * (1.0 - u) + c1 * u
        else:
            u = (t - 0.5) * 2.0
            rgb = c1 * (1.0 - u) + c2 * u
        out[i, :3] = rgb
        out[i, 3] = alpha * (0.45 + 0.55 * t)
    return out


def _plot_3d_panel(
    ax,
    plan: LspPlanData,
    title: str,
    badge_text: str,
    badge_color: str,
    subtitle: str,
    palette: tuple[str, str, str],
    xy_lim: float,
    z_lim_um: float,
    k_stride: int,
    lw_outline: float = 0.75,
) -> None:
    ax.set_facecolor(PANEL)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor(PANEL_3D)
        axis.pane.set_edgecolor(GRID_C)
        axis._axinfo["grid"]["color"] = (37 / 255.0, 43 / 255.0, 55 / 255.0, 0.55)
        axis._axinfo["grid"]["linewidth"] = 0.5

    out_segs, out_zn, path_segs, arc_segs = _build_3d_segments(plan, k_stride=k_stride, include_fill_base=True)

    if out_segs:
        cols = _height_colors(out_zn, *palette, alpha=0.88)
        lc = Line3DCollection(out_segs, colors=cols, linewidths=lw_outline)
        ax.add_collection3d(lc)
    if path_segs:
        lc_p = Line3DCollection(path_segs, colors=AMBER, linewidths=1.0, alpha=0.92)
        ax.add_collection3d(lc_p)
    if arc_segs:
        lc_a = Line3DCollection(arc_segs, colors=CRIMSON_SOFT, linewidths=1.1, alpha=0.95)
        ax.add_collection3d(lc_a)

    ax.set_xlim(-xy_lim, xy_lim)
    ax.set_ylim(-xy_lim, xy_lim)
    ax.set_zlim(0, z_lim_um)
    ax.set_box_aspect((1.0, 1.0, 0.38))
    ax.view_init(elev=30, azim=-122)

    ax.set_xlabel("X (mm)", color=SILVER, fontsize=8.0, labelpad=2)
    ax.set_ylabel("Y (mm)", color=SILVER, fontsize=8.0, labelpad=2)
    ax.set_zlabel("Z (µm)", color=SILVER, fontsize=8.0, labelpad=2)
    ax.tick_params(colors=SILVER, labelsize=7.0, pad=1)

    # Panel title & status badge in 2D axes-fraction coordinates
    ax.text2D(0.03, 0.965, title, transform=ax.transAxes, color=WHITE, fontsize=10.4, fontweight="bold", va="top")
    ax.text2D(0.03, 0.895, subtitle, transform=ax.transAxes, color=MUTED, fontsize=7.2, va="top")
    ax.text2D(
        0.97,
        0.96,
        badge_text,
        transform=ax.transAxes,
        color=WHITE,
        fontsize=7.6,
        fontweight="bold",
        va="top",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.30,rounding_size=0.25", facecolor=badge_color, edgecolor="none", alpha=0.95),
    )


def _plot_2d_slice(
    ax,
    plan: LspPlanData,
    k: int,
    title: str,
    caption: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    scalebar_um: int,
    ghost_k: int | None = None,
    highlight_box: tuple[float, float, float, float] | None = None,
) -> None:
    ax.set_facecolor(PANEL)
    ax.set_aspect("equal")
    ax.grid(color=GRID_C, linewidth=0.5, alpha=0.75)
    ax.tick_params(colors=SILVER, labelsize=7.5)
    for sp in ax.spines.values():
        sp.set_color(GRID_C)
        sp.set_linewidth(0.9)

    # Optional faint substrate footprint (e.g. k=2 base flange under k=35 joint plane)
    if ghost_k is not None and ghost_k in plan.layers:
        g_segs = []
        for kind, lname, data in plan.layers[ghost_k]:
            if kind == "poly" and lname == "OUTLINE":
                pts, closed = data
                if len(pts) >= 2:
                    if closed:
                        pts = np.vstack([pts, pts[0:1]])
                    g_segs.append(pts)
        if g_segs:
            ax.add_collection(
                LineCollection(g_segs, colors=SILVER, linewidths=0.6, linestyles="--", alpha=0.28, zorder=1)
            )

    segs_o, segs_f, segs_p = [], [], []
    arcs = []
    for kind, lname, data in plan.layers.get(k, []):
        if kind == "poly":
            pts, closed = data
            if len(pts) < 2:
                continue
            if closed:
                pts = np.vstack([pts, pts[0:1]])
            if lname == "OUTLINE":
                segs_o.append(pts)
            elif lname == "FILL":
                segs_f.append(pts)
            else:
                segs_p.append(pts)
        else:
            arcs.append(data)

    if segs_f:
        ax.add_collection(LineCollection(segs_f, colors=CYAN, linewidths=0.65, alpha=0.58, zorder=2))
    if segs_o:
        ax.add_collection(LineCollection(segs_o, colors=WHITE, linewidths=1.15, alpha=0.96, zorder=3))
    if segs_p:
        ax.add_collection(LineCollection(segs_p, colors=AMBER, linewidths=1.4, alpha=0.98, zorder=4))
    for x, y, r in arcs:
        ax.add_patch(Circle((x, y), r, fill=False, edgecolor=CRIMSON_SOFT, linewidth=1.65, zorder=5))

    if highlight_box is not None:
        bx0, by0, bx1, by1 = highlight_box
        ax.add_patch(
            Rectangle(
                (bx0, by0),
                bx1 - bx0,
                by1 - by0,
                fill=False,
                edgecolor=CRIMSON_SOFT,
                linewidth=1.3,
                linestyle="--",
                zorder=6,
            )
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("X (mm)", color=SILVER, fontsize=8.2, labelpad=3)
    ax.set_ylabel("Y (mm)", color=SILVER, fontsize=8.2, labelpad=3)
    ax.set_title(title, color=WHITE, fontsize=9.8, fontweight="bold", pad=6)

    # Bottom-left scale bar
    sb_mm = scalebar_um / 1000.0
    xspan = xlim[1] - xlim[0]
    yspan = ylim[1] - ylim[0]
    x0 = xlim[0] + xspan * 0.05
    y0 = ylim[0] + yspan * 0.065
    ax.plot([x0, x0 + sb_mm], [y0, y0], color=WHITE, linewidth=2.2, solid_capstyle="butt", zorder=7)
    ax.text(x0 + sb_mm / 2.0, y0 + yspan * 0.022, f"{scalebar_um} µm", color=WHITE, fontsize=7.6,
            fontweight="bold", ha="center", va="bottom", zorder=7)

    # Bottom-right concise metric caption
    ax.text(
        0.97,
        0.04,
        caption,
        transform=ax.transAxes,
        color=SILVER,
        fontsize=7.3,
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=BG, edgecolor=GRID_C, alpha=0.88),
        zorder=7,
    )


def _add_joint_inset(ax, plan: LspPlanData, box: tuple[float, float, float, float]) -> None:
    """Inset magnifying one pin-on-flange + mating loop hole in Separate Bodies."""
    bx0, by0, bx1, by1 = box
    axin = ax.inset_axes([0.025, 0.64, 0.35, 0.335])
    axin.set_facecolor(BG)
    axin.set_aspect("equal")
    for sp in axin.spines.values():
        sp.set_color(CRIMSON_SOFT)
        sp.set_linewidth(1.15)

    # k=2 base flange outline (dashed silver) so viewer sees the flange supporting the pin
    g_segs = []
    for kind, lname, data in plan.layers.get(2, []):
        if kind == "poly" and lname == "OUTLINE":
            pts, closed = data
            if len(pts) >= 2:
                if closed:
                    pts = np.vstack([pts, pts[0:1]])
                g_segs.append(pts)
    if g_segs:
        axin.add_collection(LineCollection(g_segs, colors=SILVER, linewidths=0.75, linestyles="--", alpha=0.45))

    # k=35 joint plane entities
    segs_o, segs_f = [], []
    arcs = []
    for kind, lname, data in plan.layers.get(35, []):
        if kind == "poly":
            pts, closed = data
            if len(pts) >= 2:
                if closed:
                    pts = np.vstack([pts, pts[0:1]])
                if lname == "OUTLINE":
                    segs_o.append(pts)
                elif lname == "FILL":
                    segs_f.append(pts)
        else:
            arcs.append(data)
    if segs_f:
        axin.add_collection(LineCollection(segs_f, colors=CYAN, linewidths=0.7, alpha=0.6))
    if segs_o:
        axin.add_collection(LineCollection(segs_o, colors=WHITE, linewidths=1.35, alpha=0.98))
    for x, y, r in arcs:
        axin.add_patch(Circle((x, y), r, fill=False, edgecolor=CRIMSON_SOFT, linewidth=1.85))

    axin.set_xlim(bx0, bx1)
    axin.set_ylim(by0, by1)
    axin.set_xticks([])
    axin.set_yticks([])

    # Clean internal banner & non-overlapping callouts
    axin.text(
        0.04,
        0.95,
        "Pin & Loop Detail",
        transform=axin.transAxes,
        color=CRIMSON_SOFT,
        fontsize=6.8,
        fontweight="bold",
        va="top",
        ha="left",
    )
    axin.annotate(
        "Loop hole",
        xy=(0.05, 0.27),
        xytext=(0.46, 0.13),
        color=WHITE,
        fontsize=6.2,
        fontweight="bold",
        ha="right",
        va="center",
        arrowprops=dict(arrowstyle="->", color=CYAN, lw=0.9),
    )
    axin.annotate(
        "Tail pin\n+ flange",
        xy=(0.105, 0.653),
        xytext=(-0.32, 0.63),
        color=WHITE,
        fontsize=6.2,
        fontweight="bold",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=CRIMSON_SOFT, lw=0.9),
    )


def build_figure(orig_path: pathlib.Path, sep_path: pathlib.Path, dense_path: pathlib.Path, out_path: pathlib.Path) -> None:
    plan_orig = parse_lsp(orig_path)
    plan_sep = parse_lsp(sep_path)
    plan_dense = parse_lsp(dense_path)

    fig = plt.figure(figsize=(15.6, 10.0), facecolor=BG)
    gs = fig.add_gridspec(
        2,
        3,
        height_ratios=[1.12, 1.0],
        left=0.045,
        right=0.985,
        top=0.895,
        bottom=0.085,
        wspace=0.16,
        hspace=0.18,
    )

    # Top title banner
    fig.text(
        0.045,
        0.962,
        "Tartnik Design Optimization: Articulated Manta Ray (Optomec AJ300 · 300 µm Nozzle)",
        color=WHITE,
        fontsize=14.0,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.045,
        0.928,
        "Real AutoLISP (.lsp) toolpath coordinates from ajslice 1.8.3  ·  30 µm droplet  ·  2 µm layer height [ASSUMED]  ·  40° critical angle  ·  3D Z axis scaled ~2.8× for clarity",
        color=SILVER,
        fontsize=8.8,
        va="top",
    )

    # ---- TOP ROW: 3D Toolpath Build-Up ----
    ax3d_a = fig.add_subplot(gs[0, 0], projection="3d")
    _plot_3d_panel(
        ax3d_a,
        plan_orig,
        title="A. As Designed",
        badge_text="FAIL 7 · 36 WARN",
        badge_color=CRIMSON,
        subtitle="0.90 × 0.84 × 0.11 mm · 54 layers · 474 features · 1.39% < 40°",
        palette=("#5B1A24", "#C41230", "#F59E0B"),
        xy_lim=0.48,
        z_lim_um=125.0,
        k_stride=1,
        lw_outline=0.80,
    )

    ax3d_b = fig.add_subplot(gs[0, 1], projection="3d")
    _plot_3d_panel(
        ax3d_b,
        plan_sep,
        title="B. Separate Bodies (Jointed)",
        badge_text="0 FAIL · 5/5 Pin Links",
        badge_color="#16A34A",
        subtitle="3.04 × 2.82 × 0.37 mm · 185 layers · 3,348 features · min gap 130 µm",
        palette=("#164E63", "#22C55E", "#E2E8F0"),
        xy_lim=1.78,
        z_lim_um=400.0,
        k_stride=3,
        lw_outline=0.65,
    )

    ax3d_c = fig.add_subplot(gs[0, 2], projection="3d")
    _plot_3d_panel(
        ax3d_c,
        plan_dense,
        title="C. Full Dense (Rigid)",
        badge_text="0 FAIL · IoU 0.92",
        badge_color="#0284C7",
        subtitle="3.04 × 2.82 × 0.37 mm · 185 layers · 1,170 features · 5/5 links bridged",
        palette=("#1E3A5F", "#38BDF8", "#F8FAFC"),
        xy_lim=1.78,
        z_lim_um=400.0,
        k_stride=3,
        lw_outline=0.68,
    )

    # ---- BOTTOM ROW: Representative 2D XY Toolpath Slices ----
    ax2d_d = fig.add_subplot(gs[1, 0])
    _plot_2d_slice(
        ax2d_d,
        plan_orig,
        k=2,
        title="D. As Designed — Base Plane (k = 2, z = 4 µm)",
        caption="Wingtips collapse to Arc drops;\ntail/fins widen to single PATH traces",
        xlim=(-0.50, 0.50),
        ylim=(-0.58, 0.46),
        scalebar_um=200,
    )

    ax2d_e = fig.add_subplot(gs[1, 1])
    joint_box = (-0.36, 0.04, 0.50, 0.96)
    _plot_2d_slice(
        ax2d_e,
        plan_sep,
        k=35,
        title="E. Separate Bodies — Joint Plane (k = 35, z = 70 µm)",
        caption="6 bodies printed apart (≥130 µm gap)\n5 mating pin (69 µm) + loop pairs",
        xlim=(-1.72, 1.72),
        ylim=(-1.88, 1.82),
        scalebar_um=500,
        ghost_k=2,
        highlight_box=joint_box,
    )
    _add_joint_inset(ax2d_e, plan_sep, joint_box)

    ax2d_f = fig.add_subplot(gs[1, 2])
    _plot_2d_slice(
        ax2d_f,
        plan_dense,
        k=35,
        title="F. Full Dense Rigid — Matching Plane (k = 35, z = 70 µm)",
        caption="All 5 links bridged into one solid\nmin lean 40.9° · 0 FAIL layers",
        xlim=(-1.72, 1.72),
        ylim=(-1.88, 1.82),
        scalebar_um=500,
    )

    # ---- FOOTER LEGEND BAR ----
    legend_handles = [
        Line2D([0], [0], color=WHITE, lw=1.6, label="OUTLINE (perimeter)"),
        Line2D([0], [0], color=CYAN, lw=1.3, label="FILL (infill hatch)"),
        Line2D([0], [0], color=AMBER, lw=1.6, label="PATH (widened thin trace)"),
        Line2D([0], [0], color=CRIMSON_SOFT, lw=1.8, marker="o", markersize=4.5, markerfacecolor="none", label="Arc (pillar / hinge pin)"),
        Line2D([0], [0], color=SILVER, lw=1.0, ls="--", alpha=0.55, label="k = 2 base flange footprint (Panel E)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.015),
        ncol=5,
        frameon=True,
        facecolor=PANEL,
        edgecolor=GRID_C,
        labelcolor=SILVER,
        fontsize=8.2,
        columnspacing=1.5,
        handlelength=2.2,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=240, facecolor=BG)
    plt.close(fig)
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orig", type=pathlib.Path, required=True, help="Path to articulated_manta_as_designed.lsp")
    parser.add_argument("--separate", type=pathlib.Path, required=True, help="Path to Articulated_manta_Seperate_Bodies.lsp")
    parser.add_argument("--dense", type=pathlib.Path, required=True, help="Path to articulated_manta_Full_Dense.lsp")
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent / "manta_optimization_comparison.png",
        help="Output PNG path",
    )
    args = parser.parse_args()
    build_figure(args.orig, args.separate, args.dense, args.out)


if __name__ == "__main__":
    main()
