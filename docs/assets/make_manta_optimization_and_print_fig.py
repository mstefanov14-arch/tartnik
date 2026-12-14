#!/usr/bin/env python3
"""Generate the unified Tartnik Articulated Manta Ray Design-to-Print figure.

Layout (3-top + 2-bottom, unified Sputnik dark theme):
  Top row — 3D AutoLISP (.lsp) toolpath stacks from `ajslice 1.8.3` (all oriented
  tail-left -> head-right to match the physical Keyence micrographs below):
    A. Original (As Designed): 54 layers, 474 features, FAIL 7 (1.39% overhang < 40 deg)
    B. Optimized — Split Bodies (Jointed): 185 layers, 3,348 features, 0 FAIL,
       5/5 pin-and-loop mating links printed apart (min gap 130 um)
    C. Optimized — Full Dense (Solid): 185 layers, 1,170 features, 0 FAIL,
       5/5 links bridged into one rigid solid (IoU 0.92)

  Bottom row — Physical Optomec AJ300 silver print characterized by Keyence VR
  optical microscopy & profilometry (`VR-20261118`, 7.563 x 5.670 mm full FOV):
    D. Physical Silver Printed Manta — Keyence VR Optical Micrograph (calibrated 500 um bar)
    E. Physical Silver Printed Manta — Keyence VR Optical Heightmap (-0.06 to +0.19 mm)

Output:
  - docs/assets/manta_optimization_and_print.png
"""
from __future__ import annotations

import argparse
import math
import pathlib
import re
import zipfile
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
from PIL import Image

# Tartnik Sputnik brand palette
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

# Verified Keyence VR scan FOV from VR-20261118 (7.563 mm x 5.670 mm over 1024 x 768 px)
KEYENCE_FOV_X_MM = 7.563
KEYENCE_FOV_Y_MM = 5.670

K_RE = re.compile(r"^\s*;\s*k=(\d+)")
LAYER_RE = re.compile(r'"_s"\s+"([^"]+)"')
PT_RE = re.compile(r"\(cons 10 \(list\s+([-\d.]+)\s+([-\d.]+)(?:\s+([-\d.]+))?\)\)")
ARC_R_RE = re.compile(r"\(cons 40\s+([-\d.]+)\)")
CLOSED_RE = re.compile(r"\(cons 70\s+(\d+)\)")


@dataclass
class LspPlanData:
    layers: dict[int, list[tuple]]
    layer_height_mm: float = 0.002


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


def _arc_circle_pts(x: float, y: float, r: float, n: int = 18) -> np.ndarray:
    th = np.linspace(0.0, 2.0 * math.pi, n)
    return np.column_stack([x + r * np.cos(th), y + r * np.sin(th)])


def _build_3d_segments_oriented(
    plan: LspPlanData,
    k_stride: int = 1,
) -> tuple[list[np.ndarray], list[float], list[np.ndarray], list[np.ndarray]]:
    """Collect 3D toolpath segments rotated tail-left (-X) -> head-right (+X) to match Keyence."""
    out_segs: list[np.ndarray] = []
    out_z_norm: list[float] = []
    path_segs: list[np.ndarray] = []
    arc_segs: list[np.ndarray] = []

    ks = sorted(plan.layers.keys())
    max_k = max(ks) if ks else 1
    sel_ks = set(ks[::k_stride]) | {ks[0], ks[-1]}

    def _to_oriented_3d(xy: np.ndarray, z_um: float) -> np.ndarray:
        # Rotate -90 deg in XY: tail (+Y) -> left (-X), head (-Y) -> right (+X)
        return np.column_stack([-xy[:, 1], xy[:, 0], np.full(len(xy), z_um)])

    for k in ks:
        z_um = k * (plan.layer_height_mm * 1000.0)
        z_norm = k / max(max_k, 1)
        is_sel = k in sel_ks
        for kind, lname, data in plan.layers[k]:
            if kind == "arc":
                x, y, r = data
                arc_segs.append(_to_oriented_3d(_arc_circle_pts(x, y, r, n=18), z_um))
            elif kind == "poly":
                pts, closed = data
                if len(pts) < 2:
                    continue
                if lname == "OUTLINE" and is_sel:
                    if closed:
                        pts = np.vstack([pts, pts[0:1]])
                    out_segs.append(_to_oriented_3d(pts, z_um))
                    out_z_norm.append(z_norm)
                elif lname == "PATH" and is_sel:
                    path_segs.append(_to_oriented_3d(pts, z_um))
                elif lname == "FILL" and k == ks[0]:
                    out_segs.append(_to_oriented_3d(pts, z_um))
                    out_z_norm.append(0.0)

    return out_segs, out_z_norm, path_segs, arc_segs


def _hex_to_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)])


def _height_colors(z_norms: list[float], low_hex: str, mid_hex: str, high_hex: str, alpha: float = 0.88) -> np.ndarray:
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
    lw_outline: float = 0.72,
) -> None:
    ax.set_facecolor(PANEL)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor(PANEL_3D)
        axis.pane.set_edgecolor(GRID_C)
        axis._axinfo["grid"]["color"] = (37 / 255.0, 43 / 255.0, 55 / 255.0, 0.55)
        axis._axinfo["grid"]["linewidth"] = 0.5

    out_segs, out_zn, path_segs, arc_segs = _build_3d_segments_oriented(plan, k_stride=k_stride)

    if out_segs:
        cols = _height_colors(out_zn, *palette, alpha=0.88)
        ax.add_collection3d(Line3DCollection(out_segs, colors=cols, linewidths=lw_outline))
    if path_segs:
        ax.add_collection3d(Line3DCollection(path_segs, colors=AMBER, linewidths=1.0, alpha=0.92))
    if arc_segs:
        ax.add_collection3d(Line3DCollection(arc_segs, colors=CRIMSON_SOFT, linewidths=1.1, alpha=0.95))

    ax.set_xlim(-xy_lim, xy_lim)
    ax.set_ylim(-xy_lim, xy_lim)
    ax.set_zlim(0, z_lim_um)
    ax.set_box_aspect((1.0, 1.0, 0.36))
    ax.view_init(elev=30, azim=-72)

    ax.set_xlabel("Length (mm)", color=SILVER, fontsize=7.8, labelpad=2)
    ax.set_ylabel("Wingspan (mm)", color=SILVER, fontsize=7.8, labelpad=2)
    ax.set_zlabel("Z (µm)", color=SILVER, fontsize=7.8, labelpad=2)
    ax.tick_params(colors=SILVER, labelsize=6.9, pad=1)

    ax.text2D(0.03, 0.965, title, transform=ax.transAxes, color=WHITE, fontsize=10.3, fontweight="bold", va="top")
    ax.text2D(0.03, 0.895, subtitle, transform=ax.transAxes, color=MUTED, fontsize=7.2, va="top")
    ax.text2D(
        0.97,
        0.96,
        badge_text,
        transform=ax.transAxes,
        color=WHITE,
        fontsize=7.4,
        fontweight="bold",
        va="top",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.25", facecolor=badge_color, edgecolor="none", alpha=0.95),
    )


def _load_keyence_assets(tif_path: pathlib.Path, xlsx_path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tif_rgb = np.asarray(Image.open(tif_path).convert("RGB"))
    with zipfile.ZipFile(xlsx_path) as zf:
        with zf.open("xl/media/image1.png") as f1:
            opt_rgb = np.asarray(Image.open(f1).convert("RGB"))
        with zf.open("xl/media/image2.png") as f2:
            hmap_rgb = np.asarray(Image.open(f2).convert("RGB"))
    return tif_rgb, opt_rgb, hmap_rgb


def _plot_keyence_panel(
    ax,
    img_rgb: np.ndarray,
    title: str,
    subtitle: str,
    badge_text: str,
    badge_color: str,
    caption: str,
    crop_box: tuple[int, int, int, int],
    cbar_strip: np.ndarray | None = None,
) -> None:
    """Plot cropped top-down Keyence image with calibrated mm axes and 500 um scale bar."""
    x0, y0, x1, y1 = crop_box
    crop = img_rgb[y0:y1, x0:x1, :]
    h_full, w_full, _ = img_rgb.shape
    px_x_mm = KEYENCE_FOV_X_MM / w_full
    px_y_mm = KEYENCE_FOV_Y_MM / h_full

    crop_w_mm = (x1 - x0) * px_x_mm
    crop_h_mm = (y1 - y0) * px_y_mm

    ax.set_facecolor(PANEL)
    ax.imshow(crop, extent=[0.0, crop_w_mm, 0.0, crop_h_mm], origin="upper", interpolation="nearest")
    ax.set_aspect("equal")
    ax.set_xlabel("X (mm)", color=SILVER, fontsize=8.2, labelpad=3)
    ax.set_ylabel("Y (mm)", color=SILVER, fontsize=8.2, labelpad=3)
    ax.tick_params(colors=SILVER, labelsize=7.4)
    for sp in ax.spines.values():
        sp.set_color(GRID_C)
        sp.set_linewidth(1.0)

    ax.text(0.0, 1.075, title, transform=ax.transAxes, color=WHITE, fontsize=10.3, fontweight="bold", va="bottom", ha="left")
    ax.text(0.0, 1.015, subtitle, transform=ax.transAxes, color=MUTED, fontsize=7.5, va="bottom", ha="left")
    ax.text(
        1.0,
        1.06,
        badge_text,
        transform=ax.transAxes,
        color=WHITE,
        fontsize=7.3,
        fontweight="bold",
        va="bottom",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.25", facecolor=badge_color, edgecolor="none", alpha=0.95),
    )

    # Calibrated 500 um scale bar (bottom-left)
    sb_mm = 0.50
    sx = crop_w_mm * 0.055
    sy = crop_h_mm * 0.085
    ax.add_patch(
        Rectangle(
            (sx - 0.08, sy - 0.08),
            sb_mm + 0.16,
            0.34,
            facecolor=BG,
            edgecolor=GRID_C,
            alpha=0.82,
            zorder=5,
        )
    )
    ax.plot([sx, sx + sb_mm], [sy, sy], color=WHITE, linewidth=2.4, solid_capstyle="butt", zorder=6)
    ax.text(sx + sb_mm / 2.0, sy + 0.07, "500 µm", color=WHITE, fontsize=7.7, fontweight="bold",
            ha="center", va="bottom", zorder=6)

    # Metric callout box (bottom-right)
    ax.text(
        0.97,
        0.045,
        caption,
        transform=ax.transAxes,
        color=WHITE,
        fontsize=7.4,
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=BG, edgecolor=GRID_C, alpha=0.86),
        zorder=6,
    )

    if cbar_strip is not None:
        ax_cb = ax.inset_axes([0.885, 0.34, 0.10, 0.62])
        ax_cb.set_facecolor("#000000")
        ax_cb.imshow(cbar_strip, interpolation="nearest")
        ax_cb.set_xticks([])
        ax_cb.set_yticks([])
        for sp in ax_cb.spines.values():
            sp.set_color(GRID_C)
            sp.set_linewidth(0.8)


def build_figure(
    orig_path: pathlib.Path,
    sep_path: pathlib.Path,
    dense_path: pathlib.Path,
    tif_path: pathlib.Path,
    xlsx_path: pathlib.Path,
    out_path: pathlib.Path,
) -> None:
    plan_orig = parse_lsp(orig_path)
    plan_sep = parse_lsp(sep_path)
    plan_dense = parse_lsp(dense_path)
    tif_rgb, opt_rgb, hmap_rgb = _load_keyence_assets(tif_path, xlsx_path)
    cbar_strip = tif_rgb[0:380, 0:95, :]

    # Wide lossless pixel crop (650 x 510 px = 4.80 x 3.77 mm) centered cleanly on the silver manta
    crop_box = (210, 145, 860, 655)

    fig = plt.figure(figsize=(15.6, 10.4), facecolor=BG)
    gs = fig.add_gridspec(
        2,
        6,
        height_ratios=[1.05, 1.05],
        left=0.045,
        right=0.98,
        top=0.895,
        bottom=0.075,
        wspace=0.32,
        hspace=0.28,
    )

    # Main Title Banner
    fig.text(
        0.045,
        0.964,
        "Tartnik Design Optimization & Physical Print Validation: Articulated Manta Ray (AJ300)",
        color=WHITE,
        fontsize=14.2,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.045,
        0.930,
        "Top: ajslice 1.8.3 AutoLISP (.lsp) 3D toolpaths (300 µm nozzle, 30 µm droplet, 40° crit. angle, Z ×2.8)  ·  Bottom: Keyence VR optical & heightmap scans of the physical silver print",
        color=SILVER,
        fontsize=8.6,
        va="top",
    )

    # ---- TOP ROW: 3 Variants (As Designed -> Split Bodies -> Full Dense Solid) ----
    ax_a = fig.add_subplot(gs[0, 0:2], projection="3d")
    _plot_3d_panel(
        ax_a,
        plan_orig,
        title="A. Original (As Designed)",
        badge_text="FAIL 7 · 36 WARN",
        badge_color=CRIMSON,
        subtitle="0.90 × 0.84 × 0.11 mm · 54 layers · 474 features · 1.39% < 40°",
        palette=("#5B1A24", "#C41230", "#F59E0B"),
        xy_lim=0.48,
        z_lim_um=125.0,
        k_stride=1,
        lw_outline=0.78,
    )

    ax_b = fig.add_subplot(gs[0, 2:4], projection="3d")
    _plot_3d_panel(
        ax_b,
        plan_sep,
        title="B. Split Bodies (Jointed)",
        badge_text="0 FAIL · 5/5 Pin Links",
        badge_color="#16A34A",
        subtitle="3.04 × 2.82 × 0.37 mm · 185 layers · 3,348 features · gap ≥130 µm",
        palette=("#164E63", "#22C55E", "#E2E8F0"),
        xy_lim=1.76,
        z_lim_um=400.0,
        k_stride=3,
        lw_outline=0.65,
    )

    ax_c = fig.add_subplot(gs[0, 4:6], projection="3d")
    _plot_3d_panel(
        ax_c,
        plan_dense,
        title="C. Full Dense (Solid)",
        badge_text="0 FAIL · IoU 0.92",
        badge_color="#0284C7",
        subtitle="3.04 × 2.82 × 0.37 mm · 185 layers · 1,170 features · 5/5 bridged",
        palette=("#1E3A5F", "#38BDF8", "#F8FAFC"),
        xy_lim=1.76,
        z_lim_um=400.0,
        k_stride=3,
        lw_outline=0.68,
    )

    # ---- BOTTOM ROW: Physical Silver Printed Manta + Keyence Optical Heightmap ----
    ax_d = fig.add_subplot(gs[1, 0:3])
    _plot_keyence_panel(
        ax_d,
        opt_rgb,
        title="D. Silver Printed Manta (Optical)",
        subtitle="Optomec AJ300 physical print of Panel C · Keyence VR-20261118 true-color micrograph",
        badge_text="MEASURED PRINT",
        badge_color=CRIMSON,
        caption="Measured footprint: ~3.12 × 2.91 mm\n(target 3.04 × 2.82 mm + ~55 µm bead)",
        crop_box=crop_box,
    )

    ax_e = fig.add_subplot(gs[1, 3:6])
    _plot_keyence_panel(
        ax_e,
        hmap_rgb,
        title="E. Keyence Optical Heightmap",
        subtitle="Matching 4.80 × 3.77 mm scan crop · Keyence height scale (-0.06 to +0.19 mm)",
        badge_text="KEYENCE VR",
        badge_color="#334155",
        caption="Measured peak height: ~0.19 mm\nContinuous sculpted dome, wings & tail",
        crop_box=crop_box,
        cbar_strip=cbar_strip,
    )

    # ---- FOOTER LEGEND ----
    legend_handles = [
        Line2D([0], [0], color=CRIMSON_SOFT, lw=1.8, label="Failing design contours / Arc drops (A–C)"),
        Line2D([0], [0], color=GREEN, lw=1.8, label="Jointed separate-body contours (B)"),
        Line2D([0], [0], color=CYAN, lw=1.8, label="Solid bridged contours (C)"),
        Line2D([0], [0], color=AMBER, lw=1.8, label="Widened thin PATH traces (A–C)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.012),
        ncol=4,
        frameon=True,
        facecolor=PANEL,
        edgecolor=GRID_C,
        labelcolor=SILVER,
        fontsize=8.1,
        columnspacing=1.6,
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
    parser.add_argument("--tif", type=pathlib.Path, required=True, help="Path to Keyence 3D profilometry .tif")
    parser.add_argument("--xlsx", type=pathlib.Path, required=True, help="Path to Keyence VR .xlsx report")
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent / "manta_optimization_and_print.png",
        help="Output PNG path",
    )
    args = parser.parse_args()
    build_figure(args.orig, args.separate, args.dense, args.tif, args.xlsx, args.out)


if __name__ == "__main__":
    main()
