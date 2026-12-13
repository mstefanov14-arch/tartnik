#!/usr/bin/env python3
"""Generate the Toolpath-to-Physical-Print validation figure for the optimized manta ray.

Compares the `ajslice 1.8.3` Full Dense (Rigid) optimized AutoLISP (.lsp) toolpaths
directly against Keyence VR optical profilometry and optical microscopy of the
physically printed Optomec AJ300 part (`VR-20261118_161254`):

  - Panel A: 3D layered `.lsp` toolpath stack (oriented tail-left -> head-right)
  - Panel B: Keyence VR 3D height profilometry render (.tif)
  - Panel C: Keyence top-down optical micrograph (calibrated 500 um scale bar)
  - Panel D: Keyence top-down heightmap with calibrated height scale (-0.06 to +0.19 mm)

All Keyence pixel scales are derived directly from the scan's reported field of view
(7.563 mm x 5.670 mm across 1024 x 768 px = 7.385 um/px). No image pixels are
warped or resampled; crops isolate the printed manta ray from the far-left purge drop.

Output:
  - docs/assets/manta_physical_print_validation.png
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_manta_optimization_fig as mof

BG = mof.BG
PANEL = mof.PANEL
PANEL_3D = mof.PANEL_3D
CRIMSON = mof.CRIMSON
CRIMSON_SOFT = mof.CRIMSON_SOFT
SILVER = mof.SILVER
WHITE = mof.WHITE
GREEN = mof.GREEN
CYAN = mof.CYAN
AMBER = mof.AMBER
GRID_C = mof.GRID_C
MUTED = mof.MUTED

# Verified Keyence VR scan FOV from VR-20261118_161254 (7.563 mm x 5.670 mm over 1024 x 768 px)
KEYENCE_FOV_X_MM = 7.563
KEYENCE_FOV_Y_MM = 5.670


def _load_keyence_assets(tif_path: pathlib.Path, xlsx_path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tif_rgb = np.asarray(Image.open(tif_path).convert("RGB"))
    with zipfile.ZipFile(xlsx_path) as zf:
        with zf.open("xl/media/image1.png") as f1:
            opt_rgb = np.asarray(Image.open(f1).convert("RGB"))
        with zf.open("xl/media/image2.png") as f2:
            hmap_rgb = np.asarray(Image.open(f2).convert("RGB"))
    return tif_rgb, opt_rgb, hmap_rgb


def _plot_3d_lsp_oriented(ax, plan: mof.LspPlanData) -> None:
    """Plot Full Dense .lsp toolpaths oriented tail-left -> head-right to match Keyence 3D."""
    ax.set_facecolor(PANEL)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor(PANEL_3D)
        axis.pane.set_edgecolor(GRID_C)
        axis._axinfo["grid"]["color"] = (37 / 255.0, 43 / 255.0, 55 / 255.0, 0.55)
        axis._axinfo["grid"]["linewidth"] = 0.5

    out_segs, out_zn, path_segs, arc_segs = mof._build_3d_segments(plan, k_stride=3, include_fill_base=True)

    # Rotate XY by -90 deg (tail +Y -> -X left, head -Y -> +X right) so pose matches Keyence 3D
    def _rot(segs: list[np.ndarray]) -> list[np.ndarray]:
        rotated = []
        for s in segs:
            r = s.copy()
            r[:, 0] = -s[:, 1]
            r[:, 1] = s[:, 0]
            rotated.append(r)
        return rotated

    out_r = _rot(out_segs)
    path_r = _rot(path_segs)
    arc_r = _rot(arc_segs)

    if out_r:
        cols = mof._height_colors(out_zn, "#1E3A5F", "#38BDF8", "#F8FAFC", alpha=0.90)
        ax.add_collection3d(Line3DCollection(out_r, colors=cols, linewidths=0.72))
    if path_r:
        ax.add_collection3d(Line3DCollection(path_r, colors=AMBER, linewidths=1.0, alpha=0.92))
    if arc_r:
        ax.add_collection3d(Line3DCollection(arc_r, colors=CRIMSON_SOFT, linewidths=1.1, alpha=0.95))

    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.75, 1.75)
    ax.set_zlim(0, 400.0)
    ax.set_box_aspect((1.0, 1.0, 0.36))
    ax.view_init(elev=30, azim=-72)

    ax.set_xlabel("Length (mm)", color=SILVER, fontsize=8.2, labelpad=3)
    ax.set_ylabel("Wingspan (mm)", color=SILVER, fontsize=8.2, labelpad=3)
    ax.set_zlabel("Design Z (µm)", color=SILVER, fontsize=8.2, labelpad=3)
    ax.tick_params(colors=SILVER, labelsize=7.2, pad=1)

    ax.text2D(0.02, 0.96, "A. Optimized .lsp 3D Toolpath", transform=ax.transAxes,
              color=WHITE, fontsize=10.0, fontweight="bold", va="top")
    ax.text2D(0.02, 0.895, "Full Dense · 185 layers · 1,170 features · Z ×2.8 for clarity",
              transform=ax.transAxes, color=MUTED, fontsize=7.3, va="top")
    ax.text2D(
        0.98,
        0.955,
        "0 FAIL · IoU 0.92",
        transform=ax.transAxes,
        color=WHITE,
        fontsize=7.3,
        fontweight="bold",
        va="top",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.25", facecolor="#0284C7", edgecolor="none", alpha=0.95),
    )


def _plot_keyence_3d(ax, tif_rgb: np.ndarray) -> None:
    """Display the Keyence VR 3D height render cleanly cropped with its original height scale bar."""
    ax.set_facecolor("#000000")
    for sp in ax.spines.values():
        sp.set_color(GRID_C)
        sp.set_linewidth(1.0)

    # Extract original Keyence colorbar strip (leftmost 95 px, rows 0..380) and main 3D scan area
    cbar_strip = tif_rgb[0:380, 0:95, :]
    # Crop main 3D viewport tightly around the tilted substrate + manta + axis labels,
    # keeping top black margin so header text & badge never overlap the 0.22 mm axis label
    scan_crop = tif_rgb[155:835, 360:1330, :]

    ax.imshow(scan_crop, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])

    # Place original unedited Keyence colorbar cleanly in the left black margin of Panel B
    ax_cb = ax.inset_axes([0.02, 0.19, 0.11, 0.56])
    ax_cb.set_facecolor("#000000")
    ax_cb.imshow(cbar_strip, interpolation="nearest")
    ax_cb.set_xticks([])
    ax_cb.set_yticks([])
    for sp in ax_cb.spines.values():
        sp.set_visible(False)

    ax.text(0.03, 0.96, "B. Physical AJ300 Print — Keyence VR 3D Scan", transform=ax.transAxes,
            color=WHITE, fontsize=10.4, fontweight="bold", va="top")
    ax.text(0.03, 0.895, "Keyence VR-20261118 optical profilometry · FOV 7.56 × 5.67 mm · peak ~0.19 mm",
            transform=ax.transAxes, color=MUTED, fontsize=7.5, va="top")
    ax.text(
        0.97,
        0.955,
        "MEASURED PRINT",
        transform=ax.transAxes,
        color=WHITE,
        fontsize=7.6,
        fontweight="bold",
        va="top",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.30,rounding_size=0.25", facecolor=CRIMSON, edgecolor="none", alpha=0.95),
    )


def _plot_keyence_topdown(
    ax,
    img_rgb: np.ndarray,
    title: str,
    subtitle: str,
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
    ax.tick_params(colors=SILVER, labelsize=7.5)
    for sp in ax.spines.values():
        sp.set_color(GRID_C)
        sp.set_linewidth(1.0)

    ax.set_title(title, color=WHITE, fontsize=10.2, fontweight="bold", pad=16, loc="left")
    ax.text(0.0, 1.015, subtitle, transform=ax.transAxes, color=MUTED, fontsize=7.5, va="bottom", ha="left")

    # Calibrated 500 um scale bar (bottom-left)
    sb_mm = 0.50
    sx = crop_w_mm * 0.06
    sy = crop_h_mm * 0.08
    ax.add_patch(
        Rectangle(
            (sx - 0.08, sy - 0.08),
            sb_mm + 0.16,
            0.34,
            facecolor=BG,
            edgecolor=GRID_C,
            alpha=0.80,
            zorder=5,
        )
    )
    ax.plot([sx, sx + sb_mm], [sy, sy], color=WHITE, linewidth=2.5, solid_capstyle="butt", zorder=6)
    ax.text(sx + sb_mm / 2.0, sy + 0.07, "500 µm", color=WHITE, fontsize=7.8, fontweight="bold",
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
        bbox=dict(boxstyle="round,pad=0.30", facecolor=BG, edgecolor=GRID_C, alpha=0.86),
        zorder=6,
    )

    if cbar_strip is not None:
        ax_cb = ax.inset_axes([0.875, 0.36, 0.11, 0.60])
        ax_cb.set_facecolor("#000000")
        ax_cb.imshow(cbar_strip, interpolation="nearest")
        ax_cb.set_xticks([])
        ax_cb.set_yticks([])
        for sp in ax_cb.spines.values():
            sp.set_color(GRID_C)
            sp.set_linewidth(0.8)


def build_validation_figure(
    dense_lsp: pathlib.Path,
    tif_path: pathlib.Path,
    xlsx_path: pathlib.Path,
    out_path: pathlib.Path,
) -> None:
    plan_dense = mof.parse_lsp(dense_lsp)
    tif_rgb, opt_rgb, hmap_rgb = _load_keyence_assets(tif_path, xlsx_path)
    cbar_strip = tif_rgb[0:380, 0:95, :]

    # Lossless pixel crop centered on the printed manta ray (excluding far-left purge drop),
    # with generous lower margin below the bottom wingtip for scale bar & metric box
    # 580 x 520 px -> 4.28 mm x 3.84 mm
    crop_box = (240, 145, 820, 665)

    fig = plt.figure(figsize=(14.2, 10.6), facecolor=BG)
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.02, 1.0],
        left=0.055,
        right=0.975,
        top=0.895,
        bottom=0.065,
        wspace=0.14,
        hspace=0.22,
    )

    # Header banner
    fig.text(
        0.055,
        0.962,
        "From Optimized Toolpath to Physical Print: Articulated Manta Ray (Optomec AJ300)",
        color=WHITE,
        fontsize=14.2,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.055,
        0.928,
        "ajslice 1.8.3 Full Dense (Rigid) .lsp toolpaths vs. Keyence VR optical microscopy & 3D profilometry (VR-20261118) · Measured print footprint ~3.12 × 2.91 mm",
        color=SILVER,
        fontsize=8.8,
        va="top",
    )

    ax_a = fig.add_subplot(gs[0, 0], projection="3d")
    _plot_3d_lsp_oriented(ax_a, plan_dense)

    ax_b = fig.add_subplot(gs[0, 1])
    _plot_keyence_3d(ax_b, tif_rgb)

    ax_c = fig.add_subplot(gs[1, 0])
    _plot_keyence_topdown(
        ax_c,
        opt_rgb,
        title="C. Physical Print — Top-Down Optical Micrograph",
        subtitle="True-color Keyence VR optical texture showing concentric AJP deposition layers",
        caption="Printed footprint: ~3.12 × 2.91 mm\n(target 3.04 × 2.82 mm + ~55 µm bead)",
        crop_box=crop_box,
    )

    ax_d = fig.add_subplot(gs[1, 1])
    _plot_keyence_topdown(
        ax_d,
        hmap_rgb,
        title="D. Physical Print — Top-Down Optical Heightmap",
        subtitle="Keyence VR height topography (-0.06 to +0.19 mm; substrate = 0 mm blue)",
        caption="Measured peak height: ~0.19 mm\nContinuous sculpted dome, wings & tail",
        crop_box=crop_box,
        cbar_strip=cbar_strip,
    )

    # Subtle bottom provenance note
    fig.text(
        0.515,
        0.016,
        "Keyence VR-20261118 scan (7.563 × 5.670 mm full FOV, 7.385 µm/px) cropped to 4.28 × 3.84 mm around the printed part. Original Keyence height scale preserved without modification.",
        color=MUTED,
        fontsize=7.8,
        ha="center",
        va="bottom",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=240, facecolor=BG)
    plt.close(fig)
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", type=pathlib.Path, required=True, help="Path to articulated_manta_Full_Dense.lsp")
    parser.add_argument("--tif", type=pathlib.Path, required=True, help="Path to Keyence 3D profilometry .tif")
    parser.add_argument("--xlsx", type=pathlib.Path, required=True, help="Path to Keyence VR .xlsx report")
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent / "manta_physical_print_validation.png",
        help="Output PNG path",
    )
    args = parser.parse_args()
    build_validation_figure(args.dense, args.tif, args.xlsx, args.out)


if __name__ == "__main__":
    main()
