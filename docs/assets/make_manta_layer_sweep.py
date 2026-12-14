#!/usr/bin/env python3
"""Generate an interactive HTML5 schematic layer-sweep viewer and animated GIF
directly from the three Articulated Manta Ray AutoLISP (.lsp) toolpath files.

Outputs:
  1. docs/_static/manta_layer_sweep.html  — zero-dependency interactive Canvas viewer
     with layer slider, play/pause, speed selector, single-layer vs cumulative toggle,
     and live per-layer entity counts for all three .lsp variants side-by-side.
  2. docs/assets/manta_layer_sweep.gif    — lightweight animated 3-panel schematic
     layer sweep with moving slider bar for GitHub README.md and Sphinx docs.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch
import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_manta_optimization_and_print_fig as base

BG = base.BG
PANEL = base.PANEL
CRIMSON = base.CRIMSON
CRIMSON_SOFT = base.CRIMSON_SOFT
SILVER = base.SILVER
WHITE = base.WHITE
GREEN = base.GREEN
CYAN = base.CYAN
AMBER = base.AMBER
GRID_C = base.GRID_C
MUTED = base.MUTED


def _decimate_poly(pts: np.ndarray, tol_mm: float = 0.004) -> np.ndarray:
    """Simple stride/distance decimation preserving endpoints for compact schematic JSON."""
    if len(pts) <= 6:
        return pts
    keep = [pts[0]]
    last = pts[0]
    tol2 = tol_mm * tol_mm
    for p in pts[1:-1]:
        dx = p[0] - last[0]
        dy = p[1] - last[1]
        if dx * dx + dy * dy >= tol2:
            keep.append(p)
            last = p
    keep.append(pts[-1])
    return np.asarray(keep, dtype=float)


def _orient_xy(pts: np.ndarray) -> np.ndarray:
    """Rotate -90 deg (tail +Y -> left -X, head -Y -> right +X) to match Keyence orientation."""
    out = np.empty_like(pts)
    out[:, 0] = -pts[:, 1]
    out[:, 1] = pts[:, 0]
    return out


def _pack_variant(
    plan: base.LspPlanData,
    n_steps: int,
    xy_lim_mm: float,
    title: str,
    badge: str,
    badge_color: str,
    summary: str,
) -> dict:
    ks = sorted(plan.layers.keys())
    max_k = ks[-1]
    # Pick n_steps evenly spaced normalized frames from k=0 to max_k
    sample_ks = [int(round(max_k * i / (n_steps - 1))) for i in range(n_steps)]
    # Snap each sample_k to nearest available k
    ks_arr = np.asarray(ks)
    frames = []
    for sk in sample_ks:
        k = int(ks_arr[np.argmin(np.abs(ks_arr - sk))])
        outlines, fills, paths, arcs = [], [], [], []
        n_o = n_f = n_p = n_a = 0
        for kind, lname, data in plan.layers.get(k, []):
            if kind == "arc":
                x, y, r = data
                # Rotate -90 deg: (x, y) -> (-y, x)
                arcs.append([round(-y * 1000), round(x * 1000), round(r * 1000)])
                n_a += 1
            else:
                pts, closed = data
                if len(pts) < 2:
                    continue
                opts = _orient_xy(pts)
                if lname == "OUTLINE":
                    n_o += 1
                    dpts = _decimate_poly(opts, tol_mm=0.008)
                    if closed:
                        dpts = np.vstack([dpts, dpts[0:1]])
                    outlines.append([int(round(v * 1000)) for p in dpts for v in p])
                elif lname == "FILL":
                    n_f += 1
                    dpts = _decimate_poly(opts, tol_mm=0.015)
                    fills.append([int(round(v * 1000)) for p in dpts for v in p])
                else:
                    n_p += 1
                    dpts = _decimate_poly(opts, tol_mm=0.006)
                    paths.append([int(round(v * 1000)) for p in dpts for v in p])
        frames.append({
            "k": k,
            "z": k * 2,
            "o": outlines,
            "f": fills,
            "p": paths,
            "a": arcs,
            "c": [n_o, n_f, n_p, n_a],
        })
    return {
        "title": title,
        "badge": badge,
        "badgeColor": badge_color,
        "summary": summary,
        "maxK": max_k,
        "maxZ": max_k * 2,
        "limUm": int(round(xy_lim_mm * 1000)),
        "frames": frames,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Tartnik — Interactive AutoLISP (.lsp) Layer Sweep</title>
<style>
  :root {
    --bg: #0F1115;
    --panel: #151922;
    --grid: #252B37;
    --crimson: #C41230;
    --crimson-soft: #E63950;
    --silver: #C0C5CE;
    --muted: #8B93A1;
    --white: #FFFFFF;
    --cyan: #38BDF8;
    --amber: #F59E0B;
    --green: #22C55E;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--white);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    padding: 14px;
    line-height: 1.35;
  }
  .wrap { max-width: 1180px; margin: 0 auto; }
  .header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline;
    gap: 8px; margin-bottom: 10px;
  }
  .header h1 { font-size: 16px; font-weight: 700; letter-spacing: 0.01em; }
  .header .sub { font-size: 12px; color: var(--silver); }
  .grid {
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px;
  }
  @media (max-width: 820px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel);
    border: 1px solid var(--grid);
    border-radius: 8px;
    padding: 8px 10px 10px 10px;
    display: flex; flex-direction: column;
  }
  .card-top {
    display: flex; justify-content: space-between; align-items: center; gap: 6px;
    margin-bottom: 3px;
  }
  .card-title { font-size: 13px; font-weight: 700; }
  .badge {
    font-size: 10.5px; font-weight: 700; padding: 2px 7px; border-radius: 999px;
    color: #fff; white-space: nowrap;
  }
  .card-meta { font-size: 11px; color: var(--muted); margin-bottom: 6px; }
  canvas {
    width: 100%; aspect-ratio: 1 / 1; background: #0C0F14;
    border: 1px solid var(--grid); border-radius: 6px; display: block;
  }
  .stats {
    display: flex; justify-content: space-between; flex-wrap: wrap; gap: 6px;
    margin-top: 6px; font-size: 11px; color: var(--silver);
    font-variant-numeric: tabular-nums;
  }
  .stats strong { color: var(--white); }
  .controls {
    margin-top: 10px;
    background: var(--panel);
    border: 1px solid var(--grid);
    border-radius: 8px;
    padding: 10px 12px;
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
  }
  .btn {
    background: var(--crimson); color: #fff; border: none; border-radius: 6px;
    padding: 6px 13px; font-size: 12px; font-weight: 700; cursor: pointer;
    min-width: 78px;
  }
  .btn:hover { background: var(--crimson-soft); }
  .btn.secondary {
    background: #1F2633; color: var(--silver); border: 1px solid var(--grid);
    min-width: auto; font-weight: 600;
  }
  .btn.secondary.active { background: #0284C7; color: #fff; border-color: #0284C7; }
  .slider-wrap { flex: 1 1 240px; display: flex; align-items: center; gap: 10px; }
  input[type="range"] {
    flex: 1; accent-color: var(--crimson-soft); cursor: pointer; height: 6px;
  }
  .pct {
    font-size: 12px; font-weight: 700; color: var(--white);
    min-width: 92px; text-align: right; font-variant-numeric: tabular-nums;
  }
  .legend {
    margin-top: 8px; display: flex; flex-wrap: wrap; justify-content: center; gap: 14px;
    font-size: 11px; color: var(--silver);
  }
  .leg-item { display: inline-flex; align-items: center; gap: 5px; }
  .swatch { width: 14px; height: 3px; border-radius: 2px; display: inline-block; }
  .swatch.arc {
    width: 9px; height: 9px; border-radius: 50%; background: transparent;
    border: 2px solid var(--crimson-soft);
  }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h1>Tartnik Schematic AutoLISP (.lsp) Layer Sweep — Articulated Manta Ray</h1>
    <div class="sub">Synchronized XY slices from substrate (0%) to top (100%) · Tail left → Head right</div>
  </div>
  <div class="grid" id="grid"></div>
  <div class="controls">
    <button class="btn" id="playBtn">Play</button>
    <div class="slider-wrap">
      <input type="range" id="slider" min="0" max="__MAX_IDX__" value="8" />
      <div class="pct" id="pctLabel">Step 9 / __N_STEPS__</div>
    </div>
    <button class="btn secondary active" id="modeSlice">Single Layer</button>
    <button class="btn secondary" id="modeGhost">Cumulative Trail</button>
    <button class="btn secondary active" id="toggleFill">FILL: On</button>
    <button class="btn secondary" id="speedBtn">1×</button>
  </div>
  <div class="legend">
    <span class="leg-item"><span class="swatch" style="background:#FFFFFF"></span>OUTLINE (perimeter)</span>
    <span class="leg-item"><span class="swatch" style="background:#38BDF8"></span>FILL (infill hatch)</span>
    <span class="leg-item"><span class="swatch" style="background:#F59E0B"></span>PATH (widened thin trace)</span>
    <span class="leg-item"><span class="swatch arc"></span>Arc (pillar / hinge pin)</span>
  </div>
</div>
<script>
const DATA = __JSON_DATA__;
const nSteps = DATA.variants[0].frames.length;
const grid = document.getElementById("grid");
const canvases = [];
const statEls = [];

DATA.variants.forEach((v, idx) => {
  const card = document.createElement("div");
  card.className = "card";
  card.innerHTML = `
    <div class="card-top">
      <div class="card-title">${v.title}</div>
      <div class="badge" style="background:${v.badgeColor}">${v.badge}</div>
    </div>
    <div class="card-meta">${v.summary}</div>
    <canvas width="460" height="460"></canvas>
    <div class="stats" id="stats-${idx}"></div>
  `;
  grid.appendChild(card);
  canvases.push(card.querySelector("canvas"));
  statEls.push(card.querySelector(`#stats-${idx}`));
});

let curStep = 8;
let playing = false;
let cumulative = false;
let showFill = true;
let speedIdx = 1;
const speeds = [260, 120, 55];
const speedLabels = ["0.5×", "1×", "2×"];
let timer = null;

function drawPolyList(ctx, list, toX, toY, color, lw, alpha) {
  if (!list.length) return;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = lw;
  ctx.globalAlpha = alpha;
  ctx.beginPath();
  for (let i = 0; i < list.length; i++) {
    const arr = list[i];
    if (arr.length < 4) continue;
    ctx.moveTo(toX(arr[0]), toY(arr[1]));
    for (let j = 2; j < arr.length; j += 2) {
      ctx.lineTo(toX(arr[j]), toY(arr[j + 1]));
    }
  }
  ctx.stroke();
  ctx.restore();
}

function drawGrid(ctx, W, H, limUm) {
  ctx.fillStyle = "#0C0F14";
  ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = "#1B212C";
  ctx.lineWidth = 1;
  const divs = 6;
  for (let i = 1; i < divs; i++) {
    const p = (W * i) / divs;
    ctx.beginPath(); ctx.moveTo(p, 0); ctx.lineTo(p, H); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, p); ctx.lineTo(W, p); ctx.stroke();
  }
  // Scale bar (bottom-left)
  const sbUm = limUm <= 600 ? 200 : 500;
  const sbPx = (sbUm / (2 * limUm)) * W;
  const x0 = 16, y0 = H - 16;
  ctx.fillStyle = "rgba(15,17,21,0.82)";
  ctx.fillRect(x0 - 5, y0 - 20, sbPx + 10, 26);
  ctx.strokeStyle = "#FFFFFF";
  ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x0 + sbPx, y0); ctx.stroke();
  ctx.fillStyle = "#FFFFFF";
  ctx.font = "bold 11px sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(sbUm + " µm", x0 + sbPx / 2, y0 - 6);
}

function render() {
  DATA.variants.forEach((v, idx) => {
    const cv = canvases[idx];
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const lim = v.limUm;
    const toX = x => ((x + lim) / (2 * lim)) * W;
    const toY = y => ((lim - y) / (2 * lim)) * H;

    drawGrid(ctx, W, H, lim);

    if (cumulative) {
      for (let s = 0; s < curStep; s++) {
        const fr = v.frames[s];
        const t = (s + 1) / Math.max(curStep, 1);
        drawPolyList(ctx, fr.o, toX, toY, "#64748B", 0.9, 0.14 + 0.18 * t);
      }
    }

    const f = v.frames[curStep];
    if (showFill) {
      drawPolyList(ctx, f.f, toX, toY, "#38BDF8", 1.0, 0.58);
    }
    drawPolyList(ctx, f.o, toX, toY, "#FFFFFF", 1.65, 0.96);
    drawPolyList(ctx, f.p, toX, toY, "#F59E0B", 1.9, 0.98);

    if (f.a.length) {
      ctx.save();
      ctx.strokeStyle = "#E63950";
      ctx.lineWidth = 2.0;
      for (let i = 0; i < f.a.length; i++) {
        const [ax, ay, ar] = f.a[i];
        const rPx = Math.max(2.2, (ar / (2 * lim)) * W);
        ctx.beginPath();
        ctx.arc(toX(ax), toY(ay), rPx, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.restore();
    }

    // Z progress bar on right edge of canvas
    const zFrac = f.k / Math.max(v.maxK, 1);
    const barH = H - 32;
    ctx.fillStyle = "#1E2532";
    ctx.fillRect(W - 10, 16, 4, barH);
    ctx.fillStyle = v.badgeColor;
    ctx.fillRect(W - 10, 16 + barH * (1 - zFrac), 4, barH * zFrac);

    const [no, nf, np, na] = f.c;
    statEls[idx].innerHTML =
      `<span>Layer <strong>k=${f.k}/${v.maxK}</strong> · <strong>z=${f.z} µm</strong></span>` +
      `<span>O:${no} F:${nf} P:${np} A:${na}</span>`;
  });

  const pct = Math.round((curStep / (nSteps - 1)) * 100);
  document.getElementById("slider").value = curStep;
  document.getElementById("pctLabel").textContent = `${pct}% (${curStep + 1}/${nSteps})`;
}

function setPlaying(p) {
  playing = p;
  document.getElementById("playBtn").textContent = playing ? "Pause" : "Play";
  if (timer) { clearInterval(timer); timer = null; }
  if (playing) {
    timer = setInterval(() => {
      curStep = (curStep + 1) % nSteps;
      render();
    }, speeds[speedIdx]);
  }
}

document.getElementById("playBtn").addEventListener("click", () => setPlaying(!playing));
document.getElementById("slider").addEventListener("input", e => {
  setPlaying(false);
  curStep = parseInt(e.target.value, 10);
  render();
});
document.getElementById("modeSlice").addEventListener("click", () => {
  cumulative = false;
  document.getElementById("modeSlice").classList.add("active");
  document.getElementById("modeGhost").classList.remove("active");
  render();
});
document.getElementById("modeGhost").addEventListener("click", () => {
  cumulative = true;
  document.getElementById("modeGhost").classList.add("active");
  document.getElementById("modeSlice").classList.remove("active");
  render();
});
document.getElementById("toggleFill").addEventListener("click", e => {
  showFill = !showFill;
  e.target.textContent = showFill ? "FILL: On" : "FILL: Off";
  e.target.classList.toggle("active", showFill);
  render();
});
document.getElementById("speedBtn").addEventListener("click", e => {
  speedIdx = (speedIdx + 1) % speeds.length;
  e.target.textContent = speedLabels[speedIdx];
  if (playing) setPlaying(true);
});

render();
</script>
</body>
</html>
"""


def _render_gif(
    plans: list[tuple[base.LspPlanData, float, str, str, str]],
    out_gif: pathlib.Path,
    n_frames: int = 38,
) -> None:
    """Render an animated 3-panel schematic AutoLISP layer-sweep GIF with moving slider bar."""
    pil_frames: list[Image.Image] = []
    ks_lists = [sorted(p.layers.keys()) for p, *_ in plans]
    max_ks = [ks[-1] for ks in ks_lists]

    fig = plt.figure(figsize=(10.5, 4.35), facecolor=BG, dpi=100)
    gs = fig.add_gridspec(1, 3, left=0.03, right=0.98, top=0.82, bottom=0.16, wspace=0.10)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]

    for fi in range(n_frames):
        frac = fi / (n_frames - 1)
        fig.texts.clear()
        fig.patches.clear()

        fig.text(
            0.03,
            0.955,
            "Schematic AutoLISP (.lsp) Layer Sweep: Original vs. Split Bodies vs. Full Dense",
            color=WHITE,
            fontsize=11.0,
            fontweight="bold",
            va="top",
        )
        fig.text(
            0.98,
            0.952,
            f"Build height: {int(round(frac * 100)):3d}%",
            color=CYAN,
            fontsize=9.5,
            fontweight="bold",
            va="top",
            ha="right",
        )

        for i, (plan, lim_mm, title, badge, bcol) in enumerate(plans):
            ax = axes[i]
            ax.clear()
            ax.set_facecolor("#0C0F14")
            ax.set_aspect("equal")
            ax.grid(color="#1B212C", linewidth=0.6)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(GRID_C)
                sp.set_linewidth(0.9)

            ks_arr = np.asarray(ks_lists[i])
            target_k = int(round(max_ks[i] * frac))
            k = int(ks_arr[np.argmin(np.abs(ks_arr - target_k))])

            # Faint substrate footprint (k=2) for spatial context
            g_segs = []
            for kind, lname, data in plan.layers.get(min(2, max_ks[i]), []):
                if kind == "poly" and lname == "OUTLINE":
                    pts, closed = data
                    if len(pts) >= 2:
                        opts = _orient_xy(pts)
                        if closed:
                            opts = np.vstack([opts, opts[0:1]])
                        g_segs.append(opts)
            if g_segs:
                ax.add_collection(LineCollection(g_segs, colors=SILVER, linewidths=0.55, alpha=0.18, zorder=1))

            segs_o, segs_f, segs_p, arcs = [], [], [], []
            for kind, lname, data in plan.layers.get(k, []):
                if kind == "poly":
                    pts, closed = data
                    if len(pts) < 2:
                        continue
                    opts = _orient_xy(pts)
                    if closed:
                        opts = np.vstack([opts, opts[0:1]])
                    if lname == "OUTLINE":
                        segs_o.append(opts)
                    elif lname == "FILL":
                        segs_f.append(opts)
                    else:
                        segs_p.append(opts)
                else:
                    x, y, r = data
                    arcs.append((-y, x, r))

            if segs_f:
                ax.add_collection(LineCollection(segs_f, colors=CYAN, linewidths=0.55, alpha=0.55, zorder=2))
            if segs_o:
                ax.add_collection(LineCollection(segs_o, colors=WHITE, linewidths=1.15, alpha=0.96, zorder=3))
            if segs_p:
                ax.add_collection(LineCollection(segs_p, colors=AMBER, linewidths=1.35, alpha=0.98, zorder=4))
            for x, y, r in arcs:
                ax.add_patch(Circle((x, y), r, fill=False, edgecolor=CRIMSON_SOFT, linewidth=1.45, zorder=5))

            ax.set_xlim(-lim_mm, lim_mm)
            ax.set_ylim(-lim_mm, lim_mm)
            ax.text(0.0, 1.03, title, transform=ax.transAxes, color=WHITE, fontsize=9.0, fontweight="bold", va="bottom")
            ax.text(
                1.0,
                1.03,
                badge,
                transform=ax.transAxes,
                color=WHITE,
                fontsize=7.0,
                fontweight="bold",
                va="bottom",
                ha="right",
                bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.2", facecolor=bcol, edgecolor="none"),
            )
            ax.text(
                0.97,
                0.04,
                f"k = {k}/{max_ks[i]}  ·  z = {k*2} µm",
                transform=ax.transAxes,
                color=SILVER,
                fontsize=7.3,
                ha="right",
                va="bottom",
                bbox=dict(boxstyle="round,pad=0.2", facecolor=BG, edgecolor=GRID_C, alpha=0.85),
                zorder=6,
            )

        # Animated schematic slider bar along bottom
        bar_x0, bar_w, bar_y = 0.08, 0.84, 0.075
        fig.patches.append(
            FancyBboxPatch((bar_x0, bar_y), bar_w, 0.016, boxstyle="round,pad=0.002",
                           facecolor="#1E2532", edgecolor=GRID_C, transform=fig.transFigure)
        )
        fig.patches.append(
            FancyBboxPatch((bar_x0, bar_y), max(0.006, bar_w * frac), 0.016, boxstyle="round,pad=0.002",
                           facecolor=CRIMSON_SOFT, edgecolor="none", transform=fig.transFigure)
        )
        knob_x = bar_x0 + bar_w * frac
        fig.patches.append(
            Ellipse((knob_x, bar_y + 0.008), width=0.013, height=0.013 * (10.5 / 4.35),
                    facecolor=WHITE, edgecolor=CRIMSON, linewidth=1.6,
                    transform=fig.transFigure)
        )
        fig.text(0.03, bar_y + 0.008, "z = 0%", color=MUTED, fontsize=7.5, va="center")
        fig.text(0.935, bar_y + 0.008, "100%", color=MUTED, fontsize=7.5, va="center")

        fig.text(
            0.50,
            0.022,
            "White: OUTLINE  ·  Cyan: FILL  ·  Amber: widened PATH  ·  Crimson: Arc pillar/pin  ·  Faint dashed: substrate base",
            color=MUTED,
            fontsize=7.4,
            ha="center",
            va="bottom",
        )

        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=BG, dpi=100)
        buf.seek(0)
        im = Image.open(buf).convert("RGB").quantize(colors=128, method=Image.Quantize.MEDIANCUT)
        pil_frames.append(im)

    plt.close(fig)
    durations = [140] * n_frames
    durations[0] = 600
    durations[-1] = 1000
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        out_gif,
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Wrote {out_gif} ({out_gif.stat().st_size:,} bytes, {n_frames} frames)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orig", type=pathlib.Path, required=True)
    parser.add_argument("--separate", type=pathlib.Path, required=True)
    parser.add_argument("--dense", type=pathlib.Path, required=True)
    parser.add_argument(
        "--out-html",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[1] / "_static" / "manta_layer_sweep.html",
    )
    parser.add_argument(
        "--out-gif",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent / "manta_layer_sweep.gif",
    )
    args = parser.parse_args()

    plan_orig = base.parse_lsp(args.orig)
    plan_sep = base.parse_lsp(args.separate)
    plan_dense = base.parse_lsp(args.dense)

    n_steps = 50
    payload = {
        "variants": [
            _pack_variant(
                plan_orig, n_steps, 0.48,
                "A. Original (As Designed)", "FAIL 7", CRIMSON,
                "0.90 × 0.84 × 0.11 mm · 54 layers · 474 features",
            ),
            _pack_variant(
                plan_sep, n_steps, 1.76,
                "B. Split Bodies (Jointed)", "0 FAIL · 5 Pins", "#16A34A",
                "3.04 × 2.82 × 0.37 mm · 185 layers · 3,348 features",
            ),
            _pack_variant(
                plan_dense, n_steps, 1.76,
                "C. Full Dense (Solid)", "0 FAIL · IoU 0.92", "#0284C7",
                "3.04 × 2.82 × 0.37 mm · 185 layers · 1,170 features",
            ),
        ]
    }
    json_str = json.dumps(payload, separators=(",", ":"))
    html = (
        HTML_TEMPLATE
        .replace("__JSON_DATA__", json_str)
        .replace("__MAX_IDX__", str(n_steps - 1))
        .replace("__N_STEPS__", str(n_steps))
    )
    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    args.out_html.write_text(html, encoding="utf-8")
    print(f"Wrote {args.out_html} ({args.out_html.stat().st_size:,} bytes)")

    _render_gif(
        [
            (plan_orig, 0.48, "A. Original (As Designed)", "FAIL 7", CRIMSON),
            (plan_sep, 1.76, "B. Split Bodies (Jointed)", "0 FAIL · 5 Pins", "#16A34A"),
            (plan_dense, 1.76, "C. Full Dense (Solid)", "0 FAIL · IoU 0.92", "#0284C7"),
        ],
        args.out_gif,
        n_frames=38,
    )


if __name__ == "__main__":
    main()
