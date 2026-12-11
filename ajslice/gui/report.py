"""
ajslice.gui.report — the print report (PDF) (v1.1 D5, module): *Export → Also write a print report* and the ⋯
menu's *Report…*.

Qt only (`QTextDocument` → `QPdfWriter`), no new dependency; the pictures are drawn with matplotlib (already used by
`preview.frames`) on a white page.  Page size: Letter where the system locale measures in inches (US), else A4
[ASSUMED].

Contents (every number from ajslice labelled "(ours)"; `[ASSUMED]` / `[VERIFY]` tags kept):
  1. the title: design name, date, ajslice version;
  2. design views: the model (iso), the top view, the layer status strip;
  3. the active profile, each value with its provenance (the settings panel's tags and source lines);
  4. the flags in plain words (the inspector's sentences);
  5. features, the predicted print time (ours), the band run sheet;
  6. an optimized design: what changed (the candidate's op lines), its scores, its Jointed / Solid body label;
  7. electrode metrics (ours) with the ink when one is picked, else [MISSING];
  8. the written files (.lsp / DXF / STL / …) with SHA-256;
  9. the pending print-record line ("not logged yet").
"""
from __future__ import annotations

import datetime as dt
import hashlib
import html
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..services import helpers as H
from . import adapters as A

#: report colours (a printed page: light background; status colours as the strip uses them — the CMU Tartan)
INK_TEXT = "#1d1d1f"
MUTED = "#6b6b70"
RULE = "#d0d0d4"
STATUS = {"ok": "#009647", "warn": "#C98A00", "fail": "#C41230", "none": "#c8c8cc"}


def esc(t: Any) -> str:
    return html.escape(str(t), quote=False)


@dataclass
class ReportInput:
    """What the report is made of (the window fills it from the plan on screen and the export)."""
    plan: Any
    summary: dict
    statuses: list = field(default_factory=list)
    ranges: list = field(default_factory=list)
    lean: list = field(default_factory=list)
    kind: str = "param"                       # "stl" | "param"
    mesh: Any = None                          # the scaled mesh (STL) / the design mesh (optimized)
    optimized: Optional[dict] = None          # PlanState.optimized ({candidate, label, …})
    electrode: Optional[dict] = None          # electrode.electrode_metrics(...) with the ink below
    ink: dict = field(default_factory=dict)   # the ink dict (Settings › Ink / the header's ink)
    files: list = field(default_factory=list)  # the written files (Paths)
    pending: Optional[Path] = None            # <name>.print_record.json
    bands: Optional[tuple] = None             # (n, speeds, droplets, z_raise) — the export sheet's band inputs
    source: str = ""                          # the model file / generator
    when: Optional[dt.datetime] = None


@dataclass
class ReportResult:
    path: Path
    pages: int
    html: str
    text: str


# --------------------------------------------------------------------------- #
# pictures (matplotlib, white page)
# --------------------------------------------------------------------------- #
def _layer_sev(inp: ReportInput) -> dict:
    from ..preview.frames import status_ranks
    r = status_ranks(inp.statuses, inp.plan.n_layers)
    return {k: ("fail" if v == 2 else "warn" if v == 1 else "ok" if v == 0 else "none") for k, v in enumerate(r)}


def _z_of(plan) -> dict:
    z = {L.k: float(L.z_mm) for L in (plan.layers or [])}
    h = float(plan.profile.layer_height_mm)
    return z or {k: (k + 1) * h for k in range(int(plan.n_layers))}


def _lines(plan, max_layers: int = 160):
    """[(k, xy ndarray)] of every path (arcs expanded) + [(k, x, y, r)] pillar drops, on at most `max_layers` layers
    (evenly picked, the top one kept)."""
    import numpy as np
    from ..preview.frames import path_polyline
    n = int(plan.n_layers)
    if n <= max_layers:
        keep = set(range(n))
    else:
        keep = {int(round(i * (n - 1) / (max_layers - 1))) for i in range(max_layers)}
    paths = [(pf.k, np.asarray(path_polyline(pf), dtype=float)) for pf in plan.paths if pf.k in keep]
    drops = []
    for c in plan.columns:
        for (k, x, y) in c.centers:
            if k in keep:
                drops.append((k, float(x), float(y), float(c.radius_at(k))))     # v1.6 (work-package): per layer
    return paths, drops


def view_pngs(inp: ReportInput, *, dpi: int = 110) -> dict:
    """{"iso", "top", "strip"} PNG bytes (worker thread safe: matplotlib's Agg backend, no Qt)."""
    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    plan = inp.plan
    sev = _layer_sev(inp)
    zk = _z_of(plan)
    out = {}

    def png(fig) -> bytes:
        FigureCanvasAgg(fig)
        b = io.BytesIO()
        fig.savefig(b, format="png", dpi=dpi, facecolor="white")
        return b.getvalue()

    paths, drops = _lines(plan)
    # ---- iso
    fig = Figure(figsize=(4.6, 3.6))
    ax = fig.add_subplot(111, projection="3d")
    mesh = inp.mesh
    drawn = False
    if mesh is not None and len(getattr(mesh, "faces", ())):
        try:
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection
            from ..preview.mesh3d import cluster_decimate
            v, f, _m, _c = cluster_decimate(np.asarray(mesh.vertices), np.asarray(mesh.faces), None, max_faces=6000)
            tri = v[f] * 1000.0
            n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            nn = np.linalg.norm(n, axis=1, keepdims=True)
            nn[nn == 0] = 1
            shade = 0.45 + 0.5 * np.clip((n / nn) @ np.array([0.3, -0.5, 0.8]), 0, 1)
            cols = np.column_stack([0.55 * shade, 0.60 * shade, 0.68 * shade, np.ones_like(shade)])
            ax.add_collection3d(Poly3DCollection(tri, facecolors=cols, edgecolors="none"))
            lo, hi = tri.reshape(-1, 3).min(axis=0), tri.reshape(-1, 3).max(axis=0)
            drawn = True
        except Exception:
            drawn = False
    if not drawn:
        pts = []
        for k, xy in paths:
            if len(xy) < 2:
                continue
            z = zk.get(k, 0.0) * 1000.0
            ax.plot(xy[:, 0] * 1000.0, xy[:, 1] * 1000.0, np.full(len(xy), z), lw=0.6,
                    color=STATUS[sev.get(k, "none")])
            pts.append(np.column_stack([xy * 1000.0, np.full(len(xy), z)]))
        if drops:
            d = np.array([(x * 1000.0, y * 1000.0, zk.get(k, 0.0) * 1000.0) for k, x, y, _r in drops])
            ax.scatter(d[:, 0], d[:, 1], d[:, 2], s=1.5, c=[STATUS[sev.get(k, "none")] for k, *_ in drops],
                       depthshade=False)
            pts.append(d)
        allp = np.vstack(pts) if pts else np.zeros((1, 3))
        lo, hi = allp.min(axis=0), allp.max(axis=0)
    xy = max(float(hi[0] - lo[0]), float(hi[1] - lo[1]), 1e-6)
    c = (lo + hi) / 2.0
    ax.set_xlim(c[0] - xy / 2, c[0] + xy / 2)
    ax.set_ylim(c[1] - xy / 2, c[1] + xy / 2)
    zt = max(float(hi[2]), 1e-6)
    ax.set_zlim(0.0, zt)
    try:                                      # true proportions; a flat part's height drawn at least 25 % (said)
        ax.set_box_aspect((1, 1, max(zt / xy, 0.25)))
    except Exception:
        pass
    if zt / xy < 0.25:
        ax.text2D(0.02, 0.02, f"height ×{0.25 * xy / zt:.0f} for legibility", transform=ax.transAxes, fontsize=6,
                  color=MUTED)
    ax.view_init(elev=26, azim=-58)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.label.set_size(7)
    ax.tick_params(labelsize=6, colors=MUTED)
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_zlabel("z (µm)")
    ax.set_title("Model (iso)" + (" — the design's mesh" if drawn else " — the printed paths, by layer status"),
                 fontsize=8, color=INK_TEXT)
    fig.subplots_adjust(left=0.0, right=0.95, bottom=0.04, top=0.92)
    out["iso"] = png(fig)
    # ---- top
    fig = Figure(figsize=(4.0, 3.6))
    ax = fig.add_subplot(111)
    for k, xy in paths:
        if len(xy) >= 2:
            ax.plot(xy[:, 0] * 1000.0, xy[:, 1] * 1000.0, lw=0.5, color=STATUS[sev.get(k, "none")], alpha=0.85)
    if drops:                                # each pillar drop at its own size (ArcR), not a marker
        from matplotlib.collections import EllipseCollection
        d = np.array([(x * 1000.0, y * 1000.0) for _k, x, y, _r in drops])
        dia = np.array([2.0 * r * 1000.0 for *_xy, r in drops])
        ax.add_collection(EllipseCollection(dia, dia, np.zeros(len(dia)), units="xy", offsets=d,
                                            offset_transform=ax.transData, facecolors="none", linewidths=0.4,
                                            edgecolors=[STATUS[sev.get(k, "none")] for k, *_ in drops]))
        ax.update_datalim(np.vstack([d - dia[:, None] / 2, d + dia[:, None] / 2]))
        ax.autoscale_view()
    ax.set_aspect("equal", adjustable="datalim")
    ax.tick_params(labelsize=6, colors=MUTED)
    ax.set_xlabel("x (µm)", fontsize=7)
    ax.set_ylabel("y (µm)", fontsize=7)
    ax.set_title("Top view — every layer, coloured by its status", fontsize=8, color=INK_TEXT)
    for s_ in ax.spines.values():
        s_.set_color(RULE)
    fig.tight_layout()
    out["top"] = png(fig)
    # ---- the status strip
    from ..preview.frames import status_ranks, strip_bins
    ranks = status_ranks(inp.statuses, plan.n_layers)
    fig = Figure(figsize=(7.2, 0.85))
    ax = fig.add_axes((0.02, 0.42, 0.96, 0.4))
    if len(ranks):
        bins = strip_bins(ranks, 600)
        rgb = [matplotlib.colors.to_rgb(STATUS["fail" if r == 2 else "warn" if r == 1 else "ok" if r == 0
                                              else "none"]) for r in bins]
        ax.imshow(np.array([rgb]), aspect="auto", interpolation="nearest",
                  extent=(0, len(ranks), 0, 1))
        ticks = sorted({int(round(t * (len(ranks) - 1) / 4)) for t in range(5)})
        ax.set_xticks([t + 0.5 for t in ticks])
        ax.set_xticklabels([f"layer {t:,}" for t in ticks], fontsize=6, color=MUTED)   # v1.6 work-package: not "k"
    ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(False)
    fig.text(0.02, 0.88, "Layer status strip (green ok · amber warn · red fail — each bin shows its worst layer)",
             fontsize=7, color=INK_TEXT)
    out["strip"] = png(fig)
    return out


# --------------------------------------------------------------------------- #
# the text
# --------------------------------------------------------------------------- #
def profile_rows(prof) -> list[tuple[str, str, str, str]]:
    """[(label, value, tag, source)] of the active profile, each value with the settings panel's provenance."""
    rows = []
    for f in H.PROFILE_WIDGET_FIELDS:
        v = getattr(prof, f, None)
        lab = H.FIELD_LABELS.get(f, f)
        unit = "°" if f.endswith("_deg") else " mm/s" if f.endswith("_mm_s") else " s" if f.endswith("_s") else \
            "" if f == "focus_ratio" else " µm"
        if v is None:
            val = "auto" if f in ("pillar_max_diam_um", "line_width_um") else "—"
        else:
            val = f"{float(v):g}{unit}"
        try:
            tags = ", ".join(t for t, _s in A.field_tags(prof, f)) or "preset"
            src = A.prov_source(prof, f)
        except Exception:
            tags, src = "", ""
        rows.append((lab, val, tags, src))
    return rows


def profile_line(prof) -> str:
    from .optimizer import profile_line as pl
    return "Process profile: " + pl(getattr(prof, "nozzle_um", None), prof)


def sha256(p: Path) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()
    except OSError:
        return None


def runsheet(inp: ReportInput) -> str:
    plan = inp.plan
    if plan.n_layers < 2 or not (plan.columns or plan.paths):
        return "single-layer or empty plan — bands not applicable"
    n, sp, dr, zr = inp.bands or (min(4, int(plan.n_layers)), "", "", True)
    try:
        bb = H.build_bands(plan, inp.summary, int(n), sp, dr, bool(zr), with_dxf=False)
        return bb.runsheet or ("; ".join(bb.errors) or "no run sheet")
    except Exception as exc:                              # the report still writes: the reason instead
        return f"run sheet unavailable ({exc.__class__.__name__}: {exc})"


def _md_to_plain(md: str) -> str:
    return re.sub(r"[*`#]", "", md)


def build_html(inp: ReportInput, *, version: Optional[str] = None) -> str:
    """The report as HTML for QTextDocument (images referenced as img://iso, img://top, img://strip)."""
    from .. import __version__ as ver
    plan = inp.plan
    prof = plan.profile
    when = inp.when or dt.datetime.now().astimezone()
    v = version or ver
    css = (f"body {{ color: {INK_TEXT}; font-family: 'Open Sans', sans-serif; font-size: 9pt; }}"
           f"h1 {{ font-size: 17pt; margin: 0; }} h2 {{ font-size: 11.5pt; margin-top: 14px; margin-bottom: 4px;"
           f" border-bottom: 1px solid {RULE}; }} .muted {{ color: {MUTED}; }} .mono {{ font-family: 'Source Code Pro',"
           f" monospace; font-size: 8pt; }} td {{ padding: 2px 6px 2px 0; vertical-align: top; }}"
           f" th {{ text-align: left; color: {MUTED}; font-weight: normal; padding-right: 6px; }}")
    h = [f"<html><head><style>{css}</style></head><body>"]
    h.append(f"<h1>{esc(plan.name)}</h1>")
    h.append(f"<p class='muted'>Print report · {esc(when.strftime('%Y-%m-%d %H:%M'))} · ajslice {esc(v)} · "
             f"{'sliced from ' + esc(inp.source) if inp.source else ('generated: ' + esc(plan.name))}</p>")
    # views
    h.append("<h2>Design views</h2>")
    h.append("<table><tr><td><img src='img://iso' width='330'></td><td><img src='img://top' width='290'></td></tr>"
             "</table><img src='img://strip' width='620'>")
    # profile
    h.append("<h2>Active process profile</h2>")
    h.append(f"<p><b>{esc(profile_line(prof))}</b> — {esc(getattr(prof, 'preset_label', '') or '')}</p>")
    h.append("<table><tr><th>value</th><th></th><th>provenance</th><th>source</th></tr>")
    for lab, val, tags, src in profile_rows(prof):
        h.append(f"<tr><td>{esc(lab)}</td><td class='mono'>{esc(val)}</td><td>{esc(tags)}</td>"
                 f"<td class='muted'>{esc(src[:220])}</td></tr>")
    h.append("</table>")
    h.append("<p class='muted'>" + "<br>".join(esc(x) for x in prof.provenance_lines()) + "</p>")
    # flags in plain words
    h.append("<h2>What the checks say</h2>")
    try:
        verdict = A.verdict_for(plan, inp.summary, inp.statuses, inp.ranges, inp.lean,
                                stl_mode=inp.kind == "stl")
        head = verdict.plain_headline or re.sub(r"<[^>]+>", "", str(verdict.headline or ""))
        h.append(f"<p><b>{esc(head or '')}</b></p>")
        lines = A.plain_lines(plan, inp.summary, inp.statuses, inp.ranges)
        if lines:
            h.append("<ul>" + "".join(f"<li><b>{esc(ln.severity.upper())}</b> — {esc(ln.sentence)}</li>"
                                      for ln in lines) + "</ul>")
        else:
            h.append("<p>No failing or warning layers.</p>")
    except Exception as exc:
        h.append(f"<p class='muted'>The verdict could not be summarised ({esc(exc)}).</p>")
    # features, time, run sheet
    h.append("<h2>Features, print time, run sheet</h2>")
    feats = inp.summary.get("predicted_features", plan.predicted_features()) if isinstance(inp.summary, dict) else \
        plan.predicted_features()
    tt = A.print_time_tile(inp.summary or {}, plan.predicted_features() == 0)
    h.append(f"<p>{int(feats):,} features (ours) · {plan.n_layers:,} layers · {plan.passes} pass(es) · predicted print "
             f"time {esc(tt.value if tt else '—')} (ours)</p>")
    if tt and tt.help:
        h.append(f"<p class='muted'>{esc(tt.help)}</p>")
    h.append("<p class='muted'>The band run sheet (the export's band inputs; 4 bands when not exported):</p>")
    h.append("<div class='mono' style='white-space: pre-wrap;'>" + esc(_md_to_plain(runsheet(inp))) + "</div>")
    # optimized
    if inp.optimized:
        h.append(optimized_html(inp.optimized))
    # electrode
    h.append("<h2>Electrode metrics (ours)</h2>")
    h.append(electrode_html(inp.electrode, inp.ink))
    # files
    h.append("<h2>Files</h2>")
    if inp.files:
        h.append("<table><tr><th>file</th><th>SHA-256</th><th>bytes</th></tr>")
        for f in inp.files:
            p = Path(f)
            if p.is_file():
                h.append(f"<tr><td class='mono'>{esc(p.name)}</td><td class='mono'>{esc(sha256(p))}</td>"
                         f"<td class='mono'>{p.stat().st_size:,}</td></tr>")
        h.append("</table>")
        h.append(f"<p class='muted'>Folder: {esc(Path(inp.files[0]).parent)}</p>")
    else:
        h.append("<p>Not exported yet — Export writes the .lsp (and this report, when ticked) with their hashes.</p>")
    # the print record
    h.append("<h2>Print record</h2>")
    if inp.pending is not None:
        logged = []
        try:
            import json
            d = json.loads(Path(inp.pending).read_text(encoding="utf-8"))
            logged = [x.get("print_id") for x in (d.get("logged") or [])]
        except Exception:
            pass
        h.append(f"<p>Print record: {', '.join(esc(x) for x in logged) + ' (logged)' if logged else 'not logged yet'}"
                 f" — pending record {esc(Path(inp.pending).name)}; the print_id (P-YYYY-MM-DD-NN) is assigned when "
                 "you log the print (Log this print…).</p>")
    else:
        h.append("<p>Print record: not logged yet — no pending record (Export writes &lt;name&gt;.print_record.json "
                 "next to the .lsp).</p>")
    h.append(f"<p class='muted'>Every number marked (ours) is ajslice's own calculation; [ASSUMED] and [VERIFY] mark "
             f"values to check. Generated {esc(when.isoformat(timespec='seconds'))}.</p>")
    h.append("</body></html>")
    return "".join(h)


def optimized_html(o: dict) -> str:
    from . import design as D
    from .optimizer import changes_rationale, score_lines
    cand = o.get("candidate")
    h = ["<h2>Optimized design</h2>"]
    lab = o.get("label") or (D.design_label(cand) if cand is not None else "") or o.get("name", "")
    h.append(f"<p><b>{esc(lab)}</b> ({esc(o.get('name', ''))})"
             + (" — not saved before this export" if o.get("unsaved") else "") + "</p>")
    if cand is not None:
        r = changes_rationale(cand)
        h.append("<p>What changed:</p><ul>" + "".join(f"<li>{esc(k)}: {esc(v)}</li>" for k, v in r.rows) + "</ul>")
        h.append("<p>Scores (ours): " + " · ".join(esc(t) for _s, t in score_lines(getattr(cand, "metrics", None)))
                 + "</p>")
        links = []
        try:
            links = D.links_of(cand)
        except Exception:
            links = []
        if links:
            h.append("<ul>" + "".join(f"<li>{esc(getattr(li, 'label', ''))}: {esc(getattr(li, 'text', li))}</li>"
                                      for li in links[:12]) + "</ul>")
    return "".join(h)


def electrode_html(m: Optional[dict], ink: dict) -> str:
    from .electrode_card import MISSING_TEXT, row_values
    if not m:
        return "<p class='muted'>Not computed.</p>"
    if m.get("error"):
        return f"<p class='muted'>Not computed ({esc(m['error'])}).</p>"
    rows = row_values(m)
    name = (ink or {}).get("name") or (ink or {}).get("ink_id")
    h = [f"<p>Ink: {esc(name) if name else '[MISSING] — none picked'}</p><table>"]
    for lab, val, basis in rows:
        h.append(f"<tr><td>{esc(lab)}</td><td class='mono'>{esc(val)}</td><td class='muted'>{esc(basis[:160])}</td>"
                 "</tr>")
    h.append("</table>")
    if m.get("areal_loading_mg_cm2") is None and MISSING_TEXT not in "".join(v for _l, v, _b in rows):
        h.append(f"<p>{esc(MISSING_TEXT)}</p>")
    return "".join(h)


# --------------------------------------------------------------------------- #
# the PDF
# --------------------------------------------------------------------------- #
def page_size_id():
    """Letter where the locale measures in inches (US), else A4 [ASSUMED]."""
    from PySide6.QtCore import QLocale
    from PySide6.QtGui import QPageSize
    imperial = QLocale.system().measurementSystem() == QLocale.MeasurementSystem.ImperialUSSystem
    return QPageSize.PageSizeId.Letter if imperial else QPageSize.PageSizeId.A4


def document(html_text: str, images: dict):
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QImage, QTextDocument
    doc = QTextDocument()
    for name, data in (images or {}).items():
        img = QImage()
        img.loadFromData(data)
        doc.addResource(QTextDocument.ResourceType.ImageResource, QUrl(f"img://{name}"), img)
    doc.setHtml(html_text)
    return doc


def print_pdf(doc, path: Path, title: str = "") -> int:
    """`doc` → a PDF at `path` (QPdfWriter, 10 mm margins); returns the page count."""
    from PySide6.QtCore import QMarginsF
    from PySide6.QtGui import QPageLayout, QPageSize, QPdfWriter
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w = QPdfWriter(str(path))
    w.setPageSize(QPageSize(page_size_id()))
    w.setPageMargins(QMarginsF(12, 12, 12, 12), QPageLayout.Unit.Millimeter)
    w.setResolution(110)
    w.setTitle(title)
    w.setCreator("ajslice")
    doc.print_(w)
    del w
    return count_pages(path)


def count_pages(path: Path) -> int:
    data = Path(path).read_bytes()
    return len(re.findall(rb"/Type\s*/Page(?![s\w])", data))


def write_report(path: Path, inp: ReportInput, *, images: Optional[dict] = None) -> ReportResult:
    """The report PDF at `path` (the pictures drawn here unless given — `view_pngs` in a worker first)."""
    imgs = images if images is not None else view_pngs(inp)
    text_html = build_html(inp)
    doc = document(text_html, imgs)
    pages = print_pdf(doc, Path(path), title=f"{inp.plan.name} — ajslice print report")
    return ReportResult(Path(path), pages, text_html, doc.toPlainText())


def report_name(plan) -> str:
    return f"{plan.name}_report.pdf"


__all__ = ["ReportInput", "ReportResult", "view_pngs", "build_html", "write_report", "profile_rows", "profile_line",
           "page_size_id", "count_pages", "report_name", "document", "print_pdf"]
