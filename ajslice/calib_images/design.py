"""
ajslice.calib_images.design — the coupon's feature map (which feature is where, design mm) for registration.

Sources: the coupon `.lsp` ajslice wrote (parsed: layer names CAL_* / JC_*, Arcs and LWPOLYLINEs, the `; k=` layer
comments) — the printed coupon of 2026-10-28 is the v0.5.2 layout trimmed to 100 layers, NOT today's layout, so the
.lsp is the truth; or `design="auto"`: today's `calibration.coupon(...)` / `joint_coupon.joint_coupon(...)` layout.

Feature ids follow the measurement sheet.  Their numbering depends on the coupon version: v0.5.2 numbered the lines
L1–L3 from the BOTTOM (y = 0, 0.25, 0.5 mm); v0.7+ numbers them from the top of the line row.  `parse_lsp` reads the
version from the header ("Calibration coupon (ajslice v0.5.2)") and falls back to the layout.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import OrderedDict
from pathlib import Path
from typing import Optional, Union

from .types import DesignFeature, FeatureMap

_NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
_RE_K = re.compile(r";\s*k\s*=\s*(\d+)")
_RE_LAYER = re.compile(r'\(command\s+"\._-layer"\s+"_s"\s+"([^"]+)"')
_RE_ARC = re.compile(r'\(cons 0 "Arc"\)\s*\(cons 10 \(list (' + _NUM + r') (' + _NUM + r')[^)]*\)\)\s*\(cons 40 ('
                     + _NUM + r')\)')
_RE_VERT = re.compile(r"\(cons 10 \(list (" + _NUM + r") (" + _NUM + r")\)\)\s*\(cons 42 (" + _NUM + r")\)")
_RE_LH = re.compile(r"layer height\s+(" + _NUM + r")\s*um", re.I)
_RE_LW = re.compile(r"line_width_um\s*=\s*(" + _NUM + r")", re.I)
_RE_VER = re.compile(r"Calibration coupon \(ajslice v(\d+\.\d+(?:\.\d+)?)\)", re.I)


def _parse_entities(text: str) -> tuple[list, dict]:
    """[(k, layer, kind, data)] in file order + header facts.  kind "arc": (x, y, r); "poly": [(x, y, bulge)]."""
    ents = []
    k, layer = 0, ""
    lines = text.splitlines()
    i = 0
    header = []
    while i < len(lines):
        ln = lines[i]
        if ln.startswith(";") and not ents:
            header.append(ln)
        m = _RE_K.match(ln.strip())
        if m:
            k = int(m.group(1))
            i += 1
            continue
        m = _RE_LAYER.search(ln)
        if m:
            layer = m.group(1)
        if '(cons 0 "Arc")' in ln:
            m = _RE_ARC.search(ln)
            if m:
                ents.append((k, layer, "arc", (float(m.group(1)), float(m.group(2)), float(m.group(3)))))
        elif '"LWPOLYLINE"' in ln:
            verts = []
            closed = False
            j = i
            while j < len(lines):
                if j > i and (lines[j].strip().startswith("(entmake") or "(command" in lines[j]):
                    j -= 1
                    break
                if "(cons 70 1)" in lines[j]:
                    closed = True
                for mv in _RE_VERT.finditer(lines[j]):
                    verts.append((float(mv.group(1)), float(mv.group(2)), float(mv.group(3))))
                if j > i and lines[j].strip() == "))":
                    break
                j += 1
            if closed and verts:
                verts.append((verts[0][0], verts[0][1], 0.0))
            ents.append((k, layer, "poly", verts))
            i = j
        i += 1
    htxt = "\n".join(header)
    facts = {}
    m = _RE_LH.search(htxt)
    if m:
        facts["layer_height_um"] = float(m.group(1))
    m = _RE_LW.search(htxt)
    if m:
        facts["line_width_um"] = float(m.group(1))
    m = _RE_VER.search(text[:20000])
    if m:
        facts["coupon_version"] = m.group(1)
    return ents, facts


def _key(verts) -> tuple:
    """A geometry key independent of the drawing direction (the nearest / chain print orders reverse lines)."""
    k = tuple((round(x, 5), round(y, 5)) for x, y, _ in verts)
    return min(k, k[::-1])


def _canon(verts) -> list:
    """The vertices in the key's direction (so equal lines drawn both ways compare equal)."""
    k = tuple((round(x, 5), round(y, 5)) for x, y, _ in verts)
    return list(verts) if k <= k[::-1] else [(x, y, 0.0) for x, y, _ in verts[::-1]]


def _bulge_polyline(verts, seg_deg: float = 10.0) -> list:
    """Vertices with bulges → a polyline (mm) with the arcs expanded."""
    pts = []
    for (x0, y0, b), (x1, y1, _) in zip(verts, verts[1:]):
        pts.append((x0, y0))
        if abs(b) > 1e-9:
            th = 4.0 * math.atan(b)
            ch = math.hypot(x1 - x0, y1 - y0)
            if ch < 1e-12:
                continue
            r = ch / (2.0 * math.sin(abs(th) / 2.0))
            mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            d = math.sqrt(max(r * r - (ch / 2.0) ** 2, 0.0))
            nx, ny = -(y1 - y0) / ch, (x1 - x0) / ch
            sgn = 1.0 if (b > 0) == (abs(th) < math.pi) else -1.0
            cx, cy = mx + sgn * nx * d, my + sgn * ny * d
            a0, a1 = math.atan2(y0 - cy, x0 - cx), math.atan2(y1 - cy, x1 - cx)
            da = a1 - a0
            if b > 0 and da <= 0:
                da += 2 * math.pi
            if b < 0 and da >= 0:
                da -= 2 * math.pi
            n = max(2, int(abs(math.degrees(da)) / seg_deg))
            for t in range(1, n):
                a = a0 + da * t / n
                pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    if verts:
        pts.append((verts[-1][0], verts[-1][1]))
    return pts


def _pad_from_paths(polys) -> tuple:
    """(centre, outline radius, pitch mm or None) of one pad's layer-0 paths (outline circle + spiral)."""
    pts = [p for pl in polys for p in _bulge_polyline(pl)]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    cx, cy = (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0
    R = max(math.hypot(x - cx, y - cy) for x, y in pts)
    # spiral pitch: the radius grows by one pitch per turn — from the spiral's straight vertices (no bulge)
    pitch = None
    sp = max(polys, key=len) if polys else []
    if len(sp) > 20:
        # Archimedean spiral r = r0 + p·θ/2π: the least-squares slope of r vs the unwrapped angle over the spiral's
        # own vertices (the outline circle at r ≈ R, which may share the path, is left out)
        ang, rad, prev = [], [], None
        acc = 0.0
        for x, y, _ in sp:
            r = math.hypot(x - cx, y - cy)
            a = math.atan2(y - cy, x - cx)
            if prev is not None:
                d = (a - prev + math.pi) % (2 * math.pi) - math.pi
                acc += d
            prev = a
            if r < 0.97 * R:
                ang.append(acc)
                rad.append(r)
        if len(ang) > 10 and abs(ang[-1] - ang[0]) > math.pi:
            A = [[t, 1.0] for t in ang]
            import numpy as _np
            (k, _), *_r = _np.linalg.lstsq(_np.asarray(A), _np.asarray(rad), rcond=None)
            pitch = abs(float(k)) * 2 * math.pi
    return (cx, cy), R, pitch


def parse_lsp(path: Union[str, Path]) -> FeatureMap:
    """The feature map of an ajslice calibration coupon `.lsp` (read only).  Feature ids follow the measurement
    sheet (`calibration.sheet_rows`); the v0.5.2 order is used for the L ids of a v0.5.2 file (lines bottom → top),
    the v0.7+ order otherwise; the ladders (W / P / D) are named by their layer count, the comb by its gap, the
    sweep by its angle, as the sheet does.  A joint coupon `.lsp` (JC_* layers) is not parsed: use `design="joint"`
    (`joint_map`) with the coupon's own parameters [VERIFY]."""
    p = Path(path)
    raw = p.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    ents, facts = _parse_entities(text)
    if any(layer.startswith("JC_") for _, layer, _, _ in ents):
        raise ValueError(f"{p.name}: a joint-coupon .lsp — use design 'joint' (joint_map) with its parameters")
    lh = facts.get("layer_height_um", 2.0)
    lw = facts.get("line_width_um", 55.0)
    by_layer: dict = {}
    for k, layer, kind, data in ents:
        by_layer.setdefault(layer, []).append((k, kind, data))
    feats: list = []
    notes = []
    # lines
    L = sorted({_key(d): _canon(d) for k, kind, d in by_layer.get("CAL_L", []) if kind == "poly"}.values(),
               key=lambda v: v[0][1])
    ver = facts.get("coupon_version")
    v052 = (ver is not None and tuple(int(x) for x in ver.split(".")[:2]) < (0, 7)) if ver else (
        bool(L) and abs(L[0][0][1]) < 1e-6)
    if not v052:
        L = L[::-1]                                    # v0.7+: L1 is the top line of the row
    # the layers each line is drawn on (one; coupon revision 2: three)
    line_ks: dict = {}
    for k, kind, d in by_layer.get("CAL_L", []):
        if kind == "poly":
            line_ks.setdefault(_key(d), set()).add(k)
    for i, v in enumerate(L):
        pts = [(x, y) for x, y, _ in v]
        nk = len(line_ks.get(_key(v), ())) or 1
        feats.append(DesignFeature(f"L{i + 1}", "line", nk, ((pts[0][0] + pts[-1][0]) / 2, (pts[0][1] + pts[-1][1]) / 2),
                                   [pts], design=f"single trace, {nk} layer{'s' if nk > 1 else ''}, "
                                                 f"{math.dist(pts[0], pts[-1]):g} mm"))
    # walls (grouped by geometry, layer count = number of layers drawn)
    walls: "OrderedDict" = OrderedDict()
    for k, kind, d in by_layer.get("CAL_W", []):
        if kind == "poly":
            walls.setdefault(_key(d), [_canon(d), set()])[1].add(k)
    for d, ks in sorted(walls.values(), key=lambda t: (t[0][0][0], t[0][0][1])):
        pts = [(x, y) for x, y, _ in d]
        n = len(ks)
        feats.append(DesignFeature(f"W{n}", "wall", n, ((pts[0][0] + pts[-1][0]) / 2, (pts[0][1] + pts[-1][1]) / 2),
                                   [pts], design=f"single-trace wall, {n} layers, {math.dist(pts[0], pts[-1]):g} mm"))
    # pillars (arcs grouped by centre)
    pil: "OrderedDict" = OrderedDict()
    for k, kind, d in by_layer.get("CAL_P", []):
        if kind == "arc":
            pil.setdefault((round(d[0], 5), round(d[1], 5)), [d[2], set()])[1].add(k)
    counts: dict = {}
    for (x, y), (r, ks) in sorted(pil.items()):
        counts[len(ks)] = counts.get(len(ks), 0) + 1
    seen: dict = {}
    for (x, y), (r, ks) in sorted(pil.items()):
        n = len(ks)
        fid = f"P{n}" if counts[n] == 1 else f"P{n}" + "abcdefghij"[seen.get(n, 0)]
        seen[n] = seen.get(n, 0) + 1
        feats.append(DesignFeature(fid, "pillar", n, (x, y), [], radius_mm=r,
                                   design=f"pillar, {n} drops, ArcR {r * 1000:g} µm"))
    # pads (outline + spiral; grouped by centre of the layer-0 paths)
    groups: list = []                                  # [layer, centre, [(k, poly)]]
    for layer in ("CAL_D", "CAL_Q"):
        for k, kind, d in by_layer.get(layer, []):
            if kind != "poly" or not d:
                continue
            xs = [x for x, _, _ in d]
            ys = [y for _, y, _ in d]
            c = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
            for g in groups:
                if g[0] == layer and math.dist(g[1], c) < 0.15:
                    g[2].append((k, d))
                    break
            else:
                groups.append([layer, c, [(k, d)]])
    for layer, c, kps in sorted(groups, key=lambda g: (g[0], -g[1][1], g[1][0])):
        k0 = min(k for k, _ in kps)
        polys = [d for k, d in kps if k == k0]
        n = len({k for k, _ in kps})
        (cx, cy), R, pitch = _pad_from_paths(polys)
        if layer == "CAL_D":
            feats.append(DesignFeature(f"D{n}", "pad", n, (cx, cy), [_bulge_polyline(pl) for pl in polys],
                                       radius_mm=R, design=f"Ø{2 * R * 1000:.0f} µm spiral pad, {n} layers"
                                       + (f", {pitch * 1000:.0f} µm per turn" if pitch else ""),
                                       value=None if pitch is None else round(pitch * 1000, 1)))
        else:
            pu = round(pitch * 1000) if pitch else 0
            feats.append(DesignFeature(f"Q{pu:g}x{n}", "pitch", n, (cx, cy), [_bulge_polyline(pl) for pl in polys],
                                       radius_mm=R, design=f"Ø{2 * R * 1000:.0f} µm spiral pad, {n} layer(s), "
                                       f"{pu:g} µm per turn", value=float(pu)))
    # gap comb: lines grouped by geometry, paired by x
    gl: "OrderedDict" = OrderedDict()
    for k, kind, d in by_layer.get("CAL_G", []):
        if kind == "poly":
            gl.setdefault(_key(d), [_canon(d), set()])[1].add(k)
    glines = sorted(gl.values(), key=lambda t: (t[0][0][0], t[0][0][1]))
    used = set()
    for i, (d, ks) in enumerate(glines):
        if i in used:
            continue
        for j in range(i + 1, len(glines)):
            if j in used:
                continue
            e = glines[j][0]
            dx = e[0][0] - d[0][0]
            if abs(e[0][1] - d[0][1]) < 1e-6 and 0 < dx < 0.5:
                used.update((i, j))
                g = round(dx * 1000.0 - lw, 1)
                pa, pb = [(x, y) for x, y, _ in d], [(x, y) for x, y, _ in e]
                n = len(ks)
                feats.append(DesignFeature(f"G{g:g}", "gap", n, ((pa[0][0] + pb[0][0]) / 2, (pa[0][1] + pa[-1][1]) / 2),
                                           [pa, pb], design=f"edge gap {g:g} µm (centre {dx * 1000:g} µm)", value=g))
                break
    # angle sweep: arcs chained into columns (nearest centre of the previous layer)
    cols: list = []                                    # [[(k, x, y)], r]
    for k, kind, d in by_layer.get("CAL_A", []):
        if kind != "arc":
            continue
        x, y, r = d
        best = None
        for c in cols:
            kk, xx, yy = c[0][-1]
            if kk == k - 1 and abs(yy - y) < 1e-6 and abs(xx - x) < 0.02:
                if best is None or abs(xx - x) < abs(best[0][-1][1] - x):
                    best = c
        if best is None:
            cols.append([[(k, x, y)], r])
        else:
            best[0].append((k, x, y))
    for centers, r in sorted(cols, key=lambda c: c[0][0][1]):
        n = len(centers)
        k0, x0, y0 = centers[0]
        dx = (centers[-1][1] - x0) / max(1, centers[-1][0] - k0)
        ang = 90.0 if abs(dx) < 1e-9 else math.degrees(math.atan2(lh / 1000.0, abs(dx)))
        a = round(ang * 2) / 2.0
        feats.append(DesignFeature(f"A{a:g}", "angle", n, (x0, y0), [[(x0, y0), (centers[-1][1], y0)]], radius_mm=r,
                                   lean_dx_mm=dx, design=f"lean {a:g}° at the {lh:g} µm layer estimate "
                                   f"({abs(dx) * 1000:.4g} µm/layer)", value=a))
    # v1.6: the coupon's new rows — the wall ladder by layers, the tall gap comb, the Arc row, the ledges
    feats += _v16_features(by_layer, lw)
    # coupon revision 2: the short strokes and the lean steps
    feats += _rev2_features(by_layer, lh)
    # the mark
    for k, kind, d in by_layer.get("CAL_M", []):
        if kind == "poly":
            pts = [(x, y) for x, y, _ in d]
            feats.append(DesignFeature("M", "mark", 1, pts[1] if len(pts) == 3 else pts[0], [pts],
                                       design="L-shaped orientation mark (lower-left)"))
            break
    if not feats:
        raise ValueError(f"{p.name}: no CAL_* coupon features found (not an ajslice calibration coupon .lsp?)")
    if ver is None:
        notes.append("coupon version not in the header — the line numbering follows the layout "
                     f"({'v0.5.2: L1 at the bottom' if v052 else 'v0.7+: L1 at the top'}) [VERIFY]")
    sha = hashlib.sha256(raw).hexdigest()
    return _with_sheet(FeatureMap(name=p.stem, source=f"lsp:{p.name} (sha256 {sha[:12]}…)", features=feats, kind="coupon",
                      layer_height_um=lh, line_width_um=lw,
                      notes=notes + [f"coupon layout v{ver or ('0.5.2' if v052 else '0.7+')}; layer height {lh:g} µm, "
                                     f"line width {lw:g} µm as in the .lsp header"]))


def _v16_features(by_layer: dict, lw: float) -> list:
    """v1.6: the features of the coupon's new rows from their layers (ids, groups and points as
    `calibration.coupon` gives them): CAL_S one wall in steps (S<n> per step, n = the layers it is drawn), CAL_T line
    pairs (T<gap>, the point at the top end), CAL_R single pillars (R<ArcR um>), CAL_E walls shifted by one jut
    (E<jut>w) and pillars whose drop grows by one jut (E<jut>p)."""
    feats: list = []
    # S: each layer's polyline runs over every step still printing — by length, the shortest polyline ends the tallest
    # step and is drawn up to its top layer; each next one adds one step
    geo: "OrderedDict" = OrderedDict()
    for k, kind, d in by_layer.get("CAL_S", []):
        if kind == "poly":
            geo.setdefault(_key(d), [_canon(d), set()])[1].add(k)
    steps = sorted(geo.values(), key=lambda t: math.dist(t[0][0][:2], t[0][-1][:2]))
    x_prev = None
    for d, ks in steps:
        pts = [(x, y) for x, y, _ in d]
        x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
        lo = x0 if x_prev is None else x_prev
        n = max(ks) + 1
        feats.append(DesignFeature(f"S{n}", "ladder", n, ((lo + x1) / 2.0, pts[0][1]), [pts],
                                   design=f"wall ladder step, {n} layers"))
        x_prev = x1
    # T: line pairs, as the gap comb
    gl: "OrderedDict" = OrderedDict()
    for k, kind, d in by_layer.get("CAL_T", []):
        if kind == "poly":
            gl.setdefault(_key(d), [_canon(d), set()])[1].add(k)
    glines = sorted(gl.values(), key=lambda t: (t[0][0][0], t[0][0][1]))
    used = set()
    for i, (d, ks) in enumerate(glines):
        if i in used:
            continue
        for j in range(i + 1, len(glines)):
            e = glines[j][0]
            dx = e[0][0] - d[0][0]
            if j not in used and abs(e[0][1] - d[0][1]) < 1e-6 and 0 < dx < 0.5:
                used.update((i, j))
                g = round(dx * 1000.0 - lw, 1)
                pa, pb = [(x, y) for x, y, _ in d], [(x, y) for x, y, _ in e]
                feats.append(DesignFeature(f"T{g:g}", "tallgap", len(ks),
                                           ((pa[0][0] + pb[0][0]) / 2, max(p[1] for p in pa)), [pa, pb],
                                           design=f"edge gap {g:g} um (centre {dx * 1000:g} um), {len(ks)} layers",
                                           value=g))
                break
    # R: single pillars (arcs grouped by centre)
    pil: "OrderedDict" = OrderedDict()
    for k, kind, d in by_layer.get("CAL_R", []):
        if kind == "arc":
            pil.setdefault((round(d[0], 5), round(d[1], 5)), [d[2], set()])[1].add(k)
    for (x, y), (r, ks) in sorted(pil.items()):
        feats.append(DesignFeature(f"R{round(r * 1000, 2):g}", "pillar", len(ks), (x, y), [], radius_mm=r,
                                   design=f"single pillar, ArcR {r * 1000:g} um, {len(ks)} drops", value=r * 1000))
    # E: walls (two lines over the same x range, the upper one shifted by the jut) and pillars (the drop grows)
    walls: dict = {}
    for k, kind, d in by_layer.get("CAL_E", []):
        if kind == "poly":
            xs = (round(min(x for x, _, _ in d), 5), round(max(x for x, _, _ in d), 5))
            walls.setdefault(xs, {}).setdefault(round(d[0][1], 6), set()).add(k)
    for (x0, x1), by_y in sorted(walls.items()):
        ys = sorted(by_y, key=lambda v: min(by_y[v]))
        j = round(abs(ys[-1] - ys[0]) * 1000.0, 1)
        n = len(set().union(*by_y.values()))
        feats.append(DesignFeature(f"E{j:g}w", "ledge", n, ((x0 + x1) / 2.0, ys[0]), [[(x0, ys[0]), (x1, ys[0])]],
                                   design=f"single-trace wall, {n} layers, a {j:g} um ledge", value=j))
    cols: "OrderedDict" = OrderedDict()
    for k, kind, d in by_layer.get("CAL_E", []):
        if kind == "arc":
            cols.setdefault((round(d[0], 5), round(d[1], 5)), {})[k] = d[2]
    for (x, y), rk in sorted(cols.items()):
        ks = sorted(rk)
        j = round((rk[ks[-1]] - rk[ks[0]]) * 1000.0, 1)
        feats.append(DesignFeature(f"E{j:g}p", "pillar", len(ks), (x, y), [], radius_mm=rk[ks[0]],
                                   design=f"single pillar, {len(ks)} drops, its drop grows by {j:g} um", value=j))
    return feats


def _rev2_features(by_layer: dict, lh: float) -> list:
    """Coupon revision 2's features from their layers (ids, groups and points as `calibration.coupon(revision=2)`
    gives them): CAL_C one-trace walls (C<length um>, group "wall", n = the layers it is drawn), CAL_X leaning columns
    chained layer by layer (X<row>s<step um per layer>, group "angle"; rows numbered from the lowest y, step 0 = the
    row's vertical column; value = the angle at the header's layer height, as the generator writes it)."""
    feats: list = []
    walls: "OrderedDict" = OrderedDict()
    for k, kind, d in by_layer.get("CAL_C", []):
        if kind == "poly":
            walls.setdefault(_key(d), [_canon(d), set()])[1].add(k)
    for d, ks in sorted(walls.values(), key=lambda t: (t[0][0][0], t[0][0][1])):
        pts = [(x, y) for x, y, _ in d]
        L = round(math.dist(pts[0], pts[-1]) * 1000.0, 1)
        feats.append(DesignFeature(f"C{L:g}", "wall", len(ks), ((pts[0][0] + pts[-1][0]) / 2, (pts[0][1] + pts[-1][1]) / 2),
                                   [pts], design=f"short stroke: one-trace wall {L:g} um long, {len(ks)} layers",
                                   value=L))
    cols: list = []                                    # [[(k, x, y)], r], chained as the angle sweep's
    for k, kind, d in by_layer.get("CAL_X", []):
        if kind != "arc":
            continue
        x, y, r = d
        best = None
        for c in cols:
            kk, xx, yy = c[0][-1]
            if kk == k - 1 and abs(yy - y) < 1e-6 and abs(xx - x) < 0.02:
                if best is None or abs(xx - x) < abs(best[0][-1][1] - x):
                    best = c
        if best is None:
            cols.append([[(k, x, y)], r])
        else:
            best[0].append((k, x, y))
    row_of = {y: i + 1 for i, y in enumerate(sorted({round(c[0][0][2], 5) for c in cols}))}
    for centers, r in sorted(cols, key=lambda c: (c[0][0][2], c[0][0][1])):
        k0, x0, y0 = centers[0]
        dx = (centers[-1][1] - x0) / max(1, centers[-1][0] - k0)
        step = round(abs(dx) * 1000.0, 2) + 0.0
        ang = 90.0 if step == 0 else round(math.degrees(math.atan2(lh, step)), 2)
        row = row_of[round(y0, 5)]
        feats.append(DesignFeature(f"X{row}s{step:g}", "angle", len(centers), (x0, y0),
                                   [[(x0, y0), (centers[-1][1], y0)]], radius_mm=r, lean_dx_mm=dx,
                                   design=(f"row {row}: vertical column, {len(centers)} drops" if step == 0 else
                                           f"row {row}: pillar stepping {step:g} um per layer ({ang:g} deg at the "
                                           f"{lh:g} um layer height)"), value=ang))
    return feats


def _with_sheet(fm: FeatureMap) -> FeatureMap:
    """Attach the coupon's blank measurement-sheet rows (calibration.sheet_rows) to a coupon feature map."""
    from ..calibration import CouponFeature, sheet_rows
    cfs = [CouponFeature(f.id, f.group, int(f.n_layers), tuple(f.xy_mm), f.design, f.value) for f in fm.features]
    fm.sheet_rows = sheet_rows(cfs)
    return fm


def coupon_map(profile=None, **coupon_kw) -> FeatureMap:
    """`design auto`: today's `calibration.coupon(profile, **coupon_kw)` layout as a feature map.  `revision=2` gives
    coupon revision 2's: its short strokes (C…, walls) with their paths, and its lean-step columns (X<row>s<step>,
    group "angle") with their lean per layer and the angle at the profile's layer height as their value."""
    from ..calibration import coupon
    from ..model import ProcessProfile
    from ..preview.frames import path_polyline
    prof = profile or ProcessProfile()
    plan, cfs = coupon(prof, **coupon_kw)
    k0: dict = {}
    for pf in plan.paths:
        base = pf.id.split("_k")[0]
        if pf.k == min(k0.get(base, (pf.k, None))[0], pf.k):
            k0.setdefault(base, (pf.k, []))
            if k0[base][0] == pf.k:
                k0[base][1].append([tuple(map(float, q)) for q in path_polyline(pf)])
    colmap = {c.id: c for c in plan.columns}
    feats = []
    for f in cfs:
        paths = []
        for base, (_, pls) in k0.items():
            if base == f.id or (base.startswith(f.id) and base[len(f.id):].isalpha()):
                paths.extend(pls)
        r = None
        dx = 0.0
        if f.id in colmap:
            c = colmap[f.id]
            r = c.radius_mm
            if len(c.centers) > 1:
                dx = (c.centers[-1][1] - c.centers[0][1]) / (c.centers[-1][0] - c.centers[0][0])
                paths = [[(c.centers[0][1], c.centers[0][2]), (c.centers[-1][1], c.centers[-1][2])]]
        if f.group in ("pad", "pitch") and paths:
            pts = [q for pl in paths for q in pl]
            r = max(math.hypot(x - f.xy_mm[0], y - f.xy_mm[1]) for x, y in pts)
        xy = tuple(f.xy_mm)
        if f.group == "gap" and len(paths) >= 2:      # the sheet puts the comb's point at the top end: use the middle
            ys = [y for pl in paths for _, y in pl]
            xy = (xy[0], (min(ys) + max(ys)) / 2.0)
        feats.append(DesignFeature(f.id, f.group, f.n, xy, paths, radius_mm=r, lean_dx_mm=dx, design=f.design,
                                   value=f.value))
    return _with_sheet(FeatureMap(name=plan.name, source="calibration.coupon v1.0 defaults" + (f" {coupon_kw}" if coupon_kw else ""),
                      features=feats, kind="coupon", layer_height_um=float(prof.layer_height_um),
                      line_width_um=float(prof.line_width_mm * 1000.0), notes=["today's coupon layout (design auto) — "
                                                                      "a print of an older coupon needs its .lsp"]))


def joint_map(profile=None, **joint_kw) -> FeatureMap:
    """Today's `joint_coupon.joint_coupon(profile, **joint_kw)` layout as a feature map (kind "joint")."""
    from ..joint_coupon import joint_coupon
    from ..model import ProcessProfile
    prof = profile or ProcessProfile()
    plan, jfs = joint_coupon(prof, **joint_kw)
    paths: dict = {}
    for pf in plan.paths:
        base = pf.id.split("_k")[0]
        if pf.k == 0 or base.endswith("t"):
            paths.setdefault(base, [])
            if pf.k == min(q.k for q in plan.paths if q.id.split("_k")[0] == base) and len(paths[base]) == 0:
                paths[base].append([tuple(map(float, v)) for v in pf.vertices])
    feats = []
    for f in jfs:
        pl = [v for b, v in paths.items() if b == f.id or (b.startswith(f.id) and b[len(f.id):] in ("a", "b", "t"))]
        feats.append(DesignFeature(f.id, f.group, f.n_layers, tuple(f.xy_mm), [p for v in pl for p in v],
                                   design=f.design, value=f.gap_um))
    from ..joint_coupon import joint_sheet_rows
    return FeatureMap(name=plan.name, source="joint_coupon.joint_coupon defaults" + (f" {joint_kw}" if joint_kw else ""),
                      features=feats, kind="joint", layer_height_um=float(prof.layer_height_um),
                      line_width_um=float(prof.line_width_mm * 1000.0), sheet_rows=joint_sheet_rows(jfs))


def load_feature_map(source: Union[str, Path, None], profile=None) -> FeatureMap:
    """A `.lsp` path → parse_lsp; "auto" / None → coupon_map(profile); "auto2" → coupon revision 2's
    (coupon_map(profile, revision=2)); "joint" → joint_map(profile); a .json written by feature_map_to_dict →
    feature_map_from_dict."""
    if source is None or str(source).strip().lower() == "auto":
        return coupon_map(profile)
    if str(source).strip().lower() == "auto2":
        return coupon_map(profile, revision=2)
    if str(source).strip().lower() == "joint":
        return joint_map(profile)
    p = Path(source)
    if p.suffix.lower() == ".json":
        import json
        return feature_map_from_dict(json.loads(p.read_text(encoding="utf-8")))
    return parse_lsp(p)


def feature_map_to_dict(fm: FeatureMap) -> dict:
    return {"name": fm.name, "source": fm.source, "kind": fm.kind, "layer_height_um": fm.layer_height_um,
            "line_width_um": fm.line_width_um, "notes": list(fm.notes), "sheet_rows": [dict(r) for r in fm.sheet_rows],
            "features": [{"id": f.id, "group": f.group, "n_layers": f.n_layers, "xy_mm": list(f.xy_mm),
                          "paths_mm": [[list(p) for p in pl] for pl in f.paths_mm], "radius_mm": f.radius_mm,
                          "lean_dx_mm": f.lean_dx_mm, "design": f.design, "value": f.value} for f in fm.features]}


def feature_map_from_dict(d: dict) -> FeatureMap:
    """Inverse of `feature_map_to_dict` (provenance / GUI round trip)."""
    feats = [DesignFeature(f["id"], f["group"], int(f["n_layers"]), tuple(f["xy_mm"]),
                           [[tuple(p) for p in pl] for pl in f.get("paths_mm", [])], f.get("radius_mm"),
                           float(f.get("lean_dx_mm") or 0.0), f.get("design", ""), f.get("value"))
             for f in d["features"]]
    return FeatureMap(d.get("name", "coupon"), d.get("source", "dict"), feats, d.get("kind", "coupon"),
                      d.get("layer_height_um"), d.get("line_width_um"), list(d.get("notes", [])),
                      [dict(r) for r in d.get("sheet_rows", [])])


__all__ = ["coupon_map", "feature_map_from_dict", "feature_map_to_dict", "joint_map", "load_feature_map", "parse_lsp"]
