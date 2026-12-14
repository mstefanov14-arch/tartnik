"""
Blind QA (v1.0) — shared helpers for the test_v10_* acceptance tests.  No tests live here.

Written by the blind QA agent from docs/PLAN_v1.0.md (§0 Mike's words, §2 defaults, §3 workstreams, §5 acceptance),
COMMON.md and the user docs only — never from the builders' reports.  The geometry here is INDEPENDENT of ajslice's
own coverage model (preview.coverage): bulge arcs are expanded by our own code, beads are buffers of the centre line
at the preset's printed width, so a test that compares the two checks the app instead of repeating it.

Test data: the committed SYNTHETIC fixtures (fixtures/synthetic, fixtures/optimizer/synthetic), the Eiffel fixture
and the generators only.  Never the third-party models of test_inputs/.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
FIX = REPO / "fixtures" / "synthetic"
OPT_FIX = REPO / "fixtures" / "optimizer" / "synthetic"
OPT_MANIFEST = json.loads((OPT_FIX / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
REF_LSP = REPO / "fixtures" / "reference_lsp"


def preset(name):
    """A preset profile by its table key ('300', '300-NMC', '300-LFP', '150')."""
    from ajslice.model import NOZZLE_PRESETS, ProcessProfile
    matches = [k for k in NOZZLE_PRESETS if str(k) == str(name)]
    if not matches:
        import pytest
        pytest.skip(f"Preset {name!r} excluded from public starter presets")
    key = matches[0]
    return ProcessProfile.from_nozzle(key)


# --------------------------------------------------------------------------- #
# our own bulge geometry (not preview.coverage / preview.frames)
# --------------------------------------------------------------------------- #
def arc_points(p0, p1, bulge: float, step_mm: float = 0.0005) -> np.ndarray:
    """Points along one LWPOLYLINE segment p0 → p1 with `bulge` (tan(sweep / 4)), spaced ≤ step_mm."""
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    c = float(np.linalg.norm(p1 - p0))
    if abs(bulge) < 1e-12 or c < 1e-15:
        n = max(2, int(math.ceil(c / step_mm)) + 1)
        return np.linspace(p0, p1, n)
    th = 4.0 * math.atan(bulge)
    r = c / (2.0 * abs(math.sin(th / 2.0)))
    mid = (p0 + p1) / 2.0
    d = (p1 - p0) / c
    nrm = np.array([-d[1], d[0]])
    s = r * math.cos(th / 2.0)
    ctr = None
    for cand in (mid + nrm * s, mid - nrm * s):
        a0 = math.atan2(p0[1] - cand[1], p0[0] - cand[0])
        e = cand + r * np.array([math.cos(a0 + th), math.sin(a0 + th)])
        if np.linalg.norm(e - p1) <= 1e-7 + 1e-6 * c:
            ctr = cand
            break
    assert ctr is not None, "bulge arc centre not found"
    a0 = math.atan2(p0[1] - ctr[1], p0[0] - ctr[0])
    n = max(3, int(math.ceil(abs(th) * r / step_mm)) + 1)
    a = a0 + np.linspace(0.0, th, n)
    return np.column_stack([ctr[0] + r * np.cos(a), ctr[1] + r * np.sin(a)])


def path_points(vertices, bulges, closed: bool = False, step_mm: float = 0.0005) -> np.ndarray:
    v = [tuple(map(float, q)) for q in vertices]
    b = list(bulges or []) + [0.0] * len(v)
    segs = list(range(len(v) - 1)) + ([len(v) - 1] if closed and len(v) > 1 else [])
    out = []
    for i in segs:
        q = arc_points(v[i], v[(i + 1) % len(v)], float(b[i]), step_mm)
        out.append(q if not out else q[1:])
    return np.vstack(out) if out else np.asarray(v, float).reshape(-1, 2)


def feature_points(pf, step_mm: float = 0.0005) -> np.ndarray:
    return path_points(pf.vertices, pf.bulges, pf.closed, step_mm)


def bead_union(plan, k: int, *, width_of=None, step_mm: float = 0.002):
    """Our own deposited area of layer k: every path's centre line buffered by half its printed width (default: the
    preset width table at the number of layers on which that same path was printed up to k, as the module docs of
    preview.coverage state the model), every pillar drop a disc of its radius."""
    import shapely
    from shapely.geometry import LineString, Point
    prof = plan.profile
    stacks: dict = {}
    for pf in plan.paths:
        key = (pf.closed, tuple(map(tuple, np.round(np.asarray(pf.vertices, float), 7))))
        stacks.setdefault(key, []).append(int(pf.k))
    geoms = []
    for pf in plan.paths:
        if int(pf.k) != int(k):
            continue
        if width_of is not None:
            w = width_of(pf)
        else:
            key = (pf.closed, tuple(map(tuple, np.round(np.asarray(pf.vertices, float), 7))))
            n = sum(1 for kk in stacks[key] if kk <= k) if not plan.layers else int(k) + 1
            n += (max(1, int(plan.passes)) - 1) * (len(stacks[key]) if not plan.layers else plan.n_layers)
            w = prof.line_width_at_um(n) / 1000.0
        pts = feature_points(pf, step_mm)
        geoms.append(LineString(pts).buffer(w / 2.0, quad_segs=16) if len(pts) > 1 else
                     Point(*pts[0]).buffer(w / 2.0, quad_segs=16))
    for col in plan.columns:
        xy = col.center_at(k)
        if xy is not None:
            geoms.append(Point(*xy).buffer(col.radius_mm, quad_segs=16))
    return shapely.union_all(geoms) if geoms else shapely.geometry.GeometryCollection()


def coverage_of(design, deposited, line_width_mm: float) -> tuple[float, float]:
    """(covered share of `design`, largest gap Ø µm) with gaps below (L/4)² ignored (PLAN §3 B)."""
    import shapely
    if design.is_empty:
        return 1.0, 0.0
    cov = design.intersection(deposited).area / design.area
    gaps = design.difference(deposited)
    polys = [g for g in getattr(gaps, "geoms", [gaps]) if g.geom_type == "Polygon" and g.area > (line_width_mm / 4) ** 2]
    gmax = max((2.0 * shapely.maximum_inscribed_circle(g, 0.0002).length for g in polys), default=0.0)
    return float(cov), float(gmax * 1000.0)


# --------------------------------------------------------------------------- #
# the emitted .lsp, parsed (our own reader)
# --------------------------------------------------------------------------- #
def lsp_layer_entities(text: str, k: int) -> list[tuple[str, tuple]]:
    """[(kind, first point mm)] of the entities of layer k in FILE order ("; k=K" blocks): LWPOLYLINE → its first
    vertex, Arc → its centre."""
    import re
    out, cur, on = [], None, False
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        m = re.match(r"\s*;\s*k=(\d+)\s*$", ln)
        if m:
            on = int(m.group(1)) == int(k)
        elif "repeat passes" in ln:
            on = False
        elif on and '(cons 0 "LWPOLYLINE")' in ln:
            j = i
            while j < len(lines) and "(cons 10 (list" not in lines[j]:
                j += 1
            mm = re.search(r"\(cons 10 \(list\s+([-\d.]+)\s+([-\d.]+)\)\)", lines[j])
            out.append(("path", (float(mm.group(1)), float(mm.group(2)))))
            i = j
        elif on and '(cons 0 "Arc")' in ln:
            mm = re.search(r"\(cons 10 \(list ([-\d.]+) ([-\d.]+) 0\)\)", ln)
            out.append(("drop", (float(mm.group(1)), float(mm.group(2)))))
        i += 1
    return out


def cli(*args, cwd: Path = REPO, timeout: int = 1800, env=None) -> subprocess.CompletedProcess:
    import os
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.run([sys.executable, "-m", "ajslice.cli", *map(str, args)], cwd=str(cwd), capture_output=True,
                          text=True, timeout=timeout, env=e)
