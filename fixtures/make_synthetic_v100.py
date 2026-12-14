#!/usr/bin/env python3
"""
fixtures/make_synthetic_v100.py — the v1.0 optimizer's SYNTHETIC test meshes (fixtures/optimizer/synthetic/).

Purpose   Analytically known shapes for the v1.0 shape optimizer (docs/PLAN_v1.0.md §5). TEST FIXTURES, not data:
          never a print, never a measurement (CLAUDE.md §4). Every file has the SYNTH_ prefix and the STL header
          "SYNTHETIC TEST FIXTURE"; MANIFEST.json lists the construction, dimensions, what the optimizer should do and
          the SHA-256 (is_synthetic = true).
Units     mm "as loaded", like an ordinary STL; the tests scale them into the target envelope (~0.5 mm tall,
          ≤ 8 mm wide — process rule) with the 300-LFP preset (critical 55° [ASSUMED]).
Usage     python3 fixtures/make_synthetic_v100.py [--out DIR] [--overwrite]      (deterministic bytes)
Shapes (parent, 2026-10-31) — each stands in for one of user/process test models without copying it:
  * SYNTH_scalloped_cup   — the trashbin case: a thin-walled cup whose rim radius is r(θ) = 10 + 1·cos(24θ) mm, wall
    0.6 mm, 20 mm tall, 1 mm floor. At ~0.5 mm tall the 24 scallops are ~65 µm apart: F1 must rebuild FEWER, larger
    scallops that stay visible (not a smooth cylinder).
  * SYNTH_hex_lattice_disc — the coaster case: a hexagon (circumradius 20 mm, 2 mm thick) with a hex grid of Ø 1.9 mm
    holes at 2 mm pitch (0.1 mm struts). At 8 mm wide the struts are 20 µm (< min trace): F2 must offer
    "utilization" (fewer, larger cells, thick struts) and "fine" (more, smaller cells at 1 trace), keeping the hex.
  * SYNTH_mushroom        — the Benchy-hull case: a Ø 6 mm stem 10 mm tall under a Ø 20 mm cap 4 mm thick (a flat
    90° overhang). G1 must widen the stem into a 55° skirt that reaches the cap.
  * SYNTH_truss_tower     — the Eiffel case: 4 thin legs (Ø 1 mm) from a 20 mm square to a 6 mm square at 40 mm, X
    braces (Ø 0.6 mm) at three levels, an 8 × 8 × 1 mm platform, and a spire tapering Ø 2 → 0.4 mm over 15 mm.
    G3 must make solid legs at the critical angle and a tapered pillar spire, deleting no leg.
  * SYNTH_link_pair       — the articulated case: two separate bodies interlocked through a bridge: body A (10 × 6
    × 3 mm) carries two posts + a beam whose underside is a flat overhang; body B's tongue passes under the beam with
    0.5 mm side / 0.8 mm top clearance. G5 must keep TWO bodies, replace the bridge by a printable chevron arch, and
    keep them apart at every layer.
  * SYNTH_hull            — a boat-like hull: a loft from a 26 × 2 mm keel to a 30 × 18 mm deck over 8 mm (sides
    at 45° from the substrate — below 55°) + a 1 mm deck lip + a cabin box. G1 widens the hull below; G4 can
    low-poly it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import trimesh
import manifold3d as M
from shapely.geometry import Point, Polygon

HEADER = b"SYNTHETIC TEST FIXTURE - ajslice v1.0 optimizer - not data"


def _to_manifold(m: trimesh.Trimesh) -> M.Manifold:
    return M.Manifold(M.Mesh(vert_properties=np.asarray(m.vertices, dtype=np.float32),
                             tri_verts=np.asarray(m.faces, dtype=np.uint32)))


def _to_trimesh(m: M.Manifold) -> trimesh.Trimesh:
    mm = m.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(mm.vert_properties)[:, :3], faces=np.asarray(mm.tri_verts), process=True)


def _extrude(poly: Polygon, h: float, z0: float = 0.0) -> M.Manifold:
    cs = M.CrossSection([list(poly.exterior.coords)[:-1]] + [list(i.coords)[:-1] for i in poly.interiors],
                        M.FillRule.EvenOdd)
    return M.Manifold.extrude(cs, h).translate((0.0, 0.0, z0))


def _rod(a, b, r: float, seg: int = 16) -> M.Manifold:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return _to_manifold(trimesh.creation.cylinder(radius=r, segment=np.array([a, b]), sections=seg))


def scalloped_cup() -> trimesh.Trimesh:
    th = np.linspace(0, 2 * math.pi, 24 * 16, endpoint=False)
    r = 10.0 + 1.0 * np.cos(24 * th)
    outer = Polygon(np.c_[r * np.cos(th), r * np.sin(th)])
    inner = outer.buffer(-0.6, join_style="mitre")
    wall = _extrude(outer.difference(inner), 20.0)
    floor = _extrude(outer, 1.0)
    return _to_trimesh(wall + floor)


def hex_lattice_disc() -> trimesh.Trimesh:
    R = 20.0
    hexo = Polygon([(R * math.cos(math.radians(60 * i)), R * math.sin(math.radians(60 * i))) for i in range(6)])
    holes = []
    pitch = 2.0
    for j in range(-30, 31):
        for i in range(-30, 31):
            x = i * pitch + (j % 2) * pitch / 2.0
            y = j * pitch * math.sqrt(3) / 2.0
            c = Point(x, y).buffer(0.95, quad_segs=4)
            if hexo.buffer(-1.5).contains(c):
                holes.append(c)
    body = hexo
    for c in holes:
        body = body.difference(c)
    return _to_trimesh(_extrude(body, 2.0))


def mushroom() -> trimesh.Trimesh:
    stem = _extrude(Point(0, 0).buffer(3.0, quad_segs=32), 10.0)
    cap = _extrude(Point(0, 0).buffer(10.0, quad_segs=48), 4.0, 10.0)
    return _to_trimesh(stem + cap)


def truss_tower() -> trimesh.Trimesh:
    H = 40.0
    base = [(-10, -10), (10, -10), (10, 10), (-10, 10)]
    top = [(-3, -3), (3, -3), (3, 3), (-3, 3)]
    parts = []
    for (bx, by), (tx, ty) in zip(base, top):
        parts.append(_rod((bx, by, 0.0), (tx, ty, H), 0.5))
    for zf in (0.25, 0.5, 0.75):
        pts = [((1 - zf) * bx + zf * tx, (1 - zf) * by + zf * ty, zf * H) for (bx, by), (tx, ty) in zip(base, top)]
        nxt = [((1 - zf - 0.15) * bx + (zf + 0.15) * tx, (1 - zf - 0.15) * by + (zf + 0.15) * ty, (zf + 0.15) * H)
               for (bx, by), (tx, ty) in zip(base, top)]
        for i in range(4):
            j = (i + 1) % 4
            parts.append(_rod(pts[i], nxt[j], 0.3))
            parts.append(_rod(pts[j], nxt[i], 0.3))
    parts.append(_extrude(Polygon([(-4, -4), (4, -4), (4, 4), (-4, 4)]), 1.0, H))
    spire = trimesh.creation.cone(radius=1.0, height=15.0, sections=24)
    spire.apply_translation((0, 0, H + 1.0))
    parts.append(_to_manifold(spire))
    out = parts[0]
    for p in parts[1:]:
        out = out + p
    return _to_trimesh(out)


def link_pair() -> trimesh.Trimesh:
    box = lambda x0, x1, y0, y1, z0, z1: _extrude(Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]), z1 - z0, z0)
    a = (box(0, 6, 0, 6, 0, 3) + box(6, 9, 0, 1.5, 0, 3) + box(6, 9, 4.5, 6, 0, 3)     # body + two side walls
         + box(8, 9, 1.5, 4.5, 2.0, 3))                                                 # the beam (flat underside)
    b = box(12, 22, 0, 6, 0, 3) + box(7.0, 12, 2.0, 4.0, 0, 1.2)                        # body + tongue
    # clearances: tongue (y 2–4) to the side walls (y ≤ 1.5 / ≥ 4.5) = 0.5 mm; tongue top 1.2 to the beam underside
    # 2.0 = 0.8 mm; tongue tip x 7.0 to body A's face x 6 = 1.0 mm; walls end x 9 to body B x 12 = 3 mm
    return _to_trimesh(a + b)


def hull() -> trimesh.Trimesh:
    keel = [(-13, -1, 0), (13, -1, 0), (13, 1, 0), (-13, 1, 0)]
    deck = [(-15, -9, 8), (11, -9, 8), (15, 0, 8), (11, 9, 8), (-15, 9, 8)]
    body = _to_manifold(trimesh.convex.convex_hull(np.array(keel + deck, float)))
    lip = _extrude(Polygon([(-16, -10), (11.5, -10), (16, 0), (11.5, 10), (-16, 10)]), 1.0, 8.0)
    cabin = _extrude(Polygon([(-8, -5), (2, -5), (2, 5), (-8, 5)]), 5.0, 9.0)
    return _to_trimesh(body + lip + cabin)


SHAPES = {
    "SYNTH_scalloped_cup": (scalloped_cup, "thin cup, rim r(θ) = 10 + cos(24θ) mm, wall 0.6, 20 tall, 1 mm floor",
                            "F1 contour_harmonics: fewer, larger scallops stay visible at ~0.5 mm tall"),
    "SYNTH_hex_lattice_disc": (hex_lattice_disc, "hexagon R 20 mm × 2 mm, hex grid of Ø 1.9 holes at 2 mm pitch",
                               "F2 lattice_coarsen: utilization (fewer cells, thick struts) and fine variants"),
    "SYNTH_mushroom": (mushroom, "Ø 6 × 10 mm stem under a Ø 20 × 4 mm cap (flat overhang)",
                       "G1 widen_below: a 55° skirt from the stem to the cap"),
    "SYNTH_truss_tower": (truss_tower, "4 Ø 1 legs 20 → 6 mm square over 40 mm, X braces, platform, Ø 2 → 0 spire",
                          "G3 abstract_members: solid legs at θc + a tapered pillar spire; no leg deleted"),
    "SYNTH_link_pair": (link_pair, "two separate bodies: B's tongue passes under A's wall-and-beam bridge",
                        "G5 articulate_chevron: two bodies kept, a chevron arch, no contact at any layer"),
    "SYNTH_hull": (hull, "convex hull 26 × 2 keel → 30 × 18 deck over 8 mm (45° sides) + lip + cabin",
                   "G1 widen_below / G4 lowpoly_rigid"),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "optimizer" / "synthetic"))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"_doc": "SYNTHETIC TEST FIXTURES for the v1.0 shape optimizer (fixtures/make_synthetic_v100.py). Not "
                        "data, never a print. Units mm as loaded.", "files": {}}
    for name, (fn, construction, expect) in SHAPES.items():
        p = out / f"{name}.stl"
        if p.exists() and not a.overwrite:
            raise SystemExit(f"{p} exists (use --overwrite)")
        m = fn()
        data = trimesh.exchange.stl.export_stl(m)
        data = HEADER.ljust(80, b" ")[:80] + data[80:]
        p.write_bytes(data)
        manifest["files"][p.name] = dict(is_synthetic=True, construction=construction, optimizer_expectation=expect,
                                         extents_mm=[round(float(v), 4) for v in m.extents],
                                         faces=int(len(m.faces)), watertight=bool(m.is_watertight),
                                         bodies=int(len(m.split(only_watertight=False))),
                                         sha256=hashlib.sha256(data).hexdigest())
        print(f"{p.name}: {manifest['files'][p.name]['extents_mm']} mm, {len(m.faces)} faces, "
              f"watertight {m.is_watertight}, bodies {manifest['files'][p.name]['bodies']}")
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
