#!/usr/bin/env python3
"""
fixtures/make_synthetic_v160.py — the v1.6 SYNTHETIC test meshes (fixtures/synthetic_v160/).

Purpose   The outside review's models (repro/make_models.py, t07, t08; 2026-11-10), kept as fixtures so every 1.6
          package and the blind QA measure on the same shapes. TEST FIXTURES, not data: never a print, never a
          measurement (CLAUDE.md §4). Every file has the SYNTH_v160_ prefix and the STL header "SYNTHETIC TEST FIXTURE";
          MANIFEST.json lists the construction, what it tests and the SHA-256 (is_synthetic = true).
Units     mm "as loaded" for the review's shapes (the slicer scales them: e.g. bracket 300 µm, table 300, mug 400,
          vase 400, chain3 300, gear 200); the nails, the tee and the tubes are already in µm-scale mm (slice with
          scale 1).
Usage     python3 fixtures/make_synthetic_v160.py [--out DIR] [--overwrite]      (deterministic bytes)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import Point, Polygon
from trimesh.creation import box, cylinder, extrude_polygon, icosphere, torus

HEADER = b"SYNTHETIC TEST FIXTURE - ajslice v1.6 (fixtures/make_synthetic_v160.py) - not data"


def _U(*ms):
    return trimesh.boolean.union(list(ms), engine="manifold")


def _D(a, b):
    return trimesh.boolean.difference([a, b], engine="manifold")


def _at(m, x=0.0, y=0.0, z=0.0):
    m = m.copy()
    m.apply_translation([x, y, z])
    return m


def frustum_out(th: float):
    """A wall leaning OUT at θ from the substrate (an overhang of angle θ), 0.5 mm tall, base radius 0.2 mm."""
    h, r0, n = 0.5, 0.2, 96
    r1 = r0 + h / math.tan(math.radians(th))
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    v = np.vstack([np.c_[r0 * np.cos(a), r0 * np.sin(a), np.zeros(n)],
                   np.c_[r1 * np.cos(a), r1 * np.sin(a), np.full(n, h)], [[0, 0, 0], [0, 0, h]]])
    f = []
    for i in range(n):
        j = (i + 1) % n
        f += [[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]]
    m = trimesh.Trimesh(v, f, process=True)
    m.fix_normals()
    return m


def mug():
    body = _D(cylinder(radius=40, height=90, sections=64), _at(cylinder(radius=36, height=90, sections=64), z=5))
    handle = torus(major_radius=22, minor_radius=5, major_sections=48, minor_sections=16)
    handle.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    m = _U(body, _D(_at(handle, x=42), cylinder(radius=38, height=200, sections=64)))
    m.apply_translation([0, 0, -m.bounds[0, 2]])
    return m


def gear():
    pts, N = [], 16
    for i in range(N):
        for da, r in ((-0.12, 8.0), (-0.06, 10.0), (0.06, 10.0), (0.12, 8.0)):
            a = 2 * math.pi * (i / N) + da
            pts.append((r * math.cos(a), r * math.sin(a)))
    return extrude_polygon(Polygon(pts).difference(Point(0, 0).buffer(2.5, 32)), 4.0)


def bracket():
    return _U(_at(box([4, 4, 20]), z=10), _at(box([16, 4, 3]), x=10, z=18.5))


def chain3():
    links = []
    for i in range(3):
        t = torus(major_radius=10, minor_radius=2.2, major_sections=48, minor_sections=16)
        ang = math.pi / 2 if i % 2 else math.radians(20)
        t.apply_transform(trimesh.transformations.rotation_matrix(ang, [1, 0, 0]))
        links.append(_at(t, x=i * 14.5))
    m = trimesh.util.concatenate(links)
    m.apply_translation([0, 0, -m.bounds[0, 2]])
    return m


def vase():
    zs = np.linspace(0, 100, 60)
    ro = 20 + 10 * np.sin(zs / 100 * math.pi * 1.3)
    n = 72
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)

    def ring(r, z):
        return np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)]
    vo = np.vstack([ring(r, z) for r, z in zip(ro, zs)])
    vi = np.vstack([ring(r - 1.0, z) for r, z in zip(ro, zs)])
    f, L = [], len(zs)
    for l in range(L - 1):
        for i in range(n):
            j = (i + 1) % n
            o0, o1 = l * n, (l + 1) * n
            f += [[o0 + i, o0 + j, o1 + j], [o0 + i, o1 + j, o1 + i]]
            i0, i1 = L * n + l * n, L * n + (l + 1) * n
            f += [[i0 + j, i0 + i, i1 + j], [i0 + i, i1 + i, i1 + j]]
    for i in range(n):
        j = (i + 1) % n
        f += [[i, L * n + i, L * n + j], [i, L * n + j, j]]
        t0, t1 = (L - 1) * n, L * n + (L - 1) * n
        f += [[t0 + i, t0 + j, t1 + j], [t0 + i, t1 + j, t1 + i]]
    m = trimesh.Trimesh(np.vstack([vo, vi]), f, process=True)
    m.fix_normals()
    return m


def mushroom():
    return _U(_at(cylinder(radius=3, height=12, sections=48), z=6), _at(icosphere(subdivisions=3, radius=8), z=16))


def table():
    legs = [_at(box([3, 3, 12]), x=sx * 8, y=sy * 8, z=6) for sx in (-1, 1) for sy in (-1, 1)]
    return _U(*legs, _at(box([19, 19, 2]), z=13))


def arch():
    a2 = Point(0, 0).buffer(12, 64).difference(Point(0, 0).buffer(8, 64)).intersection(
        Polygon([(-13, 0), (13, 0), (13, 13), (-13, 13)]))
    legs = Polygon([(-12, -10), (-8, -10), (-8, 0), (-12, 0)]).union(Polygon([(8, -10), (12, -10), (12, 0), (8, 0)]))
    m = extrude_polygon(a2.union(legs), 4.0)
    m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    m.apply_translation([0, 0, -m.bounds[0, 2]])
    return m


def window_wall():
    return _D(_at(box([30, 4, 20]), z=10), _at(box([10, 6, 8]), z=10))


def sphere():
    return _U(_at(icosphere(subdivisions=4, radius=10), z=10), _at(cylinder(radius=4, height=2, sections=48), z=1))


def plate_holes():
    plate = Polygon([(-20, -10), (20, -10), (20, 10), (-20, 10)])
    for i, r in enumerate((0.3, 0.6, 1.0, 1.5, 2.0, 2.5)):
        plate = plate.difference(Point(-15 + i * 6, 0).buffer(r, 32))
    return extrude_polygon(plate, 5.0)


def _cyl_um(d_um, z0_um, h_um):
    c = cylinder(radius=d_um / 2000, height=h_um / 1000 + 0.0002, sections=96)
    c.apply_translation([0, 0, z0_um / 1000 + h_um / 2000])
    return c


def _frustum_um(d0, d1, z0, h, n=96):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    v = np.vstack([np.c_[d0 / 2000 * np.cos(a), d0 / 2000 * np.sin(a), np.full(n, z0 / 1000)],
                   np.c_[d1 / 2000 * np.cos(a), d1 / 2000 * np.sin(a), np.full(n, (z0 + h) / 1000 + 0.0002)]])
    return trimesh.convex.convex_hull(trimesh.Trimesh(v, process=False))


def nail(stem_um, head_um):
    return lambda: _U(_cyl_um(stem_um, 0, 60), _cyl_um(head_um, 60, 40))


def tee():
    return _U(_cyl_um(30, 0, 60), _frustum_um(30, 90, 60, 10.9), _cyl_um(90, 70.9, 40))


def tube(d_um, t_um):
    def make():
        ring = Point(0, 0).buffer(d_um / 2000, 64).difference(Point(0, 0).buffer(d_um / 2000 - t_um / 1000, 64))
        return extrude_polygon(ring, 0.04)
    return make


SHAPES = {
    "SYNTH_v160_bracket": (bracket, "post 4 × 4 × 20 + arm 16 × 4 × 3 at the top (a cantilever); slice at 300 µm",
                           "F3 / F4 / A1: written design reopens; repair adds least; turning helps"),
    "SYNTH_v160_table": (table, "4 legs 3 × 3 × 12 + top 19 × 19 × 2 (a ceiling); slice at 300 µm",
                         "F3, A3: struts under a ceiling; upside down prints"),
    "SYNTH_v160_mug": (mug, "Ø 80 × 90 cup, 4 mm wall, 5 mm floor, a torus handle; slice at 400 µm", "F3"),
    "SYNTH_v160_window_wall": (window_wall, "30 × 4 × 20 wall with a 10 × 8 see-through window", "a kept opening"),
    "SYNTH_v160_mushroom": (mushroom, "Ø 6 × 12 stem under a Ø 16 ball", "F1 (pillar widening), the deviation map"),
    "SYNTH_v160_arch": (arch, "semicircular arch R 8–12 on two posts, 4 mm deep", "a pointed-arch repair"),
    "SYNTH_v160_sphere": (sphere, "Ø 20 sphere on a Ø 8 × 2 base", "overhang below the equator"),
    "SYNTH_v160_vase": (vase, "bulging thin-walled vase, 100 tall, 1 mm wall; slice at 400 µm", "F2 (thin wall)"),
    "SYNTH_v160_chain3": (chain3, "three interlocking tori (R 10, r 2.2), alternating planes; slice at 300 µm",
                          "F8: two outputs or a note per dropped chain"),
    "SYNTH_v160_gear": (gear, "16-tooth spur gear Ø 20 × 4 with a Ø 5 bore; slice at 200 µm", "F10: already prints"),
    "SYNTH_v160_plate_holes": (plate_holes, "40 × 20 × 5 plate with holes Ø 0.6–5 mm", "a detail ladder"),
    "SYNTH_v160_nail30_60": (nail(30, 60), "µm-scale: Ø 30 stem 60 tall under a Ø 60 × 40 head (scale 1)",
                             "F1: SUPPORT FAIL through slice_sections"),
    "SYNTH_v160_nail60_90": (nail(60, 90), "µm-scale: Ø 60 stem 60 tall under a Ø 90 × 40 head (scale 1)", "F1"),
    "SYNTH_v160_tee": (tee, "µm-scale: Ø 30 stem flaring to Ø 90 at 20° (scale 1)", "F1: SUPPORT FAIL"),
    "SYNTH_v160_tube200_10": (tube(200, 10), "µm-scale: Ø 200 tube, 10 µm wall, 40 tall (scale 1)",
                              "F2: one closed wall path, not one drop"),
    "SYNTH_v160_tube400_4": (tube(400, 4), "µm-scale: Ø 400 tube, 4 µm wall, 40 tall (scale 1)", "F2"),
}
for _th in (30, 38, 39, 40, 41, 42, 45, 55, 60, 68, 69, 70, 71, 80):
    SHAPES[f"SYNTH_v160_frustum_out{_th}"] = (
        (lambda t=_th: frustum_out(t)), f"wall leaning out at {_th}° from the substrate, 0.5 mm tall, base r 0.2",
        "T01: FAIL exactly below the critical angle")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "synthetic_v160"))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # labelled like fixtures/synthetic/MANIFEST.json (blind/test_b13_integrity; v1.6 suite, 2026-11-11)
    manifest = {"is_synthetic": True,
                "note": "SYNTHETIC TEST FIXTURES for ajslice tests — not prints, not measurements, never data",
                "generator": "fixtures/make_synthetic_v160.py", "units": "mm",
                "_doc": "SYNTHETIC TEST FIXTURES for v1.6 (fixtures/make_synthetic_v160.py), from the 2026-11-10 "
                        "outside review's models. Not data, never a print. Units mm as loaded.", "files": {}}
    for name, (fn, construction, tests) in SHAPES.items():
        p = out / f"{name}.stl"
        if p.exists() and not a.overwrite:
            raise SystemExit(f"{p} exists (use --overwrite)")
        m = fn()
        data = trimesh.exchange.stl.export_stl(m)
        data = HEADER.ljust(80, b" ")[:80] + data[80:]
        p.write_bytes(data)
        manifest["files"][p.name] = dict(is_synthetic=True, construction=construction, tests=tests,
                                         extents_mm=[round(float(v), 4) for v in m.extents],
                                         faces=int(len(m.faces)), watertight=bool(m.is_watertight),
                                         bodies=int(len(m.split(only_watertight=False))),
                                         sha256=hashlib.sha256(data).hexdigest())
        print(f"{p.name}: {manifest['files'][p.name]['extents_mm']} mm, {len(m.faces)} faces, "
              f"watertight {m.is_watertight}")
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
