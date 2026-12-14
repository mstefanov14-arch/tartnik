#!/usr/bin/env python3
"""
fixtures/make_synthetic_v110_e1.py — SYNTHETIC test meshes for v1.1 fix round 3, module (design elements kept as
maintainer decided on 2026-11-03: a recess may be filled, a bridged space is kept, a designed hole is kept when a redesign
prints it open).  Written into fixtures/optimizer/synthetic/ and MERGED into its MANIFEST.json (the v1.0 entries stay).

TEST FIXTURES, not data: never a print, never a measurement.  Every file has the SYNTH_ prefix and the STL header
"SYNTHETIC TEST FIXTURE".  Units mm as loaded; the tests slice them at their own height (no scaling) with user/process app
profile (preset 300, droplet 30 µm, layer 2 µm, critical 40°) and 300-LFP (55° [ASSUMED]).

  * SYNTH_room_window_door — a box room 400 × 280 µm inside 60 µm walls on a 40 µm floor under a flat 40 µm roof
    (520 × 400 × 340 µm): one window (120 × 100 µm) in the front wall, one door (100 × 180 µm) in the right wall —
    neither see-through.  The room must stay open (supported), 0 FAIL, the window and the door open.
  * SYNTH_lettered_slab — a slab 600 × 300 × 60 µm with the strokes of "E", "1" and "L" (40 µm wide) engraved 6 µm
    into its underside: three shallow recesses under flat ceilings (lettering) — filled, said in one line.
  * SYNTH_block_hole — a block 300 × 300 × 100 µm under a 360 × 360 × 20 µm cap (a 30 µm flat jut), a vertical hole
    Ø 24 µm through both: narrower than the 30 µm min trace, printed over in the original's slice — widened, kept.
  * SYNTH_twin_holes — a plate 300 × 300 × 60 µm under the same kind of cap, two vertical holes Ø 20 µm 26 µm apart
    (a 6 µm web): no redesign can widen one without joining them — filled, with the numbers.
  * SYNTH_pocket_block — a block 400 × 400 × 200 µm with a pocket 280 × 280 × 140 µm open to the substrate and no
    opening: neither clearly a recess (too wide for lettering) nor a room an opening looks into — kept.
Usage     python3 fixtures/make_synthetic_v110_e1.py [--out DIR] [--overwrite]      (deterministic bytes)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
import manifold3d as M

HEADER = b"SYNTHETIC TEST FIXTURE - ajslice v1.1 E1 design elements - not data"


def _tm(m: M.Manifold) -> trimesh.Trimesh:
    mm = m.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(mm.vert_properties)[:, :3], faces=np.asarray(mm.tri_verts), process=True)


def bx(sx, sy, sz, cx, cy, cz) -> M.Manifold:
    return M.Manifold.cube([sx, sy, sz], center=True).translate([cx, cy, cz])


def room_window_door() -> trimesh.Trimesh:
    shell = bx(0.52, 0.40, 0.34, 0, 0, 0.17) - bx(0.40, 0.28, 0.30, 0, 0, 0.15) + bx(0.52, 0.40, 0.04, 0, 0, 0.02)
    shell = shell - bx(0.12, 0.10, 0.10, -0.05, -0.18, 0.19) - bx(0.10, 0.10, 0.18, 0.24, 0.03, 0.13)
    return _tm(shell)


def lettered_slab() -> trimesh.Trimesh:
    slab = bx(0.60, 0.30, 0.06, 0, 0, 0.03)
    w, dep = 0.04, 0.006
    strokes = [bx(w, 0.20, dep, -0.20, 0, dep / 2)]                        # E: the stem …
    strokes += [bx(0.12, w, dep, -0.16, y, dep / 2) for y in (-0.08, 0.0, 0.08)]   # … and its three arms
    strokes += [bx(w, 0.20, dep, 0.0, 0, dep / 2)]                         # 1
    strokes += [bx(w, 0.20, dep, 0.16, 0, dep / 2), bx(0.12, w, dep, 0.20, -0.08, dep / 2)]   # L
    for s_ in strokes:
        slab = slab - s_
    return _tm(slab)


def block_hole() -> trimesh.Trimesh:
    m = bx(0.30, 0.30, 0.10, 0, 0, 0.05) + bx(0.36, 0.36, 0.021, 0, 0, 0.1095)     # (1 µm overlap: one body)
    m = m - M.Manifold.cylinder(0.14, 0.012, 0.012, 48).translate([0.0, 0.0, -0.01])
    return _tm(m)


def twin_holes() -> trimesh.Trimesh:
    m = bx(0.30, 0.30, 0.06, 0, 0, 0.03) + bx(0.36, 0.36, 0.021, 0, 0, 0.0695)
    for x in (-0.013, 0.013):
        m = m - M.Manifold.cylinder(0.10, 0.010, 0.010, 48).translate([x, 0.0, -0.01])
    return _tm(m)


def pocket_block() -> trimesh.Trimesh:
    return _tm(bx(0.40, 0.40, 0.20, 0, 0, 0.10) - bx(0.28, 0.28, 0.14, 0, 0, 0.07 - 0.001))


SHAPES = {
    "SYNTH_room_window_door": (room_window_door, "box room 400 × 280 µm in 60 µm walls, 40 µm floor and flat roof; one "
                               "window in the front wall, one door in the right wall (not see-through)",
                               "E1: the room kept open (a column with corbelled capitals), 0 FAIL, window and door open"),
    "SYNTH_lettered_slab": (lettered_slab, "slab 600 × 300 × 60 µm, strokes of 'E', '1', 'L' 40 µm wide engraved 6 µm "
                            "into the underside", "E1: three recesses (lettering) filled, said in one line"),
    "SYNTH_block_hole": (block_hole, "block 300 × 300 × 100 µm under a 360 × 360 × 20 µm cap, vertical hole Ø 24 µm "
                         "through both", "E1: the hole (printed over in the original) widened to 1.15 × the min "
                         "trace, kept, 0 FAIL"),
    "SYNTH_twin_holes": (twin_holes, "plate 300 × 300 × 60 µm under a 360 × 360 × 20 µm cap, two vertical holes "
                         "Ø 20 µm 26 µm apart", "E1: no room to widen either: filled, with the numbers"),
    "SYNTH_pocket_block": (pocket_block, "block 400 × 400 × 200 µm with a 280 × 280 × 140 µm pocket open to the "
                           "substrate, no opening", "E1: neither clearly a recess nor a room: kept"),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "optimizer" / "synthetic"))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mp = out / "MANIFEST.json"
    manifest = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {"_doc": "", "files": {}}
    for name, (fn, construction, expect) in SHAPES.items():
        p = out / f"{name}.stl"
        if p.exists() and not a.overwrite:
            raise SystemExit(f"{p} exists (use --overwrite)")
        m = fn()
        data = trimesh.exchange.stl.export_stl(m)
        data = HEADER.ljust(80, b" ")[:80] + data[80:]
        p.write_bytes(data)
        manifest["files"][p.name] = dict(is_synthetic=True, construction=construction, optimizer_expectation=expect,
                                         generator="fixtures/make_synthetic_v110_e1.py",
                                         extents_mm=[round(float(v), 4) for v in m.extents],
                                         faces=int(len(m.faces)), watertight=bool(m.is_watertight),
                                         bodies=int(len(m.split(only_watertight=False))),
                                         sha256=hashlib.sha256(data).hexdigest())
        print(f"{p.name}: {manifest['files'][p.name]['extents_mm']} mm, {len(m.faces)} faces, "
              f"watertight {m.is_watertight}, bodies {manifest['files'][p.name]['bodies']}")
    mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
