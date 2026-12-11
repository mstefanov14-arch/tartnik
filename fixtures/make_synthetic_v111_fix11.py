#!/usr/bin/env python3
"""
fixtures/make_synthetic_v111_fix11.py — SYNTHETIC test meshes for v1.1.1 FIX11 (jointed links must hold together; maintainer
recorded date: "the mantas articulation is not attached").  Written into fixtures/optimizer/synthetic/ and MERGED into
its MANIFEST.json (the other entries stay).

TEST FIXTURES, not data: never a print, never a measurement.  Every file has the SYNTH_ prefix and the STL header
"SYNTHETIC TEST FIXTURE".  Units mm as loaded; the tests slice them at their own size (no scaling) with user/process app
profile (preset 300, droplet 30 µm, layer 2 µm, critical 40°) and 300-LFP (55° [ASSUMED]).

  * SYNTH_pin_hinge — two parts that hold as designed, like the manta's links: part A (a block with a loop on its edge)
    and part B (a plate 500 µm tall with two knuckles that carry a pin Ø 80 µm through A's loop, 30 µm clear).  No
    straight way out for either part (locked).  The jointed version must still hold, 0 FAIL.
  * SYNTH_arch_tongue — an arch (two legs and a roof) over a bar on the substrate, today's joint: the bar's part drops
    out downward and slides out along the bar — loose.
  * SYNTH_parts_apart — two blocks 50 µm apart: separate parts in the original, left apart, never called a joint that
    moves.
Usage     python3 fixtures/make_synthetic_v111_fix11.py [--out DIR] [--overwrite]      (deterministic bytes)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
import manifold3d as M

HEADER = b"SYNTHETIC TEST FIXTURE - ajslice v1.1.1 FIX11 joints hold - not data"


def _tm(m: M.Manifold) -> trimesh.Trimesh:
    mm = m.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(mm.vert_properties)[:, :3], faces=np.asarray(mm.tri_verts), process=True)


def bx(x0, y0, z0, x1, y1, z1) -> M.Manifold:
    return M.Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def pin_hinge() -> trimesh.Trimesh:
    # part A: a block, a bar to the loop, the loop (a square tube along y around the pin, 30 µm clear)
    a = bx(-1.2, -0.5, 0.0, -0.15, 0.5, 0.25) + bx(-0.16, -0.1, 0.0, 0.01, 0.1, 0.25)
    loop = bx(0.0, -0.1, 0.0, 0.30, 0.1, 0.30) - bx(0.08, -0.2, 0.08, 0.22, 0.2, 0.22)
    a = a + loop
    # part B: a plate 500 µm tall, two knuckles past the loop's ends, the pin between them through the loop
    b = bx(0.45, -0.6, 0.0, 1.5, 0.6, 0.5) + bx(0.0, 0.2, 0.0, 0.46, 0.5, 0.3) + bx(0.0, -0.5, 0.0, 0.46, -0.2, 0.3)
    pin = M.Manifold.cylinder(0.72, 0.04, 0.04, 48).rotate([90.0, 0.0, 0.0]).translate([0.15, 0.36, 0.15])
    b = b + pin
    return _tm(a + b)


def arch_tongue() -> trimesh.Trimesh:
    arch = bx(-0.30, -0.2, 0.0, -0.20, 0.2, 0.30) + bx(0.20, -0.2, 0.0, 0.30, 0.2, 0.30) + \
        bx(-0.30, -0.2, 0.25, 0.30, 0.2, 0.30)
    tongue = bx(-0.08, -0.6, 0.0, 0.08, 0.6, 0.15)
    return _tm(arch + tongue)


def parts_apart() -> trimesh.Trimesh:
    return _tm(bx(-0.5, -0.25, 0.0, -0.025, 0.25, 0.2) + bx(0.025, -0.25, 0.0, 0.5, 0.25, 0.2))


SHAPES = {
    "SYNTH_pin_hinge": (pin_hinge, "part A: block 1050 × 1000 × 250 µm, a bar and a loop (square tube 300 × 300 µm, "
                        "bore 140 µm) on its edge; part B: plate 1050 × 1200 × 500 µm, two knuckles 460 × 300 × 300 µm "
                        "and a pin Ø 80 µm through A's loop (30 µm clear) — two parts that hold as designed",
                        "FIX11: locked in the original; the jointed version still holds (a hook from below over a lip "
                        "at preset 300), 0 FAIL"),
    "SYNTH_arch_tongue": (arch_tongue, "an arch (legs 100 µm, roof 50 µm, 600 × 400 × 300 µm) over a bar 160 × 1200 × "
                          "150 µm on the substrate", "FIX11: loose — the bar's part drops out downward (and slides "
                          "out along the bar)"),
    "SYNTH_parts_apart": (parts_apart, "two blocks 475 × 500 × 200 µm, 50 µm apart",
                          "FIX11: separate parts in the original — left apart, labelled as such, never 'moves'"),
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
                                         generator="fixtures/make_synthetic_v111_fix11.py",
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
