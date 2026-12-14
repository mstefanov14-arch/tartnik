#!/usr/bin/env python3
"""
fixtures/make_j5_fixtures.py — work-package's fixtures (fixtures/synthetic_v170_j5/). TEST FIXTURES, not data: never a print,
never a measurement (CLAUDE.md §4). SYNTH_ prefix; MANIFEST.json (is_synthetic = true) lists what each is and its
SHA-256.

* SYNTH_j5_hooked.stl — a byte copy of blind QA's wave 3 model SYNTH_qa3_hooked.stl (QA's generator
  scratch/qa3/models/gen_models.py, "M8": an upright U cradle open at the top on a round body, and a horizontal
  pentagon ring on a round body whose hole goes round the U's right post; the ring lifts straight up out of the U).
  Copied, not rebuilt: pass --hooked-from <QA's STL> to refresh it; the SHA-256 is checked.
* SYNTH_j5_slot_block.stl — ONE body: a block 600 × 300 × 200 µm with two vertical slots 50 µm wide, 150 µm deep from
  its top (a static structure whose features stand closer than the print gap at any preset of ours).
* SYNTH_j5_pad_grid.stl — a static arrangement of separate bodies: 3 × 3 square pads 150 × 150 × 100 µm, 40 µm apart.
* SYNTH_j5_unlike_row.stl — its contrast case: 4 unlike bodies 40 µm apart in a row.
Usage     python3 fixtures/make_j5_fixtures.py [--out DIR] [--hooked-from STL] [--check]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import manifold3d as M
import numpy as np
import trimesh

HEADER = b"SYNTHETIC TEST FIXTURE - ajslice v1.7 work-package (fixtures/make_j5_fixtures.py) - not data"
U = 1e-3
HOOKED_SHA = "10fe7540f8e56b58b260e5bdcbdf10fc673ac49fbfb5b6680e2d9c1c87caf651"


def bx(x0, y0, z0, x1, y1, z1) -> M.Manifold:
    return M.Manifold.cube([(x1 - x0) * U, (y1 - y0) * U, (z1 - z0) * U]).translate([x0 * U, y0 * U, z0 * U])


def _tm(m: M.Manifold) -> trimesh.Trimesh:
    mm = m.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(mm.vert_properties)[:, :3], faces=np.asarray(mm.tri_verts), process=True)


def slot_block() -> M.Manifold:
    m = bx(0, 0, 0, 600, 300, 200)
    for x0 in (175.0, 375.0):
        m = m - bx(x0, -10, 50, x0 + 50, 310, 210)
    return m


def pad_grid() -> M.Manifold:
    out = None
    for i in range(3):
        for j in range(3):
            p = bx(i * 190.0, j * 190.0, 0, i * 190.0 + 150, j * 190.0 + 150, 100)
            out = p if out is None else out + p
    return out


def unlike_row() -> M.Manifold:
    """The contrast case of the pad grid: 4 unlike bodies at the same 40 µm spacing — a cylinder, a block, an L and a
    low slab, in a row."""
    cyl = M.Manifold.cylinder(100 * U, 75 * U, 75 * U, 48).translate([75 * U, 75 * U, 0])
    blk = bx(190, 0, 0, 290, 220, 140)
    ell = bx(330, 0, 0, 380, 200, 120) + bx(330, 0, 0, 480, 60, 120)
    slab = bx(520, 0, 0, 760, 150, 40)
    return cyl + blk + ell + slab


def stl_bytes(mesh: trimesh.Trimesh) -> bytes:
    data = bytearray(trimesh.exchange.stl.export_stl(mesh))
    data[:80] = HEADER.ljust(80, b" ")[:80]
    return bytes(data)


WHAT = {
    "SYNTH_j5_hooked.stl": ("blind QA wave 3's SYNTH_qa3_hooked.stl, copied: a pentagon ring (part 1) hooked in an open U "
                            "(part 2); the ring's top-view hole goes round the U's post; part 1 lifts straight up", 2),
    "SYNTH_j5_slot_block.stl": ("one body: a 600 × 300 × 200 µm block with two vertical slots 50 µm wide and 150 µm deep "
                                "from its top", 1),
    "SYNTH_j5_pad_grid.stl": ("a static arrangement of 9 separate pads, 150 × 150 × 100 µm, 40 µm apart (3 × 3)", 9),
    "SYNTH_j5_unlike_row.stl": ("4 unlike bodies 40 µm apart in a row (cylinder Ø150 × 100, block 100 × 220 × 140, an L "
                                "150 × 200 × 120, slab 240 × 150 × 40 µm): the contrast case of the pad grid", 4),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).parent / "synthetic_v170_j5"))
    ap.add_argument("--hooked-from")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {"SYNTH_j5_slot_block.stl": stl_bytes(_tm(slot_block())), "SYNTH_j5_pad_grid.stl": stl_bytes(_tm(pad_grid())),
             "SYNTH_j5_unlike_row.stl": stl_bytes(_tm(unlike_row()))}
    if a.hooked_from:
        shutil.copyfile(a.hooked_from, out / "SYNTH_j5_hooked.stl")
    hb = (out / "SYNTH_j5_hooked.stl").read_bytes()
    if hashlib.sha256(hb).hexdigest() != HOOKED_SHA:
        raise SystemExit("SYNTH_j5_hooked.stl is not QA's SYNTH_qa3_hooked.stl")
    man = {"is_synthetic": True, "note": "SYNTHETIC TEST FIXTURES (work-package) — not data, never a print or a measurement",
           "generator": "fixtures/make_j5_fixtures.py", "units": "mm (drawn at µm scale)",
           "files": {}}
    for name, data in list(files.items()) + [("SYNTH_j5_hooked.stl", hb)]:
        what, parts = WHAT[name]
        m = trimesh.load(trimesh.util.wrap_as_stream(data), file_type="stl")
        man["files"][name] = {"what": what, "parts": parts, "bodies_in_mesh": len(m.split(only_watertight=False)),
                              "extents_um": [round(float(v) * 1000, 1) for v in m.extents],
                              "sha256": hashlib.sha256(data).hexdigest(), "is_synthetic": True}
    text = json.dumps(man, indent=2, ensure_ascii=False) + "\n"
    if a.check:
        bad = [n for n, d in files.items() if (out / n).read_bytes() != d]
        if (out / "MANIFEST.json").read_text(encoding="utf-8") != text:
            bad.append("MANIFEST.json")
        print("ok" if not bad else f"differs: {bad}")
        return 1 if bad else 0
    for n, d in files.items():
        (out / n).write_bytes(d)
    (out / "MANIFEST.json").write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
