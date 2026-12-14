#!/usr/bin/env python3
"""
fixtures/make_synthetic.py — regenerate the SYNTHETIC test meshes in fixtures/synthetic/.

Purpose   Test geometry for the ajslice slicer (trimesh-built, analytically known). These are TEST
          FIXTURES, not data: never a print, never a measurement (CLAUDE.md §4). Every file carries
          the SYNTH_ prefix, the STL header says "SYNTHETIC TEST FIXTURE", and MANIFEST.json lists
          each mesh's construction, dimensions, the expected slicer outcome and its SHA-256
          (is_synthetic = true).
Inputs    none (all dimensions below; mesh units = mm, the ajslice/AutoCAD unit).
Outputs   fixtures/synthetic/SYNTH_*.stl + MANIFEST.json (or --out DIR).
Usage     python3 fixtures/make_synthetic.py [--out DIR] [--overwrite]
          Refuses to overwrite existing files unless --overwrite. Deterministic: identical bytes
          on every run (no random numbers, no timestamps in the STL files).
Choices   (ours, 2026-10-23; dimensions chosen so a 30 µm droplet / 2 µm layer / 30 µm min-trace /
          40° profile gives an unambiguous answer):
  * pillars Ø 60 µm × 400 µm tall — two droplets wide, well above the 30 µm min trace, below the
    120 µm pillar_max_diam, so every section is a strut/pillar;
  * "tilt" = a right circular cylinder rotated to the lean and trimmed flat by z = 0 and z = H
    (horizontal sections = ellipses r × r/sin θ: what a SolidWorks angled extrude cut by the
    substrate gives); "oblique" = horizontal Ø 60 µm circles shifted dz·cot θ per unit height
    (the AJ300's own angled pillar: one arc per layer with a per-layer dx);
  * 100 µm × 1 mm × 100 µm wall: 3.3 droplets wide, i.e. wider than the v0.1 wall rule (≤ 60 µm);
  * thin strut Ø 40 µm tilted 20°: its sections are 40 × 117 µm ellipses (aspect 2.9 > 2.5), which
    the v0.1 rule called a WALL — R1 must make it a Column that FAILs ANGLE;
  * cone/bowl shells, horizontal wall width 50 µm, inner radius 200 µm at the base, 100 µm tall, wall
    leaning 60° (passes SUPPORT) and 30° (fails SUPPORT: radial growth 3.46 µm/layer > 2.38 µm);
  * degenerate inputs: open cap, open lateral strip, below z = 0, zero height, Ø 6 µm (all sub-trace);
  * min-scale oracle: a 100 × 100 µm square prism next to a 20 µm × 1 mm slab (hand answer for a
    30 µm min trace: scale 0.3 keeps the prism = 1/3 of the area, scale 1.5 keeps both).
  * v1.1 (module, process rule — a strut printed as one drop that covers only part of its section is a WARN):
    an L-shaped post (arms 140 µm long, 40 µm thick, 100 µm tall: area 9,600 µm², equivalent Ø 110.6 µm ≤ the 120 µm
    pillar max, so a strut; its drop, ArcR 45 µm + droplet/2 = a Ø 120 µm disc at the centroid, covers 65.5 % of it),
    a vertical Ø 110 µm cylinder and a Ø 60 µm cylinder tilted 60° (both 200 µm tall, both covered in full by their
    drop), and a 400 × 40 × 60 µm wall (a path), each ≥ 260 µm from the others.
  * v1.6 (work-package / work-package, 2026-11-10; D1, process rule, and process rule "Check the true section"): the
    L post is a wall / fill now (its drop would land in its notch), so the STRUT_DROP WARN gets a strut whose TRUE
    section (cut square to its axis) its one drop covers but whose sliced section it does not: a round Ø 90 µm strut
    leaning 45° from the substrate along +x, 100 µm tall (horizontal sections: 127 × 90 µm ellipses; its drop prints
    its 90 µm width and covers sin 45° = 71 % of them, ours), with the vertical Ø 110 µm cylinder, a Ø 60 µm cylinder
    tilted 75° (covered in full; 75° clears every preset's critical angle and 300-NMC's 1.155 µm step limit, where 60°
    FAILs ANGLE at 300-NMC) and the 40 µm wall.  At preset 300 (40°) the strut WARNs and nothing FAILs; at 300-LFP (55°)
    and 300-NMC (69.1°) 45° is under the critical angle and FAILs ANGLE — a round strut's drop covers sin(lean) of its
    sliced section, under 75 % only below 48.6°.  Apart, a '+' strut (arms 150 µm, 34 µm thick) leaning 75° along one
    arm: its drop (Ø 107.3 µm, its true width by area) would cover 67 % of its true section, so it prints as a wall /
    fill (work-package; work-package had it as a strut).
Tags      ajslice, synthetic, test-fixture
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh

HEADER = b"SYNTHETIC TEST FIXTURE - ajslice fixtures/make_synthetic.py - not a print, not data"[:80]
SECTIONS = 64


def _ring(n: int, rx: float, ry: float, cx: float = 0.0, cy: float = 0.0) -> np.ndarray:
    a = 2.0 * math.pi * np.arange(n) / n
    return np.column_stack([cx + rx * np.cos(a), cy + ry * np.sin(a)])


def oblique_prism(section: np.ndarray, height: float, dx_per_dz: float = 0.0, dy_per_dz: float = 0.0
                  ) -> trimesh.Trimesh:
    """Watertight prism of a CCW convex `section` (n, 2) from z = 0 to `height`, its top shifted by
    (dx/dz, dy/dz)·height.  Lateral faces are planar parallelograms; caps are triangle fans."""
    n = len(section)
    bot = np.column_stack([section, np.zeros(n)])
    top = np.column_stack([section + np.array([dx_per_dz, dy_per_dz]) * height, np.full(n, height)])
    cb = np.r_[section.mean(axis=0), 0.0]
    ct = np.r_[section.mean(axis=0) + np.array([dx_per_dz, dy_per_dz]) * height, height]
    v = np.vstack([bot, top, cb, ct])
    i = np.arange(n)
    j = (i + 1) % n
    side = np.vstack([np.column_stack([i, j, n + j]), np.column_stack([i, n + j, n + i])])
    cap_b = np.column_stack([np.full(n, 2 * n), j, i])
    cap_t = np.column_stack([np.full(n, 2 * n + 1), n + i, n + j])
    m = trimesh.Trimesh(vertices=v, faces=np.vstack([side, cap_b, cap_t]), process=True)
    assert m.is_watertight and m.is_winding_consistent and m.volume > 0, "prism construction"
    return m


def tilted_cylinder(radius: float, height: float, lean_deg: float, sections: int = SECTIONS) -> trimesh.Trimesh:
    """Right circular cylinder rotated to `lean_deg` from the substrate, trimmed by z = 0 and z = height."""
    s = math.sin(math.radians(lean_deg))
    return oblique_prism(_ring(sections, radius / s, radius), height, 1.0 / math.tan(math.radians(lean_deg)))


def _cot(lean_deg: float) -> float:
    return 0.0 if lean_deg >= 90.0 else 1.0 / math.tan(math.radians(lean_deg))


def oblique_cylinder(radius: float, height: float, lean_deg: float, sections: int = SECTIONS) -> trimesh.Trimesh:
    """Horizontal circular sections of `radius`, centre shifted dz·cot(lean) per unit height."""
    return oblique_prism(_ring(sections, radius, radius), height, _cot(lean_deg))


def fan_prism(section: np.ndarray, height: float) -> trimesh.Trimesh:
    """Watertight vertical prism of a CCW `section` (n, 2) that is star-shaped from its FIRST vertex (an L from its
    outer corner), from z = 0 to `height`; caps are triangle fans from that vertex (v1.1, module)."""
    n = len(section)
    v = np.vstack([np.column_stack([section, np.zeros(n)]), np.column_stack([section, np.full(n, height)])])
    i = np.arange(n)
    j = (i + 1) % n
    side = np.vstack([np.column_stack([i, j, n + j]), np.column_stack([i, n + j, n + i])])
    t = np.arange(1, n - 1)
    cap_b = np.column_stack([np.zeros(n - 2, dtype=int), t + 1, t])
    cap_t = np.column_stack([np.full(n - 2, n), n + t, n + t + 1])
    m = trimesh.Trimesh(vertices=v, faces=np.vstack([side, cap_b, cap_t]), process=True)
    assert m.is_watertight and m.is_winding_consistent and m.volume > 0, "fan prism construction"
    return m


def strut_drop_set() -> trimesh.Trimesh:
    """v1.1 (module): the L post (a strut its one drop covers 65.5 % of), a vertical Ø 110 µm and a Ø 60 µm 60°
    strut (covered in full) and a 40 µm wall, apart (module doc)."""
    arm, t, x0, y0 = 0.14, 0.04, -0.55, -0.07
    ell = np.array([(0, 0), (arm, 0), (arm, t), (t, t), (t, arm), (0, arm)], dtype=float) + np.array([x0, y0])
    post = fan_prism(ell, 0.1)
    tilt = tilted_cylinder(0.03, 0.2, 60.0)
    tilt.apply_translation([0.35, 0.0, 0.0])
    wall = oblique_prism(np.array([(-0.2, 0.33), (0.2, 0.33), (0.2, 0.37), (-0.2, 0.37)]), 0.06)
    return trimesh.util.concatenate([post, oblique_cylinder(0.055, 0.2, 90.0), tilt, wall])


def leaning_cross(arm: float, thick: float, height: float, lean_deg: float) -> trimesh.Trimesh:
    """v1.6 (work-package): a right prism of '+' section (arms `arm` long tip to tip, `thick` thick, centred on the origin)
    rotated to `lean_deg` from the substrate along +x (one arm) and trimmed by z = 0 and z = height: horizontal sections
    are the '+' stretched by 1 / sin(lean) along x, shifted dz·cot(lean).  The '+' is star-shaped from its centre (the
    vertex mean), so `oblique_prism`'s fan caps are valid; its watertight / winding asserts check it."""
    a, h, s = 0.5 * arm, 0.5 * thick, 1.0 / math.sin(math.radians(lean_deg))
    plus = np.array([(-a, -h), (-h, -h), (-h, -a), (h, -a), (h, -h), (a, -h),
                     (a, h), (h, h), (h, a), (-h, a), (-h, h), (-a, h)], dtype=float) * np.array([s, 1.0])
    return oblique_prism(plus, height, _cot(lean_deg))


def strut_drop_lean_set() -> trimesh.Trimesh:
    """v1.6 (work-package): `strut_drop_set` with the L post replaced by a round Ø 90 µm strut leaning 45° (100 µm tall, base
    centred at (−500, 0) µm) and the Ø 60 µm cylinder tilted 75° (module doc)."""
    strut = tilted_cylinder(0.045, 0.1, 45.0)
    strut.apply_translation([-0.5, 0.0, 0.0])
    tilt = tilted_cylinder(0.03, 0.2, 75.0)
    tilt.apply_translation([0.35, 0.0, 0.0])
    wall = oblique_prism(np.array([(-0.2, 0.33), (0.2, 0.33), (0.2, 0.37), (-0.2, 0.37)]), 0.06)
    return trimesh.util.concatenate([strut, oblique_cylinder(0.055, 0.2, 90.0), tilt, wall])


def cone_shell(r_inner0: float, width: float, height: float, lean_deg: float, sections: int = 128) -> trimesh.Trimesh:
    """Bowl/cone wall: inner radius r_inner0 + z·cot(lean), horizontal wall width `width`, open top."""
    c = 1.0 / math.tan(math.radians(lean_deg))
    a = 2.0 * math.pi * np.arange(sections) / sections
    cs, sn = np.cos(a), np.sin(a)

    def ring(r: float, z: float) -> np.ndarray:
        return np.column_stack([r * cs, r * sn, np.full(sections, z)])
    rings = [ring(r_inner0, 0.0), ring(r_inner0 + width, 0.0),
             ring(r_inner0 + height * c, height), ring(r_inner0 + width + height * c, height)]
    v = np.vstack(rings)
    n = sections
    i = np.arange(n)
    j = (i + 1) % n
    IB, OB, IT, OT = 0, n, 2 * n, 3 * n

    def quad(a0, a1, b1, b0):      # a0→a1 along one ring, b along the other; CCW seen from outside
        return np.vstack([np.column_stack([a0, a1, b1]), np.column_stack([a0, b1, b0])])
    faces = np.vstack([
        quad(OB + i, OB + j, OT + j, OT + i),     # outer lateral (normal outward / down)
        quad(IB + j, IB + i, IT + i, IT + j),     # inner lateral (normal toward the axis)
        quad(IB + i, IB + j, OB + j, OB + i)[:, ::-1],   # bottom annulus (normal −z)
        quad(IT + i, IT + j, OT + j, OT + i),     # top annulus (normal +z)
    ])
    m = trimesh.Trimesh(vertices=v, faces=faces, process=True)
    if not m.is_winding_consistent or m.volume < 0:
        trimesh.repair.fix_normals(m)
    assert m.is_watertight and m.is_winding_consistent and m.volume > 0, "cone shell construction"
    return m


def build() -> dict[str, tuple[trimesh.Trimesh, dict]]:
    """name → (mesh, manifest entry)."""
    out: dict[str, tuple[trimesh.Trimesh, dict]] = {}
    r, H = 0.03, 0.4

    def add(name: str, mesh: trimesh.Trimesh, construction: str, expect: str) -> None:
        out[name] = (mesh, {"construction": construction, "expected": expect})

    add("SYNTH_cyl_vertical_d60_h400", oblique_cylinder(r, H, 90.0),
        "vertical circular cylinder Ø60 µm × 400 µm, 64 sections, base on z = 0",
        "1 column, 200 arcs at 2 µm, lean 90°, no FAIL")
    for lean in (60, 30):
        add(f"SYNTH_cyl_tilt{lean}_d60_h400", tilted_cylinder(r, H, lean),
            f"right circular cylinder Ø60 µm rotated to {lean}° from the substrate, trimmed by z = 0 and "
            f"z = 400 µm (horizontal sections: ellipses {2*r/math.sin(math.radians(lean))*1000:.1f} × 60 µm)",
            "1 column, lean = %d° ± 1°, %s" % (lean, "ANGLE + OVERHANG FAIL" if lean < 40 else "no ANGLE, no OVERHANG"))
        add(f"SYNTH_cyl_oblique{lean}_d60_h400", oblique_cylinder(r, H, lean),
            f"oblique cylinder: horizontal Ø60 µm circles, centre shifted 400 µm·cot({lean}°) over 400 µm",
            "1 column, lean = %d° ± 1°, %s" % (lean, "ANGLE + OVERHANG FAIL" if lean < 40 else "no ANGLE, no OVERHANG"))
    wall = trimesh.creation.box(extents=[1.0, 0.1, 0.1])
    wall.apply_translation([0.0, 0.0, 0.05])
    add("SYNTH_wall_w100_l1000_h100", wall, "box 1000 × 100 × 100 µm on z = 0",
        "thick wall (2–4 droplets): ONE chained concentric polyline per layer, no column")
    add("SYNTH_strut_tilt20_d40_h200", tilted_cylinder(0.02, 0.2, 20.0),
        "thin strut Ø40 µm rotated to 20°, trimmed by z = 0 and z = 200 µm (sections 117 × 40 µm, aspect 2.9)",
        "R1: 1 column (not a wall), lean 20° ± 1°, ANGLE FAIL")
    for lean in (60, 30):
        add(f"SYNTH_bowl{lean}_w50_h100", cone_shell(0.2, 0.05, 0.1, lean),
            f"cone/bowl shell: inner radius 200 µm + z·cot({lean}°), horizontal wall width 50 µm, 100 µm tall, "
            "128 sections, open top",
            "R2: %s (radial growth %.2f µm per 2 µm layer vs limit 2.38 µm)"
            % ("SUPPORT FAIL" if lean < 40 else "no SUPPORT flag", 2.0 / math.tan(math.radians(lean))))
    open_cap = oblique_cylinder(r, H, 90.0)
    top_cap = np.nonzero(np.all(open_cap.vertices[open_cap.faces][:, :, 2] > H - 1e-9, axis=1))[0]
    open_cap.update_faces(np.setdiff1d(np.arange(len(open_cap.faces)), top_cap))
    open_cap.remove_unreferenced_vertices()
    add("SYNTH_open_cap_cyl_d60_h400", open_cap, "vertical Ø60 × 400 µm cylinder with the top cap removed (open)",
        "not watertight; slices are still closed circles → 1 column")
    strip = oblique_cylinder(r, H, 90.0)
    fz = strip.vertices[strip.faces][:, :, 2]
    lateral = np.nonzero((fz.min(axis=1) < 1e-9) & (fz.max(axis=1) > H - 1e-9))[0]
    cxy = strip.triangles_center[lateral, :2]
    ang = np.degrees(np.arctan2(cxy[:, 1], cxy[:, 0]))
    gone = lateral[np.abs(ang) < 17.0]          # a ~34° strip of the side wall
    strip.update_faces(np.setdiff1d(np.arange(len(strip.faces)), gone))
    strip.remove_unreferenced_vertices()
    add("SYNTH_open_strip_cyl_d60_h400", strip,
        f"vertical Ø60 × 400 µm cylinder with {len(gone)} lateral faces (a ~34° strip) removed",
        "not watertight, cannot be repaired; every slice is an open arc → 0 features + open-contour note")
    below = oblique_cylinder(r, H, 90.0)
    below.apply_translation([0.0, 0.0, -H / 2.0])
    add("SYNTH_below_z0_cyl_d60_h400", below, "vertical Ø60 × 400 µm cylinder centred on z = 0 (half below)",
        "lifted to z = 0 with a note; then as the vertical cylinder")
    flat = trimesh.Trimesh(vertices=[[-0.5, -0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0], [-0.5, 0.5, 0]],
                           faces=[[0, 1, 2], [0, 2, 3]], process=False)
    add("SYNTH_flat_square_1mm", flat, "1 × 1 mm square sheet, two triangles at z = 0 (zero height)",
        "no layers, 0 features, zero-height note, no exception")
    add("SYNTH_tiny_cyl_d6_h40", oblique_cylinder(0.003, 0.04, 90.0),
        "vertical cylinder Ø6 µm × 40 µm",
        "every contour below the 30 µm min trace → 0 features + sub-trace note")
    prism = oblique_prism(np.array([[-0.05, -0.05], [0.05, -0.05], [0.05, 0.05], [-0.05, 0.05]]) + [-0.5, 0.0], 0.2)
    slab = oblique_prism(np.array([[-0.01, -0.5], [0.01, -0.5], [0.01, 0.5], [-0.01, 0.5]]) + [0.5, 0.0], 0.2)
    add("SYNTH_minscale_two_prisms", trimesh.util.concatenate([prism, slab]),
        "100 × 100 µm square prism at x = −500 µm + 20 × 1000 µm slab at x = +500 µm, both 200 µm tall",
        "min-scale (30 µm trace): threshold 0.3 for target ≤ 1/3 (prism only), 1.5 for target > 1/3 (both)")
    add("SYNTH_strut_drop_L140_h100", strut_drop_set(),
        "v1.1 S2: L post (arms 140 µm, 40 µm thick, 100 µm tall; corner at (−550, −70) µm) + vertical Ø110 µm cylinder "
        "at (0, 0) + Ø60 µm cylinder tilted 60° at (350, 0) µm (both 200 µm tall) + 400 × 40 × 60 µm wall at y = 350 µm",
        "4 features: 3 columns + 1 wall path; WARN STRUT_DROP on the L post's layers only (one drop, a Ø120 µm disc, "
        "covers 65.5 % of its section: the flag says 66 %); the two cylinders are covered in full by their drop: no STRUT_DROP")
    add("SYNTH_strut_drop_lean45_h100", strut_drop_lean_set(),
        "v1.6 work-package: round Ø90 µm strut leaning 45° along +x, 100 µm tall, base centred at (−500, 0) µm + vertical "
        "Ø110 µm cylinder at (0, 0) + Ø60 µm cylinder tilted 75° at (350, 0) µm (both 200 µm tall) + 400 × 40 × 60 µm "
        "wall at y = 350 µm",
        "at preset 300: 4 features, 3 columns + 1 wall path; WARN STRUT_DROP on the leaning strut's layers only (k 0–49): "
        "its one drop (ArcR 32.5 µm, a Ø90 µm disc: its width) covers its true section and 71 % of its sliced one; 0 FAIL, "
        "0 drops off the material.  At 300-LFP (55°) and 300-NMC (69.1°) 45° is under the critical angle: the strut FAILs "
        "ANGLE and SUPPORT on k 1–49 / 1–27 (and the mesh overhang once), its WARN on k 0–49 / 0–27; the cylinders and "
        "the wall print (ours, 2026-11-10)")
    add("SYNTH_strut_cross_lean75_h100", leaning_cross(0.15, 0.034, 0.1, 75.0),
        "v1.6 work-package: '+' strut (arms 150 µm tip to tip, 34 µm thick) leaning 75° along +x (one arm), 100 µm tall, base "
        "centred at (0, 0)",
        "at presets 300, 300-LFP and 300-NMC: no column and no STRUT_DROP — its drop would cover 67 % of its true section "
        "(work-package), so it prints as a wall, one bead wide on its 34 µm arms (2 paths a layer), every layer covered; 0 FAIL "
        "(ours, 2026-11-10)")
    return out


def stl_bytes(mesh: trimesh.Trimesh) -> bytes:
    raw = bytearray(mesh.export(file_type="stl"))
    raw[:80] = HEADER.ljust(80, b" ")
    return bytes(raw)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "synthetic"))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meshes = build()
    targets = [out / f"{n}.stl" for n in meshes] + [out / "MANIFEST.json"]
    clash = [p for p in targets if p.exists()]
    if clash and not a.overwrite:
        print(f"refusing to overwrite {len(clash)} existing file(s) in {out} (pass --overwrite)", file=sys.stderr)
        return 2
    manifest = {"is_synthetic": True,
                "note": "SYNTHETIC TEST FIXTURES for ajslice tests — not prints, not measurements, never data",
                "generator": "fixtures/make_synthetic.py", "units": "mm", "files": {}}
    for name, (mesh, entry) in meshes.items():
        data = stl_bytes(mesh)
        (out / f"{name}.stl").write_bytes(data)
        lo, hi = mesh.bounds
        manifest["files"][f"{name}.stl"] = {
            **entry, "faces": int(len(mesh.faces)), "watertight": bool(mesh.is_watertight),
            "bounds_mm": [[round(float(v), 9) for v in lo], [round(float(v), 9) for v in hi]],
            "sha256": hashlib.sha256(data).hexdigest()}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(meshes)} SYNTHETIC meshes + MANIFEST.json to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
