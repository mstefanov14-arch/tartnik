"""
Blind tester v0.3 (2026-10-24) — shared helpers for the test_v03_* files, plus sanity tests of my own test
geometry.  I did not build ajslice; everything here is my own construction, used to check the tool against
the user's five v0.3 requirements (docs/SPEC.md "v0.3").

* Meshes are SYNTHETIC test geometry (file prefix BT3_SYNTH_), never data.  mm inside meshes (the tool's
  internal unit), µm in CLI arguments.
* My own `.lsp` entity counter (Arc / LWPOLYLINE entmake calls, copy passes) and header reader.
* A CLI runner (subprocess, `python -m ajslice.cli`, the way the README and the console run it).
* Expected failing layers are computed here from the geometry (the slicer's layer rule is the documented
  one: mid-layer heights z_k = (k + 0.5)·dz from the mesh base — README / SPEC; I re-derive it, I do not
  import it).

Scratch output goes to /tmp/ajslice_T3 (env AJSLICE_T3_SCRATCH overrides).  The third-party test model is
never referenced from a committed test.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
import trimesh

REPO = Path(__file__).resolve().parents[3]
# edit 2026-10-25 (v0.4): one scratch folder per checkout, so parallel checkouts never share it
import hashlib as _hashlib
SCRATCH = Path(os.environ.get("AJSLICE_T3_SCRATCH", "/tmp/ajslice_T3_" + _hashlib.sha1(str(Path(__file__).resolve().parents[3]).encode()).hexdigest()[:8]))
SCRATCH.mkdir(parents=True, exist_ok=True)

DROPLET_UM, LAYER_UM, CRIT_DEG = 30.0, 2.0, 40.0          # the user's three values in every test here
PROFILE_ARGS = ("--nozzle", "300", "--droplet", "30", "--layer", "2", "--crit", "40")


# --------------------------------------------------------------------------- #
# meshes (my own constructions)
# --------------------------------------------------------------------------- #
def stacked_rings(rings, n_sec: int = 64) -> trimesh.Trimesh:
    """Closed solid through horizontal circular rings [(z_mm, cx_mm, cy_mm, r_mm), …] (z increasing): the
    lateral surface joins consecutive rings with straight quads (so every horizontal section between two
    rings is a circle of the interpolated centre / radius), flat caps at both ends fanned from the centre."""
    phis = np.linspace(0.0, 2.0 * np.pi, n_sec, endpoint=False)
    V, F = [], []
    for z, cx, cy, r in rings:
        V += [(cx + r * math.cos(p), cy + r * math.sin(p), z) for p in phis]
    m = len(rings)
    for j in range(m - 1):
        for i in range(n_sec):
            i2 = (i + 1) % n_sec
            a, b, c, d = j * n_sec + i, j * n_sec + i2, (j + 1) * n_sec + i2, (j + 1) * n_sec + i
            F += [(a, b, c), (a, c, d)]
    cb = len(V)
    V.append((rings[0][1], rings[0][2], rings[0][0]))
    ct = len(V)
    V.append((rings[-1][1], rings[-1][2], rings[-1][0]))
    top0 = (m - 1) * n_sec
    for i in range(n_sec):
        i2 = (i + 1) % n_sec
        F += [(cb, i2, i), (ct, top0 + i, top0 + i2)]
    mesh = trimesh.Trimesh(np.asarray(V, float), np.asarray(F), process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def revolve(profile_rz, n_sec: int = 128) -> trimesh.Trimesh:
    """Closed solid of revolution of a closed (r, z) polygon (mm, all r > 0) about Z."""
    P = list(profile_rz)
    m = len(P)
    phis = np.linspace(0.0, 2.0 * np.pi, n_sec, endpoint=False)
    V = [(r * math.cos(p), r * math.sin(p), z) for (r, z) in P for p in phis]
    F = []
    for j in range(m):
        j2 = (j + 1) % m
        for i in range(n_sec):
            i2 = (i + 1) % n_sec
            a, b, c, d = j * n_sec + i, j * n_sec + i2, j2 * n_sec + i2, j2 * n_sec + i
            F += [(a, b, c), (a, c, d)]
    mesh = trimesh.Trimesh(np.asarray(V, float), np.asarray(F), process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


@dataclass
class LeanCase:
    """A test mesh with the failing band I expect, computed from its geometry (not from the tool)."""
    name: str
    mesh: trimesh.Trimesh
    n_layers: int
    deposit_fail: tuple[int, int]        # layers whose step to k−1 leans below critical (ANGLE / SUPPORT)
    overhang_layers: tuple[int, int]     # layer slabs [k·dz, (k+1)·dz) entered by mesh faces below critical
    deposit_codes: tuple[str, ...]
    notes: list = field(default_factory=list)

    @property
    def band(self) -> tuple[int, int]:
        return (min(self.deposit_fail[0], self.overhang_layers[0]), max(self.deposit_fail[1], self.overhang_layers[1]))


def z_mid_um(k: int, dz_um: float = LAYER_UM) -> float:
    """The documented layer rule: layer k is sliced at (k + 0.5)·dz above the mesh base."""
    return (k + 0.5) * dz_um


def _failing_steps(offset_um, n_layers: int, dz_um: float = LAYER_UM, crit_deg: float = CRIT_DEG) -> list[int]:
    """Layers k ≥ 1 whose XY step from layer k−1 exceeds dz / tan(crit) (lean below critical)."""
    lim = dz_um / math.tan(math.radians(crit_deg))
    return [k for k in range(1, n_layers)
            if abs(offset_um(z_mid_um(k, dz_um)) - offset_um(z_mid_um(k - 1, dz_um))) > lim * (1 + 1e-9)]


def _overhang_slabs(z_lo_um: float, z_hi_um: float, dz_um: float = LAYER_UM) -> tuple[int, int]:
    """Slabs [k·dz, (k+1)·dz) that a face spanning [z_lo, z_hi] enters (ending on a boundary does not enter)."""
    return int(math.floor(z_lo_um / dz_um + 1e-9)), int(math.ceil(z_hi_um / dz_um - 1e-9)) - 1


def cylinder_lean_mid(lean_deg: float = 30.0, d_um: float = 60.0, h1_um: float = 100.0, h2_um: float = 100.0,
                      h3_um: float = 100.0, n_sec: int = 64) -> LeanCase:
    """Vertical Ø d pillar, then a section of height h2 whose circular sections drift at `lean_deg` from the
    substrate (sheared cylinder), then vertical again.  A strut / pillar for the slicer (Ø60 µm ≤ 4 droplets)."""
    r = d_um / 2000.0
    c = 1.0 / math.tan(math.radians(lean_deg))
    z1, z2, z3 = h1_um, h1_um + h2_um, h1_um + h2_um + h3_um
    dx = h2_um * c
    rings = [(0.0, 0.0, 0.0, r), (z1 / 1000, 0.0, 0.0, r), (z2 / 1000, dx / 1000, 0.0, r), (z3 / 1000, dx / 1000, 0.0, r)]
    mesh = stacked_rings(rings, n_sec)

    def off(z):
        return 0.0 if z <= z1 else (min(z, z2) - z1) * c
    n = int(math.floor(z3 / LAYER_UM + 1e-6))
    fails = _failing_steps(off, n)
    oh = _overhang_slabs(z1, z2) if lean_deg < CRIT_DEG else (n, -1)
    return LeanCase(f"BT3_SYNTH_cyl_lean{lean_deg:g}_mid", mesh, n, (min(fails), max(fails)) if fails else (n, -1),
                    oh, ("ANGLE", "SUPPORT"),
                    [f"step in the leaning part {LAYER_UM * c:.3f} um vs limit {LAYER_UM / math.tan(math.radians(CRIT_DEG)):.3f} um"])


def cylinder_segments(segments, d_um: float = 60.0, n_sec: int = 48, name: str = "BT3_SYNTH_cyl_segments"):
    """Ø d pillar of stacked segments [(height µm, lean ° from the substrate; 90 = vertical), …]; every
    leaning segment drifts in +x.  Returns (mesh, n_layers, [expected failing deposit layer ranges])."""
    r = d_um / 2000.0
    rings, z, x = [(0.0, 0.0, 0.0, r)], 0.0, 0.0
    knots = [(0.0, 0.0)]
    for h, lean in segments:
        z += h
        x += 0.0 if lean >= 90 else h / math.tan(math.radians(lean))
        rings.append((z / 1000, x / 1000, 0.0, r))
        knots.append((z, x))
    mesh = stacked_rings(rings, n_sec)

    def off(zz):
        for (za, xa), (zb, xb) in zip(knots, knots[1:]):
            if zz <= zb:
                return xa + (xb - xa) * (zz - za) / (zb - za)
        return knots[-1][1]
    n = int(math.floor(z / LAYER_UM + 1e-6))
    fails = _failing_steps(off, n)
    runs, cur = [], None
    for k in fails:
        if cur and k == cur[1] + 1:
            cur[1] = k
        else:
            cur = [k, k]
            runs.append(cur)
    return mesh, n, [tuple(r_) for r_ in runs]


def bowl_wall(steep_deg: float = 70.0, shallow_deg: float = 30.0, r0_um: float = 300.0, w_um: float = 40.0,
              h1_um: float = 100.0, h2_um: float = 50.0, n_sec: int = 128) -> LeanCase:
    """Thin bowl wall (no floor) leaning OUTWARD: `steep_deg` from the substrate for the first h1, then
    `shallow_deg` for h2 (steep at the bottom, shallow at the top).  Horizontal wall width w ≤ 2 droplets →
    one closed ring per layer."""
    c1, c2 = 1.0 / math.tan(math.radians(steep_deg)), 1.0 / math.tan(math.radians(shallow_deg))
    r1 = r0_um + h1_um * c1
    r2 = r1 + h2_um * c2
    prof = [(r0_um, 0.0), (r0_um + w_um, 0.0), (r1 + w_um, h1_um), (r2 + w_um, h1_um + h2_um),
            (r2, h1_um + h2_um), (r1, h1_um)]
    mesh = revolve([(r / 1000.0, z / 1000.0) for r, z in prof], n_sec)

    def off(z):
        return z * c1 if z <= h1_um else h1_um * c1 + (z - h1_um) * c2
    n = int(math.floor((h1_um + h2_um) / LAYER_UM + 1e-6))
    fails = _failing_steps(off, n)
    oh = _overhang_slabs(h1_um, h1_um + h2_um) if shallow_deg < CRIT_DEG else (n, -1)
    return LeanCase(f"BT3_SYNTH_bowl{steep_deg:g}_{shallow_deg:g}", mesh, n,
                    (min(fails), max(fails)) if fails else (n, -1), oh, ("SUPPORT",),
                    [f"ring step at the top {LAYER_UM * c2:.3f} um, at the bottom {LAYER_UM * c1:.3f} um"])


def vertical_cylinder(d_um: float = 60.0, h_um: float = 400.0, n_sec: int = 48, x_um: float = 0.0,
                      y_um: float = 0.0) -> trimesh.Trimesh:
    r = d_um / 2000.0
    return stacked_rings([(0.0, x_um / 1000, y_um / 1000, r), (h_um / 1000, x_um / 1000, y_um / 1000, r)], n_sec)


def disc(d_um: float, h_um: float, n_sec: int = 96) -> trimesh.Trimesh:
    return vertical_cylinder(d_um, h_um, n_sec)


def pillar_field(n: int = 12, pitch_um: float = 200.0, d_um: float = 60.0, h_um: float = 600.0,
                 n_sec: int = 24, lean_every: int = 3, lean_deg: float = 60.0) -> trimesh.Trimesh:
    """n × n pillars (every `lean_every`-th one leaning) — a model big enough to make the per-layer stages
    long (the parallel pool only starts for a stage projected > ~10 s)."""
    parts = []
    c = 1.0 / math.tan(math.radians(lean_deg))
    r = d_um / 2000.0
    for i in range(n):
        for j in range(n):
            x, y = (i - n / 2) * pitch_um / 1000, (j - n / 2) * pitch_um / 1000
            dx = (h_um / 1000) * c if (i * n + j) % lean_every == 0 else 0.0
            parts.append(stacked_rings([(0.0, x, y, r), (h_um / 1000, x + dx, y, r)], n_sec))
    return trimesh.util.concatenate(parts)


def extrude_star(poly_um, h_um: float) -> trimesh.Trimesh:
    """Closed vertical prism of a polygon [(x, y) µm, CCW, no repeat of the first point] that is star-shaped
    about its FIRST vertex (caps fanned from it — no triangulation engine needed)."""
    P = [(x / 1000.0, y / 1000.0) for x, y in poly_um]
    n, h = len(P), h_um / 1000.0
    V = [(x, y, 0.0) for x, y in P] + [(x, y, h) for x, y in P]
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [(i, j, n + j), (i, n + j, n + i)]
    for i in range(1, n - 1):
        F += [(0, i + 1, i), (n, n + i, n + i + 1)]
    m = trimesh.Trimesh(np.asarray(V, float), np.asarray(F), process=True)
    trimesh.repair.fix_normals(m)
    return m


def scale_case_mesh():
    """Four vertical prisms 300 µm tall (my construction for the auto-scale check):
    300 µm square (area 90,000 µm²), an L with 40 µm arms 400 µm long (30,400 µm²), 100 µm square (10,000),
    50 µm square (2,500).  My expected minimum printable scale at a 30 µm min trace and 95 % of the area:
    per contour s_c = (min trace / 2) / (largest inscribed circle radius); the L's inscribed circle sits in
    its corner, r = 40·√2 / (1 + √2) µm = 23.43 µm (an MRR-only width rule would give 400 µm — wrong);
    sorted by s_c: square 300 (0.100, 67.7 %), square 100 (0.300, 75.2 %), L (0.640, 98.1 %) → s* = 0.6402."""
    parts = [extrude_star([(0, 0), (300, 0), (300, 300), (0, 300)], 300.0),
             extrude_star([(500, 0), (900, 0), (900, 40), (540, 40), (540, 400), (500, 400)], 300.0),
             extrude_star([(0, 500), (100, 500), (100, 600), (0, 600)], 300.0),
             extrude_star([(300, 700), (350, 700), (350, 750), (300, 750)], 300.0)]
    m = trimesh.util.concatenate(parts)
    # edit 2026-10-25 (v0.4: minimum wall thickness is the main constraint): the suggestion
    # now asks what share of the AREA is at least min-trace thick (opening by the min trace). The L's 40 µm arms must reach
    # 30 µm -> s_L = 30 / 40 = 0.75; sorted: square 300 (0.100, 67.7 %), square 100 (0.300, 75.2 %), L (0.750, 98.1 %)
    # -> s* = 0.75 (was 15 / r_corner = 0.6402 under the old any-part-survives rule).
    s_star = 30.0 / 40.0
    return m, s_star


def my_overhang(mesh: trimesh.Trimesh, critical_deg: float = CRIT_DEG) -> tuple[float, int]:
    """(area fraction, face count) of DOWN-facing faces whose inclination from the substrate — the angle
    between the outward normal and −Z — is below critical; faces lying on the substrate excluded.  My own
    cross-product normals."""
    tri = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    ok = area > 0
    n = np.zeros_like(cr)
    n[ok] = cr[ok] / (2.0 * area[ok])[:, None]
    incl = np.degrees(np.arccos(np.clip(-n[:, 2], -1.0, 1.0)))
    on_base = np.all(tri[:, :, 2] <= tri[:, :, 2].min() + 1e-9, axis=1)
    fail = (n[:, 2] < -1e-9) & (incl < critical_deg) & ~on_base
    return float(area[fail].sum() / area.sum()), int(fail.sum())


def write_mesh(mesh: trimesh.Trimesh, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(path))
    return path


# --------------------------------------------------------------------------- #
# my own .lsp counting
# --------------------------------------------------------------------------- #
@dataclass
class LspCount:
    arcs: int
    polylines: int
    calib_polylines: int
    copies: int
    header_arcs: int
    header_polys: int
    header_passes: int
    header_predicted: int
    command: str

    @property
    def entities(self) -> int:
        """Geometry entities AutoCAD holds after the copy passes (the CALIB_BOX square excluded)."""
        return (self.arcs + self.polylines) * (1 + self.copies)


def count_lsp(path: Path) -> LspCount:
    """Count `(entmake … "Arc" …)` and `(entmake … "LWPOLYLINE" …)` in the code (comment lines skipped),
    the copy passes `(repeat N (command "._copy" …))` and read the header's PREDICTED line."""
    text = Path(path).read_text(encoding="ascii")
    code = [ln for ln in text.splitlines() if not ln.lstrip().startswith(";")]
    arcs = polys = cal = 0
    layer = "0"
    for i, ln in enumerate(code):
        m = re.search(r'\(command "\._-layer" "_s" "([^"]+)" ""\)', ln)
        if m:
            layer = m.group(1)
        arcs += ln.count('(cons 0 "Arc")')
        n = ln.count('(cons 0 "LWPOLYLINE")')
        if n and layer == "CALIB_BOX":
            cal += n
        else:
            polys += n
    copies = sum(int(m) for m in re.findall(r'\(repeat (\d+)\s*\n\s*\(command "\._copy"', "\n".join(code)))
    h = re.search(r"PREDICTED PRG FEATURES: \((\d+) arcs \+ (\d+) polylines\) x (\d+) = (\d+)", text)
    cmd = re.search(r"\(defun c:([^\s()]+)", text)
    return LspCount(arcs, polys, cal, copies, *(int(g) for g in h.groups()) if h else (-1, -1, -1, -1),
                    cmd.group(1) if cmd else "")


# --------------------------------------------------------------------------- #
# CLI runner
# --------------------------------------------------------------------------- #
@dataclass
class Run:
    rc: int
    out: str
    err: str
    seconds: float = 0.0

    @property
    def both(self) -> str:
        return self.out + "\n" + self.err


def cli(*args, cwd: Path | None = None, timeout: int = 1800, env=None) -> Run:
    import time
    e = dict(os.environ)
    e["PYTHONPATH"] = str(REPO) + (os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
    if env:
        e.update(env)
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, "-m", "ajslice.cli", *map(str, args)], cwd=str(cwd or SCRATCH),
                       capture_output=True, text=True, timeout=timeout, env=e)
    return Run(p.returncode, p.stdout, p.stderr, time.perf_counter() - t0)


def summary(out_dir: Path, name: str) -> dict:
    return json.loads((Path(out_dir) / f"{name}_summary.json").read_text(encoding="utf-8"))


def profile(**kw):
    from ajslice.model import ProcessProfile
    base = dict(arc_diameter_um=DROPLET_UM, layer_height_um=LAYER_UM, critical_angle_deg=CRIT_DEG)
    base.update(kw)
    return ProcessProfile.from_nozzle(base.pop("nozzle", 300), **base)


def loadavg() -> str:
    try:
        return "load %.2f %.2f %.2f on %d CPUs" % (*os.getloadavg(), os.cpu_count() or 0)
    except (OSError, AttributeError):                    # no os.getloadavg on Windows
        return f"load n/a on {os.cpu_count() or 0} CPUs"


def files_under(root: Path) -> set[str]:
    root = Path(root)
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} if root.exists() else set()


# --------------------------------------------------------------------------- #
# sanity tests of my own geometry (so a failure elsewhere is not my mesh)
# --------------------------------------------------------------------------- #
def test_my_cylinder_is_closed_and_as_designed():
    c = cylinder_lean_mid()
    m = c.mesh
    assert m.is_watertight and m.is_winding_consistent and m.volume > 0
    assert abs(m.extents[2] - 0.300) < 1e-9
    assert c.n_layers == 150
    # the expected band (my derivation): steps fail from z = 103 µm (k 51) to z = 199 µm (k 99);
    # faces below 40° span z 100–200 µm → slabs 50..99
    assert c.deposit_fail == (51, 99) and c.overhang_layers == (50, 99), (c.deposit_fail, c.overhang_layers)
    # a section in the leaning part is a circle centred on the drift line
    sec = m.section(plane_origin=[0, 0, 0.150], plane_normal=[0, 0, 1])
    pts = np.asarray(sec.vertices)
    cx = (0.150 - 0.100) / math.tan(math.radians(30.0))
    assert abs(pts[:, 0].mean() - cx) < 1e-6 and np.allclose(np.hypot(pts[:, 0] - cx, pts[:, 1]), 0.030, atol=5e-5)


def test_my_bowl_is_closed_and_as_designed():
    b = bowl_wall()
    m = b.mesh
    assert m.is_watertight and m.volume > 0
    assert abs(m.extents[2] - 0.150) < 1e-9
    assert b.n_layers == 75
    assert b.deposit_fail == (51, 74) and b.overhang_layers == (50, 74), (b.deposit_fail, b.overhang_layers)


def test_my_lsp_counter_on_a_hand_written_snippet(tmp_path):
    """My counter on a snippet I wrote in the emitted format: 2 arcs, 1 polyline, 1 CALIB_BOX square,
    2 copy passes; comment lines that mention entities are not counted."""
    txt = "\n".join([
        ";   PREDICTED PRG FEATURES: (2 arcs + 1 polylines) x 3 = 9",
        '; (entmake (list (cons 0 "Arc")))  <- a comment, not counted',
        "(defun c:Snip ( / ss)",
        '  (command "._-layer" "_s" "CALIB_BOX" "")',
        '  (entmake (append (list (cons 0 "LWPOLYLINE") (cons 100 "AcDbEntity"))',
        "  ))",
        '  (command "._-layer" "_s" "PILLAR_1" "")',
        '  (entmake (list (cons 0 "Arc") (cons 10 (list 0 0 0)) (cons 40 0.015) (cons 50 0) (cons 51 6.1)))',
        '  (entmake (list (cons 0 "Arc") (cons 10 (list 0 0 0)) (cons 40 0.015) (cons 50 1.57) (cons 51 1.4)))',
        '  (command "._-layer" "_s" "PATHS" "")',
        '  (entmake (append (list (cons 0 "LWPOLYLINE") (cons 100 "AcDbEntity"))',
        "  ))",
        "  (repeat 2",
        '    (command "._copy" ss "" (list 0.0 0.0 0) (list 0.0 0.0 0))',
        "  )", ")"])
    f = tmp_path / "Snip.lsp"
    f.write_text(txt, encoding="ascii")
    c = count_lsp(f)
    assert (c.arcs, c.polylines, c.calib_polylines, c.copies) == (2, 1, 1, 2)
    assert c.entities == 9 == c.header_predicted and c.command == "Snip"


if __name__ == "__main__":                                # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))
