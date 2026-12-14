"""
Shared helpers for the blind tests: my own test meshes, my own .lsp parser, an independent overhang
calculation, a VMTools-format .prg synthesiser and a CLI runner.  Nothing here imports the slicer
internals; only the CLI (subprocess) and, where a test needs the in-memory pipeline, `ajslice.pipeline`.

Units: mm in meshes (the tool's internal unit), µm in CLI arguments.  Every mesh is SYNTHETIC test
geometry (file prefix BT_SYNTH_), never data.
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
import trimesh

REPO = Path(__file__).resolve().parents[3]
# edit 2026-10-25 (v0.4): one scratch folder per checkout, so parallel checkouts never share it
import hashlib as _hashlib
SCRATCH = Path(os.environ.get("AJSLICE_BLIND_SCRATCH", "/tmp/ajslice_T_" + _hashlib.sha1(str(Path(__file__).resolve().parents[3]).encode()).hexdigest()[:8]))
SCRATCH.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# meshes (my own constructions; no triangulation engine needed)
# --------------------------------------------------------------------------- #
def loft_prism(profile_xy, h: float, n_sec: int, offset=lambda z: (0.0, 0.0)) -> trimesh.Trimesh:
    """Closed prism between z=0 and z=h: a ring of n_sec points per end (profile_xy(phi) -> (x, y)),
    translated by offset(z); flat caps fanned from the centre."""
    phis = np.linspace(0.0, 2.0 * np.pi, n_sec, endpoint=False)
    V = []
    for z in (0.0, h):
        ox, oy = offset(z)
        for p in phis:
            x, y = profile_xy(p)
            V.append((x + ox, y + oy, z))
    V.append((*offset(0.0), 0.0))
    V.append((*offset(h), h))
    cb, ct = 2 * n_sec, 2 * n_sec + 1
    F = []
    for i in range(n_sec):
        j = (i + 1) % n_sec
        F += [(i, j, n_sec + j), (i, n_sec + j, n_sec + i), (cb, j, i), (ct, n_sec + i, n_sec + j)]
    m = trimesh.Trimesh(np.asarray(V, float), np.asarray(F), process=True)
    trimesh.repair.fix_normals(m)
    return m


def tilted_cylinder(angle_deg: float, d_um: float = 60.0, h_um: float = 400.0, sections: int = 64,
                    x0_um: float = 0.0, y0_um: float = 0.0, direction_deg: float = 0.0) -> trimesh.Trimesh:
    """Right circular cylinder of diameter d whose AXIS is `angle_deg` from the substrate (90 = vertical),
    trimmed by z = 0 and z = h: horizontal sections are ellipses (r / sin θ along the lean, r across) whose
    centres drift z·cot θ — the geometry of a printed leaning strut."""
    r, h = d_um / 2000.0, h_um / 1000.0
    th = math.radians(angle_deg)
    a = r / math.sin(th)
    c = 0.0 if angle_deg >= 90.0 else 1.0 / math.tan(th)
    ca, sa = math.cos(math.radians(direction_deg)), math.sin(math.radians(direction_deg))

    def prof(p):
        u, v = a * math.cos(p), r * math.sin(p)
        return (u * ca - v * sa, u * sa + v * ca)
    return loft_prism(prof, h, sections, lambda z: (x0_um / 1000 + z * c * ca, y0_um / 1000 + z * c * sa))


def oblique_cylinder(angle_deg: float, d_um: float = 60.0, h_um: float = 400.0, sections: int = 64,
                     x0_um: float = 0.0, y0_um: float = 0.0, direction_deg: float = 0.0) -> trimesh.Trimesh:
    """Sheared cylinder: horizontal sections are circles of diameter d whose centres drift z·cot θ."""
    r, h = d_um / 2000.0, h_um / 1000.0
    c = 0.0 if angle_deg >= 90.0 else 1.0 / math.tan(math.radians(angle_deg))
    ca, sa = math.cos(math.radians(direction_deg)), math.sin(math.radians(direction_deg))
    return loft_prism(lambda p: (r * math.cos(p), r * math.sin(p)), h, sections,
                      lambda z: (x0_um / 1000 + z * c * ca, y0_um / 1000 + z * c * sa))


def revolve(profile_rz, n_sec: int = 128) -> trimesh.Trimesh:
    """Closed solid of revolution of a closed (r, z) polygon (all r > 0) about the Z axis."""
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


def cone_wall(angle_deg: float, r0_um: float = 300.0, width_um: float = 50.0, h_um: float = 100.0,
              n_sec: int = 128) -> trimesh.Trimesh:
    """Thin conical (frustum) wall leaning OUTWARD at `angle_deg` from the substrate: horizontal ring
    width `width_um`, inner radius r0 at z = 0, both radii grow by z·cot θ."""
    r0, w, h = r0_um / 1000.0, width_um / 1000.0, h_um / 1000.0
    c = 1.0 / math.tan(math.radians(angle_deg))
    return revolve([(r0, 0.0), (r0 + w, 0.0), (r0 + w + h * c, h), (r0 + h * c, h)], n_sec)


def disc(d_um: float, h_um: float, hole_um: float = 0.0, n_sec: int = 96) -> trimesh.Trimesh:
    """Solid disc (pad) of diameter d, height h; optional concentric through-hole of diameter hole_um."""
    R, h = d_um / 2000.0, h_um / 1000.0
    if hole_um > 0:
        r = hole_um / 2000.0
        return revolve([(r, 0.0), (R, 0.0), (R, h), (r, h)], n_sec)
    return loft_prism(lambda p: (R * math.cos(p), R * math.sin(p)), h, n_sec)


def extrude_xz(profile_xz, depth_um: float) -> trimesh.Trimesh:
    """Extrude a closed (x, z) polygon (µm) along +y by depth.  Caps are fanned from vertex 0, so the
    profile must be star-shaped about its first vertex (true for the ledge profiles used here)."""
    P = [(x / 1000.0, z / 1000.0) for x, z in profile_xz]
    n = len(P)
    dy = depth_um / 1000.0
    V = [(x, 0.0, z) for x, z in P] + [(x, dy, z) for x, z in P]
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [(i, j, n + j), (i, n + j, n + i)]
    for i in range(1, n - 1):
        F += [(0, i + 1, i), (n, n + i, n + i + 1)]
    m = trimesh.Trimesh(np.asarray(V, float), np.asarray(F), process=True)
    trimesh.repair.fix_normals(m)
    return m


def ledge_block(ledge_um: float, base_um: float = 200.0, h_um: float = 200.0, depth_um: float = 200.0):
    """Block with a horizontal ledge (a ceiling, 0° from the substrate) sticking out `ledge_um` at half
    height: the only overhang in the mesh."""
    b, h = base_um, h_um
    return extrude_xz([(0, h), (0, 0), (b, 0), (b, h / 2), (b + ledge_um, h / 2), (b + ledge_um, h)], depth_um)


def write_mesh(mesh: trimesh.Trimesh, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(path))
    return path


# --------------------------------------------------------------------------- #
# independent overhang (area-weighted, my own normals)
# --------------------------------------------------------------------------- #
def overhang_fraction(mesh: trimesh.Trimesh, critical_deg: float, base_tol_mm: float = 1e-6) -> float:
    """Fraction of total surface area on DOWN-facing faces whose inclination from the substrate
    (= angle between the outward normal and -Z) is below `critical_deg`; faces lying on the substrate
    (all three vertices at min z) are excluded.  Normals from my own cross products."""
    tri = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    ok = area > 0
    n = np.zeros_like(cr)
    n[ok] = cr[ok] / (2.0 * area[ok])[:, None]
    down = n[:, 2] < -1e-9
    incl = np.degrees(np.arccos(np.clip(-n[:, 2], -1.0, 1.0)))
    on_base = np.all(tri[:, :, 2] <= tri[:, :, 2].min() + base_tol_mm, axis=1)
    fail = down & (incl < critical_deg) & ~on_base
    return float(area[fail].sum() / area.sum())


# --------------------------------------------------------------------------- #
# my own .lsp parser
# --------------------------------------------------------------------------- #
_NUM = r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
_ARC = re.compile(r'\(entmake \(list \(cons 0 "Arc"\) \(cons 10 \(list (' + _NUM + r') (' + _NUM + r') ' + _NUM +
                  r'\)\) \(cons 40 (' + _NUM + r')\) \(cons 50 (' + _NUM + r')\) \(cons 51 (' + _NUM + r')\)\)\)')
_K = re.compile(r"^\s*; k=(\d+)\s*$")
_SETLAYER = re.compile(r'\(command "\._-layer" "_s" "([^"]+)" ""\)')


@dataclass
class Arc:
    k: int
    x: float
    y: float
    r: float
    a0: float
    a1: float
    layer: str


@dataclass
class Poly:
    k: int
    n_decl: int
    closed: bool
    verts: list
    bulges: list
    layer: str


@dataclass
class Lsp:
    path: Path
    text: str
    arcs: list = field(default_factory=list)
    polys: list = field(default_factory=list)
    copies: int = 0
    command: str = ""
    header_predicted: int = -1
    header_lines: list = field(default_factory=list)

    @property
    def entities(self) -> int:
        """AutoCAD geometry entities after the copy passes (CALIB_BOX and Text excluded)."""
        geo = len(self.arcs) + len([p for p in self.polys if p.layer != "CALIB_BOX"])
        return geo * (1 + self.copies)

    @property
    def calib_boxes(self) -> int:
        return len([p for p in self.polys if p.layer == "CALIB_BOX"])


def parse_lsp(path: Path) -> Lsp:
    """Line-by-line parse of an emitted .lsp: every entmake Arc / LWPOLYLINE with the global k comment
    and the layer it was drawn on, the (repeat N (command "._copy" ...)) passes, the command name and
    the header's predicted count."""
    text = Path(path).read_text(encoding="ascii")
    L = Lsp(Path(path), text)
    lines = text.splitlines()
    L.header_lines = [ln for ln in lines if ln.startswith(";")]
    m = re.search(r"\(defun c:([^\s()]+)", text)
    L.command = m.group(1) if m else ""
    m = re.search(r"PREDICTED PRG FEATURES: .*?= (\d+)", text)
    L.header_predicted = int(m.group(1)) if m else -1
    k, layer = -1, "0"
    i = 0
    while i < len(lines):
        ln = lines[i]
        mk = _K.match(ln)
        if mk:
            k = int(mk.group(1))
        ml = _SETLAYER.search(ln)
        if ml:
            layer = ml.group(1)
        ma = _ARC.search(ln)
        if ma:
            x, y, r, a0, a1 = map(float, ma.groups())
            L.arcs.append(Arc(k, x, y, r, a0, a1, layer))
        if '(cons 0 "LWPOLYLINE")' in ln:
            block = [ln]
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith("))"):
                block.append(lines[j])
                j += 1
            b = "\n".join(block)
            n_decl = int(re.search(r"\(cons 90 (\d+)\)", b).group(1))
            closed = re.search(r"\(cons 70 (\d+)\)", b).group(1) == "1"
            verts = [(float(a), float(c)) for a, c in re.findall(r"\(cons 10 \(list (" + _NUM + r") (" + _NUM + r")\)\)", b)]
            bulges = [float(v) for v in re.findall(r"\(cons 42 (" + _NUM + r")\)", b)]
            L.polys.append(Poly(k, n_decl, closed, verts, bulges, layer))
            i = j
        mr = re.match(r"\s*\(repeat (\d+)\s*$", ln)
        if mr and i + 1 < len(lines) and '"._copy"' in lines[i + 1]:
            L.copies += int(mr.group(1))
        i += 1
    return L


def paren_balance(text: str) -> tuple[int, int]:
    """(final depth, minimum depth) ignoring ;-comments and "strings" (with \\" escapes)."""
    depth, mind, in_str = 0, 0, False
    for line in text.splitlines():
        i = 0
        while i < len(line):
            ch = line[i]
            if in_str:
                if ch == "\\":
                    i += 2
                    continue
                if ch == '"':
                    in_str = False
            else:
                if ch == ";":
                    break
                if ch == '"':
                    in_str = True
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    mind = min(mind, depth)
            i += 1
    return depth, mind


def arcs_by_column(L: Lsp) -> dict[str, list[Arc]]:
    out: dict[str, list[Arc]] = {}
    for a in L.arcs:
        out.setdefault(a.layer, []).append(a)
    return out


# --------------------------------------------------------------------------- #
# VMTools-format .prg synthesiser (one feature per entity, like the reference PRGs)
# --------------------------------------------------------------------------- #
def synth_prg(L: Lsp, path: Path, include_cal_box: bool = False) -> int:
    """Write a .prg with one `!Feature` block per AutoCAD entity (arcs → ARC2, polylines → LIN chain),
    repeated for every copy pass.  Returns the number of features written."""
    out = ["#0", "! Generated by: VMTools (SYNTHETIC - blind-test stand-in, not a machine file)", "",
           "! Estimated Design info", "! Length: 0", "! Pitch: 0.015", ""]
    n = 0

    def feat(lines):
        nonlocal n
        n += 1
        out.extend(lines + ["ENDS (X,Y)", "TILL (^X_AST.#MOVE) & (^Y_AST.#MOVE)",
                            "Start gIntSubBuffer,ShutterClose;TILL PST(gIntSubBuffer).#RUN = 0", "WAIT 0.01",
                            f"!Feature {n}", ""])

    def head(x, y):
        return [f"PTP/ev (X,Y),{x:.5f},{y:.5f},gDblRapidSpeed",
                "Start gIntSubBuffer,ShutterOpen;TILL PST(gIntSubBuffer).#RUN = 0", "WAIT 0.01",
                f"MSEG (X,Y),{x:.5f},{y:.5f}"]
    for _ in range(1 + L.copies):
        for a in L.arcs:
            sx, sy = a.x + a.r * math.cos(a.a0), a.y + a.r * math.sin(a.a0)
            feat(head(sx, sy) + [f"ARC2 (X,Y),{a.x:.5f},{a.y:.5f},{a.a1 - a.a0:.5f}"])
        for p in L.polys:
            if p.layer == "CALIB_BOX":
                continue
            x0, y0 = p.verts[0]
            feat(head(x0, y0) + [f"LIN (X,Y),{x:.5f},{y:.5f}" for x, y in p.verts[1:]])
    if include_cal_box:
        for p in L.polys:
            if p.layer == "CALIB_BOX":
                x0, y0 = p.verts[0]
                feat(head(x0, y0) + [f"LIN (X,Y),{x:.5f},{y:.5f}" for x, y in p.verts[1:]])
    out.append("STOP")
    Path(path).write_text("\n".join(out) + "\n", encoding="ascii")
    return n


# --------------------------------------------------------------------------- #
# CLI runner
# --------------------------------------------------------------------------- #
@dataclass
class Run:
    rc: int
    out: str
    err: str

    @property
    def both(self) -> str:
        return self.out + "\n" + self.err


def cli(*args, cwd: Path | None = None, python: str = sys.executable, timeout: int = 900, env=None) -> Run:
    """python -m ajslice.cli <args> in a subprocess (the way the README and the console run it)."""
    e = dict(os.environ)
    e["PYTHONPATH"] = str(REPO) + (os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
    if env:
        e.update(env)
    p = subprocess.run([python, "-m", "ajslice.cli", *map(str, args)], cwd=str(cwd or SCRATCH),
                       capture_output=True, text=True, timeout=timeout, env=e)
    return Run(p.returncode, p.stdout, p.stderr)


def summary(out_dir: Path, name: str) -> dict:
    return json.loads((Path(out_dir) / f"{name}_summary.json").read_text(encoding="utf-8"))


def profile(**kw):
    from ajslice.model import ProcessProfile
    base = dict(arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    base.update(kw)
    nozzle = base.pop("nozzle", 300)
    return ProcessProfile.from_nozzle(nozzle, **base)


def run_pipeline(mesh, **kw):
    """In-memory pipeline with the user's three values (300 µm nozzle, 30 µm, 2 µm, 40° unless given)."""
    from ajslice.pipeline import slice_mesh_obj
    pkw = {k: kw.pop(k) for k in list(kw) if k in ("arc_diameter_um", "layer_height_um", "critical_angle_deg",
                                                   "min_trace_um", "nozzle", "clearance_um", "pillar_max_diam_um")}
    return slice_mesh_obj(mesh, profile(**pkw), center_xy=kw.pop("center_xy", False), **kw)
