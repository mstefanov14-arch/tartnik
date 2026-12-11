#!/usr/bin/env python3
"""
fixtures/make_links_v170.py — the procedural link family (fixtures/synthetic_v170/): two- and three-part linked models
for the joint scorecard (kit/joint_scorecard.py).

Purpose   B-8 ("continued evaluation of how to design pins in other articulated stl files") and the keyring joint of
          user/process recorded date description (docs/v1.7/TARTNIK_v1.7_INSTRUCTIONS.md §2.3). TEST FIXTURES, not data:
          never a print, never a measurement (CLAUDE.md §4). Every file has the SYNTH_v170_ prefix and the STL header
          "SYNTHETIC TEST FIXTURE"; MANIFEST.json lists the construction, the parameters, the links with their roles,
          the sizes measured back from the mesh (ours), the expected outcome as text (formulas over the profile) and
          the SHA-256 (is_synthetic = true). The same formulas, as code, are `expected_link` in kit/joint_scorecard.py.
Units     mm, drawn at µm scale (slice at the model's own height, "native"; the scorecard also runs 0.75 × and 1.5 ×).
Shapes    Rectangular wire loops (square-section frames), each on an arm from a body block standing on the plate:
          * V = a vertical loop (in the x-z plane; its hole runs sideways, along y; its top is a bar over open space)
          * H = a horizontal loop (in the x-y plane; its hole runs up and down), threaded through V: H's end bar
            passes through V's hole and V's right post passes through H's hole, `c` clear all round as modelled.
          The link's axis (y = 0, z = zc) runs through both loops' centres and through the points where the arms meet
          the loops, so turning both loops about it ("tilt") keeps every part attached to its body.
Usage     python3 fixtures/make_links_v170.py [--out DIR] [--overwrite] [--check]     (deterministic bytes)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Optional

import manifold3d as M
import numpy as np
import shapely
import trimesh
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

HEADER = b"SYNTHETIC TEST FIXTURE - ajslice v1.7 link family (fixtures/make_links_v170.py) - not data"
PREFIX = "SYNTH_v170_"
GENERATOR = "fixtures/make_links_v170.py"
U = 1e-3            # µm → mm

# Construction values (µm). Geometry choices of the fixture, not process values; the expected outcomes never use
# them except through the sizes measured back from the mesh.
BASE = dict(w_v=60.0, t_v=40.0, W_v=240.0, H_v=300.0,        # V: post width (x), wire thickness (y), outer W × H
            w_h=60.0, t_h=60.0, hh=88.0, L_h=400.0,          # H: wire width (x across the end bar), thickness (z),
            c=20.0, tilt=0.0, hooked=False, bodies=True,     #    hole across (y), outer length (x)
            apart_um=None)
ARM_UM, ARM_SEC_UM, BODY_X_UM, BODY_Y_UM, BODY_TOP_UM = 150.0, 80.0, 300.0, 300.0, 60.0


# ------------------------------------------------------------------------------------------------ geometry helpers
def bx(x0, y0, z0, x1, y1, z1) -> M.Manifold:
    """An axis-aligned box, µm."""
    return M.Manifold.cube([(x1 - x0) * U, (y1 - y0) * U, (z1 - z0) * U]).translate([x0 * U, y0 * U, z0 * U])


def _tm(m: M.Manifold) -> trimesh.Trimesh:
    mm = m.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(mm.vert_properties)[:, :3], faces=np.asarray(mm.tri_verts),
                           process=True)


def _about_axis(m: M.Manifold, deg: float, zc: float) -> M.Manifold:
    """Turn `m` by `deg` about the line y = 0, z = zc (µm) — the link's axis."""
    if not deg:
        return m
    return m.translate([0, 0, -zc * U]).rotate([deg, 0.0, 0.0]).translate([0, 0, zc * U])


def _zmin(m: M.Manifold) -> float:
    return float(m.bounding_box()[2]) / U


# ------------------------------------------------------------------------------------------------ the two loops
def v_loop(p: dict, zc: float, x_at: float = 0.0, mirror: bool = False) -> M.Manifold:
    """V: outer W_v (x) × H_v (z), posts w_v wide, wire t_v thick (y), centred on the axis at height zc. Hooked: the
    top bar is gone (a U, open upward). With `mirror` its arm side is +x instead of -x (unused here)."""
    W, Hh, w, t = p["W_v"], p["H_v"], p["w_v"], p["t_v"]
    z0 = zc - Hh / 2
    m = bx(x_at, -t / 2, z0, x_at + W, t / 2, z0 + Hh) - bx(x_at + w, -t, z0 + w, x_at + W - w, t, z0 + Hh - w)
    if p.get("hooked"):
        m = m - bx(x_at + w, -t, z0 + Hh - w - 1.0, x_at + W - w, t, z0 + Hh + 1.0)
    return m


def h_loop(p: dict, zc: float, x0: float) -> M.Manifold:
    """H: outer L_h (x) × (hh + 2 w_h) (y), wire w_h wide, t_h thick (z), centred at height zc, from x0."""
    L, w, t, hh = p["L_h"], p["w_h"], p["t_h"], p["hh"]
    Ly = hh + 2 * w
    return bx(x0, -Ly / 2, zc - t / 2, x0 + L, Ly / 2, zc + t / 2) - \
        bx(x0 + w, -hh / 2, zc - t, x0 + L - w, hh / 2, zc + t)


def _arm_x(x_from: float, x_to: float, zc: float, sy: float, sz: float) -> M.Manifold:
    a, b = sorted((x_from, x_to))
    return bx(a, -sy / 2, zc - sz / 2, b, sy / 2, zc + sz / 2)


def _body_x(x_from: float, x_to: float, zc: float) -> M.Manifold:
    a, b = sorted((x_from, x_to))
    return bx(a, -BODY_Y_UM / 2, 0.0, b, BODY_Y_UM / 2, zc + BODY_TOP_UM)


# ------------------------------------------------------------------------------------------------ the families
def keyring(p: dict) -> tuple[list, dict]:
    """A keyring pair: V (part 1, its body to -x) and H (part 2, its body to +x), threaded; or, with `apart_um`, H
    moved along +x until it is that far from V (neighbours, held by nothing)."""
    w_v, t_v, W, Hh, w_h, t_h, hh, L, c = (p[k] for k in ("w_v", "t_v", "W_v", "H_v", "w_h", "t_h", "hh", "L_h", "c"))
    x0 = w_v + c if p.get("apart_um") is None else W + float(p["apart_um"])
    if p.get("apart_um") is None:
        assert x0 + w_h + c <= W - w_v + 1e-9, "V's hole cannot take H's end bar with the clearance"
        assert hh / 2 >= t_v / 2 + c - 1e-9, "H's hole cannot take V's post with the clearance"
        assert x0 + L - w_h >= W + c - 1e-9, "H's hole does not reach past V's right post"
        assert t_h / 2 + c <= Hh / 2 - w_v + 1e-9, "V's hole is too low for H's end bar"
    zc0 = 0.0
    v = v_loop(p, zc0)
    h = h_loop(p, zc0, x0)
    sy_v, sz_h = t_v, t_h
    if p["bodies"]:
        v = v + _arm_x(-ARM_UM, w_v / 2, zc0, sy_v, ARM_SEC_UM)
        h = h + _arm_x(x0 + L - w_h / 2, x0 + L + ARM_UM, zc0, ARM_SEC_UM, sz_h)
    v, h = _about_axis(v, p["tilt"], zc0), _about_axis(h, p["tilt"], zc0)
    zc = -min(_zmin(v), _zmin(h))                      # the lowest loop point on the plate
    v, h = v.translate([0, 0, zc * U]), h.translate([0, 0, zc * U])
    if p["bodies"]:
        v = v + _body_x(-ARM_UM - BODY_X_UM, -ARM_UM + 1.0, zc)
        h = h + _body_x(x0 + L + ARM_UM - 1.0, x0 + L + ARM_UM + BODY_X_UM, zc)
    geo = dict(zc_um=zc, x0_um=x0)
    return [v, h], geo


def two_wires_one_loop(p: dict) -> tuple[list, dict]:
    """V1 – H – V2 in a row: both V's posts pass through H's one hole (two wires in one loop). H's body stands to +y."""
    w_v, t_v, W, Hh, w_h, t_h, hh, L, c = (p[k] for k in ("w_v", "t_v", "W_v", "H_v", "w_h", "t_h", "hh", "L_h", "c"))
    zc = Hh / 2
    x0 = w_v + c                                     # H's left end bar in V1's hole
    v1 = v_loop(p, zc, 0.0)
    xr = x0 + L                                      # H's right end; V2's left post sits w_h + c inside
    v2x = xr - w_h - c - w_v                         # V2's left edge: its left post inside H's hole, c clear of the bar
    v2 = v_loop(p, zc, v2x)
    h = h_loop(p, zc, x0)
    Ly = hh + 2 * w_h
    xm = x0 + L / 2
    h = h + bx(xm - ARM_SEC_UM / 2, hh / 2 + w_h / 2, zc - t_h / 2, xm + ARM_SEC_UM / 2, Ly / 2 + ARM_UM,
               zc + t_h / 2) + bx(xm - BODY_X_UM / 2, Ly / 2 + ARM_UM - 1.0, 0.0, xm + BODY_X_UM / 2,
                                  Ly / 2 + ARM_UM + BODY_Y_UM, zc + BODY_TOP_UM)
    v1 = v1 + _arm_x(-ARM_UM, w_v / 2, zc, t_v, ARM_SEC_UM) + _body_x(-ARM_UM - BODY_X_UM, -ARM_UM + 1.0, zc)
    xe = v2x + W
    v2 = v2 + _arm_x(xe - w_v / 2, xe + ARM_UM, zc, t_v, ARM_SEC_UM) + _body_x(xe + ARM_UM - 1.0,
                                                                                 xe + ARM_UM + BODY_X_UM, zc)
    return [v1, h, v2], dict(zc_um=zc, x0_um=x0, v2_x_um=v2x)


def keyring_two_rings(p: dict) -> tuple[list, dict]:
    """H1 – V – H2: one vertical loop holds two horizontal loops, one from each side (V's hole takes both end bars).
    V's body stands to -y on an arm from the middle of its bottom bar; the H's (tilted by `tilt` about the axis, as
    chain3's rings) have their bodies at the two ends."""
    w_v, t_v, W, Hh, w_h, t_h, hh, L, c = (p[k] for k in ("w_v", "t_v", "W_v", "H_v", "w_h", "t_h", "hh", "L_h", "c"))
    assert W - 2 * w_v >= 2 * w_h + 3 * c - 1e-9, "V's hole cannot take both end bars"
    zc0 = 0.0
    xl = w_v + c                                       # H1's right end bar: x in [xl, xl + w_h]
    h1 = h_loop(p, zc0, xl + w_h - L)
    xr = W - w_v - c - w_h                             # H2's left end bar
    h2 = h_loop(p, zc0, xr)
    h1 = h1 + _arm_x(xl + w_h - L - ARM_UM, xl + w_h - L + w_h / 2, zc0, ARM_SEC_UM, t_h)
    h2 = h2 + _arm_x(xr + L - w_h / 2, xr + L + ARM_UM, zc0, ARM_SEC_UM, t_h)
    h1, h2 = _about_axis(h1, p["tilt"], zc0), _about_axis(h2, p["tilt"], zc0)
    zc = max(Hh / 2, -min(_zmin(h1), _zmin(h2)))      # V on the plate, unless a turned H reaches lower
    v = v_loop(p, zc, 0.0)
    h1, h2 = h1.translate([0, 0, zc * U]), h2.translate([0, 0, zc * U])
    zb = zc - Hh / 2                                 # V's bottom bar
    xm = W / 2
    yb = BODY_Y_UM / 2 + hh / 2 + w_h + ARM_UM       # V's body: clear of the H's in y
    v = v + bx(xm - ARM_SEC_UM / 2, -yb, zb, xm + ARM_SEC_UM / 2, 0.0, zb + w_v) + \
        bx(xm - BODY_X_UM / 2, -yb - BODY_Y_UM / 2, 0.0, xm + BODY_X_UM / 2, -yb + BODY_Y_UM / 2 + 1.0,
           zb + w_v + BODY_TOP_UM)
    x1 = xl + w_h - L - ARM_UM
    h1 = h1 + _body_x(x1 - BODY_X_UM, x1 + 1.0, zc)
    x2 = xr + L + ARM_UM
    h2 = h2 + _body_x(x2 - 1.0, x2 + BODY_X_UM, zc)
    return [h1, v, h2], dict(zc_um=zc, h1_end_um=xl, h2_end_um=xr)


def corner(p: dict) -> tuple[list, dict]:
    """Both holes sideways: V upright in x-z (hole along y) and a second upright loop G in y-z (hole along x), at 90° in
    plan; G's lower bar passes through V's hole, V's top bar through G's hole."""
    w_v, t_v, W, Hh, c = p["w_v"], p["t_v"], p["W_v"], p["H_v"], p["c"]
    gw, gt, gh = p["w_h"], p["t_h"], p["hh"]            # G: wire width (z of its bars), thickness (x), hole across (y)
    v = v_loop(p, Hh / 2, 0.0)
    xm = W / 2
    zg0 = w_v + c                                    # G's lower bar: z in [zg0, zg0 + gw]
    zg_top_in = Hh + c                               # G's hole must reach over V's top bar
    Gy = gh + 2 * gw
    g = bx(xm - gt / 2, -Gy / 2, zg0, xm + gt / 2, Gy / 2, zg_top_in + gw) - \
        bx(xm - gt, -gh / 2, zg0 + gw, xm + gt, gh / 2, zg_top_in)
    assert gh / 2 >= t_v / 2 + c - 1e-9 and gt + 2 * c <= W - 2 * w_v + 1e-9
    # G's body: an arm along +y from its right post at the height of its lower bar, a block on the plate
    ya = Gy / 2 - gw / 2
    g = g + bx(xm - gt / 2, ya, zg0, xm + gt / 2, Gy / 2 + ARM_UM, zg0 + gw) + \
        bx(xm - BODY_X_UM / 2, Gy / 2 + ARM_UM - 1.0, 0.0, xm + BODY_X_UM / 2, Gy / 2 + ARM_UM + BODY_Y_UM,
           zg0 + gw + BODY_TOP_UM)
    v = v + _arm_x(-ARM_UM, w_v / 2, Hh / 2, t_v, ARM_SEC_UM) + _body_x(-ARM_UM - BODY_X_UM, -ARM_UM + 1.0, Hh / 2)
    return [v, g], dict(zc_um=Hh / 2, g_lower_bar_z_um=zg0)


def ball_socket(p: dict) -> tuple[list, dict]:
    """A ball on a stalk (part 1, body to -x) in a closed socket (part 2, body to +x) whose opening is narrower than
    the ball (locked)."""
    Rb, c, Ro, ro, ra = p["ball_r"], p["c"], p["socket_r"], p["open_r"], p["stalk_r"]
    Ri = Rb + c
    zb = Ro
    seg = 64
    ball = M.Manifold.sphere(Rb * U, seg).translate([0, 0, zb * U])
    stalk = M.Manifold.cylinder((Ro + ARM_UM) * U, ra * U, ra * U, seg).rotate([0, -90.0, 0]).translate([0, 0, zb * U])
    a = ball + stalk + _body_x(-Ro - ARM_UM - BODY_X_UM, -Ro - ARM_UM + 1.0, zb)
    shell = M.Manifold.sphere(Ro * U, seg) - M.Manifold.sphere(Ri * U, seg)
    shell = shell - M.Manifold.cylinder(2 * Ro * U, ro * U, ro * U, seg).rotate([0, -90.0, 0])
    shell = shell.translate([0, 0, zb * U])
    b = shell + _arm_x(Ro - 20.0, Ro + ARM_UM, zb, ARM_SEC_UM, ARM_SEC_UM) + \
        _body_x(Ro + ARM_UM - 1.0, Ro + ARM_UM + BODY_X_UM, zb)
    assert ra + c <= ro and ro < Rb
    return [a, b], dict(zc_um=zb)


def tilted_bore(p: dict) -> tuple[list, dict]:
    """v1.7 work-package: blind QA wave 3's M12 (scratch/qa3/models/gen_models.py `tilted_bore`, rebuilt here by the same
    construction): a round peg (part 1, R peg_r) in a blind round bore (part 2, R bore_r, bottom_um clear at its
    bottom, `depth` deep) of a 360 × 360 × 300 µm block; the bore's axis leans `el` from the plate toward azimuth `az`.
    The peg's top end (120 µm above the block's top along the axis) carries a cap disc, an arm to +x and part 1's
    round body on the plate. Part 1 leaves only along the bore's axis (upward): one way off."""
    az, el = math.radians(p["az"]), math.radians(p["el"])
    d = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    top = np.array([0.0, 0.0, 300.0])

    def along(r, L, start):                            # a cylinder along +z, turned so that +z → d
        c_ = M.Manifold.cylinder(L * U, r * U, r * U, 64)
        c_ = c_.rotate([0, 90 - p["el"], 0]).rotate([0, 0, p["az"]])
        return c_.translate([float(start[0]) * U, float(start[1]) * U, float(start[2]) * U])

    def cyl(r, h, x, y, z):
        return M.Manifold.cylinder(h * U, r * U, r * U, 64).translate([x * U, y * U, z * U])
    depth, bot = p["depth"], p["bottom_um"]
    B = bx(-180, -180, 0, 180, 180, 300) - along(p["bore_r"], depth + 300, top - depth * d)
    peg = along(p["peg_r"], depth - bot + 120, top - (depth - bot) * d)
    pend = top + 120 * d
    A = peg + cyl(55, 50, pend[0], pend[1], pend[2] - 25)
    A = A + bx(pend[0], pend[1] - 30, pend[2] - 25, 420, pend[1] + 30, pend[2] + 25)
    A = A + cyl(150, pend[2] + 25, 520, pend[1], 0)
    return [A, B], dict(axis=[round(float(v), 4) for v in d])


def _kr(**kw) -> dict:
    p = dict(BASE)
    p.update(kw)
    return p


# name → (developer, params, hold, what it steps, link roles developer)
FAMILY: dict = {}


def _add(name, developer, params, hold, steps, construction):
    FAMILY[PREFIX + name] = dict(developer=developer, params=params, hold=hold, steps=steps, construction=construction)


_KR = ("keyring pair: V {W_v:g} × {H_v:g} µm (posts {w_v:g} µm, wire {t_v:g} µm thick) threaded with H {L_h:g} µm long "
       "(wire {w_h:g} × {t_h:g} µm, hole {hh:g} µm across), {c:g} µm clear; bodies 300 × 300 µm on arms")
# the keyring pairs: one size stepped at a time from the base (hole across 88 µm: over the slotted loop's 85 µm, under
# the pin's 90 µm at preset 300)
_add("kr_base", keyring, _kr(), "locked", "base", _KR)
for _hh in (60, 80, 95, 140):
    _add(f"kr_hole{_hh}", keyring, _kr(hh=float(_hh), t_v=min(40.0, _hh - 2 * BASE["c"])), "locked",
         "H's hole across", _KR)
for _w in (40, 55, 80):
    _add(f"kr_wire{_w}", keyring, _kr(w_h=float(_w)), "locked", "H's wire width", _KR)
for _W in (160, 195, 300):
    # V's posts take what is left of W_v after H's end bar and the clearance (at most 60 µm)
    _add(f"kr_vwidth{_W}", keyring, _kr(W_v=float(_W), w_v=min(60.0, (_W - BASE["w_h"] - 2 * BASE["c"]) / 2)),
         "locked", "V's width where it is cut", _KR)
# the crossing angle: both loops turned about the link's axis (0° = the keyring pose; at 90° the loops trade places)
for _t in (20, 45, 90):
    _add(f"tilt{_t}", keyring, _kr(hh=140.0, tilt=float(_t)), "locked", "crossing angle", _KR + ", turned {tilt:g}° "
         "about the link's axis")
_add("hooked", keyring, _kr(hh=140.0, hooked=True), "hooked", "how the original holds",
     _KR + "; V has no top bar (a U, open upward): H lifts straight out")
_add("no_bodies", keyring, _kr(hh=140.0, bodies=False), "locked", "the cut cap (loops only, no bodies)",
     "keyring pair, loops only: V {W_v:g} × {H_v:g} µm, H {L_h:g} µm, hole {hh:g} µm across, {c:g} µm clear")
for _g in (40, 150):
    _add(f"neighbours{_g}", keyring, _kr(hh=140.0, apart_um=float(_g)), "none", "held by nothing",
         "the keyring pair's two parts side by side, not threaded: H starts {apart_um:g} µm past V")
_add("corner", corner, _kr(hh=140.0, w_h=60.0, t_h=60.0), "locked", "the hole's axis (both sideways)",
     "V {W_v:g} × {H_v:g} µm upright in x-z and a second upright loop in y-z (hole {hh:g} µm across, wire "
     "{w_h:g} µm), crossing at 90° in plan")
_add("two_wires_one_loop", two_wires_one_loop, _kr(hh=140.0, L_h=520.0), "locked", "two wires in one loop",
     "V – H – V: H {L_h:g} µm long (hole {hh:g} µm across) carries the posts of two V's in its one hole")
_add("keyring_two_rings", keyring_two_rings, _kr(hh=140.0, W_v=300.0), "locked", "a vertical loop holding two",
     "H – V – H: V {W_v:g} µm wide holds the end bars of two H's (hole {hh:g} µm across), one from each side")
_add("chain3_tilt20", keyring_two_rings, _kr(hh=140.0, W_v=300.0, tilt=20.0), "locked", "a chain of three",
     "H – V – H with both H's turned {tilt:g}° about the chain's axis (as SYNTH_v160_chain3's rings)")
_add("ball_socket", ball_socket, dict(ball_r=100.0, c=20.0, socket_r=180.0, open_r=70.0, stalk_r=40.0),
     "locked", "a ball in a socket",
     "a ball R {ball_r:g} µm on a stalk R {stalk_r:g} µm in a socket R {socket_r:g} µm, {c:g} µm clear, opening R "
     "{open_r:g} µm (narrower than the ball)")
# v1.7 work-package (blind QA wave 3, L-3): one way off along an axis none of the hold check's fixed directions takes
_add("tilted_bore", tilted_bore, dict(peg_r=40.0, bore_r=60.0, depth=200.0, bottom_um=20.0, az=20.0, el=72.0),
     "hooked", "a peg in a tilted blind bore",
     "a peg R {peg_r:g} µm in a blind bore R {bore_r:g} µm, {depth:g} µm deep ({bottom_um:g} µm clear at its bottom) "
     "of a block; the bore's axis {el:g}° above the plate toward azimuth {az:g}°: the peg's part leaves only along it")


# ------------------------------------------------------------------------------------------------ links and roles
def links_of(name: str) -> list:
    """The links of a model by construction: parts (1-based, in the order the developer returns them), the original's
    hold, and the roles of §2.3 in the pose as modelled — the *vertical* loop (hole sideways; the channel would go
    through its top) and the *horizontal* loop (hole up and down; its wire slides down the channel). Sizes in µm at
    the native size. `None` where the link has no such loop."""
    f = FAMILY[name]
    p, hold = f["params"], f["hold"]
    vert = lambda part, width, arm: dict(part=part, width_at_cut_um=width, arm_um=arm)
    # v1.7 work-package (2026-11-15): ``rests_on_plate`` — reading 4 of §2.3: the horizontal loop's contour reaches the plate
    # where its part prints apart in its own way up; a loop on an arm from a block (``bodies``) hangs on that block in
    # every way up, so its slotted loop is not built (a case for maintainer); a loop alone lies flat on the plate
    on_plate = not p.get("bodies", True) if "bodies" in p else False
    horiz = lambda part, hole, wire: dict(part=part, hole_across_um=hole, wire_um=wire, rests_on_plate=on_plate)
    if f["developer"] in (ball_socket, tilted_bore):
        return [dict(parts=[1, 2], hold=hold, vertical=None, horizontal=None, shares_hole_with=None)]
    if f["developer"] is corner:
        # both loops stand; the channel would go through V's top bar and G's lower bar slides down it [ASSUMED:
        # reading 2 of §2.3 — V, whose top is the roof over G's bar, is the vertical loop]
        return [dict(parts=[1, 2], hold=hold, vertical=vert(1, p["W_v"], p["t_v"]),
                     horizontal=horiz(2, p["hh"], p["t_h"]), shares_hole_with=None)]
    if f["developer"] is two_wires_one_loop:
        return [dict(parts=[1, 2], hold=hold, vertical=vert(1, p["W_v"], p["t_v"]),
                     horizontal=horiz(2, p["hh"], p["w_h"]), shares_hole_with=None),
                dict(parts=[3, 2], hold=hold, vertical=vert(3, p["W_v"], p["t_v"]),
                     horizontal=horiz(2, p["hh"], p["w_h"]), shares_hole_with=0)]
    if f["developer"] is keyring_two_rings:
        return [dict(parts=[2, 1], hold=hold, vertical=vert(2, p["W_v"], p["t_v"]),
                     horizontal=horiz(1, p["hh"], p["w_h"]), shares_hole_with=None, shares_channel_with=None),
                dict(parts=[2, 3], hold=hold, vertical=vert(2, p["W_v"], p["t_v"]),
                     horizontal=horiz(3, p["hh"], p["w_h"]), shares_hole_with=None, shares_channel_with=0)]
    # keyring pairs
    if p["tilt"] >= 90.0 - 1e-9:
        # turned 90°: H stands (its hole now sideways) and V lies flat — the roles trade places: the channel goes
        # through H's side bar (its top now), V's post slides down it; H's end bar must pass V's hole
        return [dict(parts=[1, 2], hold=hold, vertical=vert(2, p["L_h"], p["w_h"]),
                     horizontal=horiz(1, p["W_v"] - 2 * p["w_v"], p["w_v"]), shares_hole_with=None)]
    # [ASSUMED] at 20° and 45° the roles are those of the keyring pose (V is the vertical loop); 45° is a tie
    return [dict(parts=[1, 2], hold=hold, vertical=vert(1, p["W_v"], p["t_v"]),
                 horizontal=horiz(2, p["hh"], p["w_h"]), shares_hole_with=None)]


# ------------------------------------------------------------------------------------------------ measure back
def top_view(m: trimesh.Trimesh):
    """The part's outline seen from above: the union of its faces projected on the plate (mm)."""
    tris = [Polygon(t[:, :2]) for t in m.triangles]
    return unary_union([t for t in tris if t.area > 1e-14]).buffer(0)


def top_view_holes(parts: list) -> list:
    """Per ordered pair (C, P): the holes through C's top view that P reaches into, with the inscribed diameter (µm,
    ours) — the same reading as the pin code's `loop_hole`, made on the mesh instead of the slice."""
    outs = [top_view(m) for m in parts]
    res = []
    for i, oc in enumerate(outs):
        for j, op in enumerate(outs):
            if i == j:
                continue
            for q in getattr(oc, "geoms", [oc]):
                if q.geom_type != "Polygon":
                    continue
                for ring in q.interiors:
                    H = Polygon(ring)
                    if H.area <= 1e-12 or not op.intersects(H):
                        continue
                    mic = shapely.maximum_inscribed_circle(H)
                    r = float(shapely.Point(mic.coords[0]).distance(shapely.Point(mic.coords[1])))
                    res.append(dict(C=i + 1, P=j + 1, inscribed_diameter_um=round(2 * r / U, 2),
                                    area_um2=round(H.area / U / U, 1)))
    return res


def _runs_on_line(poly, line) -> list:
    g = poly.intersection(line)
    parts = getattr(g, "geoms", [g])
    return sorted(round(p.length / U, 2) for p in parts if p.length > 0)


def measure(name: str, parts: list, parts_m: list, geo: dict) -> dict:
    """Sizes measured back from the mesh (µm, ours): the closest the parts come, the top-view holes, and for the
    keyring pose the stated hole and wire sizes on lines through the loops."""
    f = FAMILY[name]
    p = f["params"]
    out: dict = {}
    # closest approach between every two parts (manifold's exact min_gap, searched up to 1 mm)
    gaps = []
    for i in range(len(parts_m)):
        for j in range(i + 1, len(parts_m)):
            g = float(parts_m[i].min_gap(parts_m[j], 1.0))
            gaps.append(dict(parts=[i + 1, j + 1], closest_um=round(g / U, 2)))
    out["closest"] = gaps
    out["top_view_holes"] = top_view_holes(parts)
    if f["developer"] is keyring and not p["tilt"] and p.get("apart_um") is None:
        zc, x0 = geo["zc_um"], geo["x0_um"]
        # H: on the plane z = zc, the line across its hole at the hole's middle (x) → wire, hole, wire
        sec = parts[1].section(plane_origin=[0, 0, zc * U], plane_normal=[0, 0, 1])
        poly = unary_union([Polygon(pl) for pl in sec.to_2D(to_2D=np.eye(4))[0].polygons_full]) if sec else None
        xm = (x0 + p["w_h"] + (x0 + p["L_h"] - p["w_h"])) / 2 * U
        if poly is not None:
            ln = LineString([(xm, -1.0), (xm, 1.0)])
            runs = _runs_on_line(poly, ln)
            ys = poly.intersection(ln)
            out["h_wire_runs_um"] = runs
            b = ys.bounds
            out["h_hole_across_um"] = round((b[3] - b[1]) / U - sum(runs), 2)
            # H's end bar width along x at y = 0 (the first run from x0)
            lx = _runs_on_line(poly, LineString([(x0 * U - 0.01, 0.0), ((x0 + p["L_h"] / 2) * U, 0.0)]))
            out["h_end_bar_um"] = lx[0] if lx else None
        # V: on the plane y = 0, the line across at its centre height → post, hole, post; up through its middle
        sv = parts[0].section(plane_origin=[0, 0, 0], plane_normal=[0, 1, 0])
        if sv is not None:
            T = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)  # x-z onto the plane
            pv = unary_union([Polygon(pl) for pl in sv.to_2D(to_2D=T)[0].polygons_full])
            # pv is in (x, z)
            line = LineString([(-0.0001, zc * U), ((p["W_v"] + 0.0001) * U, zc * U)])
            # only the loop: the arm meets the left post at the axis, so measure just above the arm
            line = LineString([(0.0, (zc + ARM_SEC_UM / 2 + 10.0) * U), ((p["W_v"] + 1.0) * U,
                                                                      (zc + ARM_SEC_UM / 2 + 10.0) * U)])
            runs = _runs_on_line(pv, line)
            out["v_post_runs_um"] = runs
            g = pv.intersection(line)
            b = g.bounds if not g.is_empty else (0, 0, 0, 0)
            out["v_outer_width_um"] = round((b[2] - b[0]) / U, 2)
            out["v_hole_across_um"] = round(out["v_outer_width_um"] - sum(runs), 2) if len(runs) == 2 else None
        # V's wire thickness (y): across its right post, above the arm
        zt = (zc + ARM_SEC_UM / 2 + 10.0) * U
        st = parts[0].section(plane_origin=[0, 0, zt], plane_normal=[0, 0, 1])
        if st is not None:
            pt = unary_union([Polygon(pl) for pl in st.to_2D(to_2D=np.eye(4))[0].polygons_full])
            xr = (p["W_v"] - p["w_v"] / 2) * U
            r = _runs_on_line(pt, LineString([(xr, -1.0), (xr, 1.0)]))
            out["v_wire_thickness_um"] = r[0] if len(r) == 1 else None
    return out


def stated(name: str) -> dict:
    """The sizes the construction states, for the check against `measure` (µm)."""
    p = FAMILY[name]["params"]
    if FAMILY[name]["developer"] is keyring and not p["tilt"] and p.get("apart_um") is None:
        s = dict(h_hole_across_um=p["hh"], h_wire_runs_um=[p["w_h"], p["w_h"]], h_end_bar_um=p["w_h"],
                 v_outer_width_um=p["W_v"], v_hole_across_um=p["W_v"] - 2 * p["w_v"],
                 v_post_runs_um=[p["w_v"], p["w_v"]], v_wire_thickness_um=p["t_v"])
        if p.get("hooked"):
            s.pop("v_hole_across_um")
        return s
    return {}


# ------------------------------------------------------------------------------------------------ expected (text)
EXPECTED_TEXT = (
    "Per link, at size s (× the native height) and the profile: droplet d, line width L (line_width_um, else "
    "d · 55 / 30), fit f = joint_fit_um, else d / 2 (pins.pin_clearance_mm), cap = pins.CUT_MAX_SHARE. "
    "(1) The original holds neither part (hold 'none') → separate parts, not articulated (B-7 as process rule: "
    "'Separate, not articulated'); so does an original that only hooks them (hold 'hooked': one way off, "
    "process rule: 'separate parts'). "
    "(2) Pin: the widest top-view hole of one part that the other reaches into is at least 2 · (d + f) across "
    "(inscribed, s · the mesh's), the knob (the other part inside the hole part's filled top view grown by f) is at "
    "most cap of that part, and no earlier link holds a pin in the same hole. "
    "The fit is judged as designed: the preset's estimate of the fit as printed (pins.fit_as_printed) warns "
    "and does not decide (process rule: 'As designed, warn if tight'). "
    "(3) Slotted loop (§2.3, after pins): a vertical and a horizontal loop; channel k = max(s · wire, L) + 2 f; "
    "the vertical loop at least k + 2 L wide where it is cut (or it may grow to that, reading 3 [VERIFY]); the "
    "horizontal loop's hole at least max(s · arm, L) + 2 f across; one channel per vertical loop. "
    "(3b) v1.7 work-package: not where the horizontal loop's part already holds a pin of an earlier link, and not where its "
    "contour does not reach the plate as its part prints apart (rests_on_plate false: reading 4, a case for maintainer). "
    "(4) Otherwise loose, with the smallest size s at which (2) or (3) holds. Not expected yet at 1.6.0: slotted "
    "loops (work-package), 'separate, not articulated' (work-package item 8), one pin per hole (work-package item 7).")


# ------------------------------------------------------------------------------------------------ QA's link models
# v1.7 work-package (blind QA wave 3, L-4): three of QA's models (scratch/qa3/gen_models.py `chain3`, `ring_angle`,
# `held_and_hooked`), rebuilt here by the same construction into their own folder (fixtures/synthetic_v170_qa/, own
# manifest; not part of the scorecard's family): holes that take a pin as designed and got none.  SYNTHETIC TEST
# FIXTURES, not data.  Their mesh bytes after the 80-byte header equal QA's files (the check: --qa --check-against).
QA_PREFIX = "SYNTH_v170_qa_"


def _q_cyl(r, h, x=0.0, y=0.0, z=0.0, segs=64) -> M.Manifold:
    return M.Manifold.cylinder(h * U, r * U, r * U, segs).translate([x * U, y * U, z * U])


def _q_hring(Ro, Ri, t, segs, x=0.0, y=0.0, zc=0.0) -> M.Manifold:
    """A horizontal polygon ring (hole axis vertical), circumradii Ro / Ri, thickness t, centred at (x, y, zc)."""
    r = M.Manifold.cylinder(t * U, Ro * U, Ro * U, segs) - \
        M.Manifold.cylinder((t + 2) * U, Ri * U, Ri * U, segs).translate([0, 0, -1 * U])
    return r.translate([0, 0, -t / 2 * U]).translate([x * U, y * U, zc * U])


def _q_vring(Ro, Ri, t, segs, x=0.0, zc=0.0) -> M.Manifold:
    """An upright polygon ring in the x-z plane (hole axis along y), centred at (x, 0, zc)."""
    return _q_hring(Ro, Ri, t, segs).rotate([90.0, 0, 0]).translate([x * U, 0, zc * U])


def qa_chain3() -> list:
    """hexagon ring A (part 1, flat, hole inscribed 155.9 µm) – upright hexagon ring B (part 2, round body to −y) –
    hexagon ring C (part 3, flat, hole 155.9 µm); each on an arm from a round body"""
    zc = 200 * math.sin(math.radians(60))
    B = _q_vring(200, 150, 40, 6, 0, zc)
    B = B + bx(-40, -260, 0, 40, 0, 40) + _q_cyl(200, zc + 60, 0, -440, 0)
    xa = -190
    A = _q_hring(130, 90, 50, 6, xa, 0, zc)
    A = A + bx(xa - 250, -25, zc - 25, xa - 120, 25, zc + 25) + _q_cyl(150, zc + 60, xa - 390, 0, 0)
    xc = 190
    C = _q_hring(130, 90, 50, 6, xc, 0, zc)
    C = C + bx(xc + 120, -25, zc - 25, xc + 250, 25, zc + 25) + _q_cyl(150, zc + 60, xc + 390, 0, 0)
    return [A, B, C]


def qa_ring_angle() -> list:
    """an upright hexagon ring (part 2) on an arm from a round body; a flat hexagon ring (part 1, hole inscribed
    190.5 µm, top view 157.9 µm) turned 25° about the y axis where it passes the upright ring, with its arm and body"""
    zc = 140 * math.sin(math.radians(60)) + 40
    V = _q_vring(140, 95, 40, 6, 0, zc)
    V = V + bx(-260, -20, zc - 30, -130, 20, zc + 30) + _q_cyl(170, zc + 60, -420, 0, 0)
    xh = 125
    H = _q_hring(150, 110, 50, 6, xh, 0, zc) + bx(xh + 140, -25, zc - 25, xh + 260, 25, zc + 25)
    H = H.translate([0, 0, -zc * U]).rotate([0, -25, 0]).translate([0, 0, zc * U])
    ex = (xh + 260) * math.cos(math.radians(25))
    ez = zc + (xh + 260) * math.sin(math.radians(25))
    H = H + _q_cyl(150, ez + 30, ex + 130, 0, 0)
    return [H, V]


def qa_held_and_hooked() -> list:
    """part 2: a round body with an upright hexagon ring on an arm to +x and an upright U cradle on an arm to −x;
    part 1: a flat hexagon ring (hole inscribed 173.2 µm) threaded with part 2's ring (locked); part 3: a flat
    hexagon ring resting in part 2's U, its hole round the U's left post (hooked: lifts up)"""
    zc = 130 * math.sin(math.radians(60))
    xv = 420
    B = _q_cyl(180, zc + 60, 0, 0, 0)
    B = B + _q_vring(130, 85, 40, 6, xv, zc) + bx(170, -20, zc - 30, xv - 120, 20, zc + 30)
    ux = -520
    B = B + bx(ux, -20, 0, ux + 220, 20, 40) + bx(ux, -20, 0, ux + 40, 20, 220) + bx(ux + 180, -20, 0, ux + 220, 20, 220)
    B = B + bx(ux + 215, -20, 100, -170, 20, 150)
    A = _q_hring(140, 100, 50, 6, xv + 120, 0, zc)
    A = A + bx(xv + 250, -25, zc - 25, xv + 380, 25, zc + 25) + _q_cyl(150, zc + 60, xv + 520, 0, 0)
    zc3 = 40 + 25 + 25
    xc3 = ux + 20 - 5
    C = _q_hring(150, 100, 50, 6, xc3, 0, zc3)
    C = C + bx(xc3 - 280, -25, zc3 - 25, xc3 - 130, 25, zc3 + 25) + _q_cyl(140, zc3 + 60, xc3 - 410, 0, 0)
    return [A, B, C]


QA_FAMILY = {QA_PREFIX + "chain3": qa_chain3, QA_PREFIX + "ring_angle": qa_ring_angle,
             QA_PREFIX + "held_and_hooked": qa_held_and_hooked}
QA_HEADER = b"SYNTHETIC TEST FIXTURE - ajslice v1.7 QA link models (fixtures/make_links_v170.py --qa) - not data"


def qa_build(name: str) -> tuple[trimesh.Trimesh, list]:
    """(the whole mesh, the parts as manifolds) — dropped to the plate and unioned in order, as QA's generator."""
    parts = QA_FAMILY[name]()
    z0 = min(_zmin(m) for m in parts)
    parts = [m.translate([0, 0, -z0 * U]) for m in parts]
    whole = parts[0]
    for m in parts[1:]:
        whole = whole + m
    return _tm(whole), parts


def qa_main(out: Path, overwrite: bool, against: Optional[Path]) -> int:
    out.mkdir(parents=True, exist_ok=True)
    man = {"is_synthetic": True, "note": "SYNTHETIC TEST FIXTURES for ajslice tests — not prints, not measurements, "
           "never data", "generator": GENERATOR + " --qa", "units": "mm",
           "_doc": "v1.7 work-package: three of blind QA wave 3's linked models, rebuilt by their construction "
                   "(holes that take a pin as designed). Drawn at µm scale; QA's heights 346 / 354 / 225 µm.",
           "files": {}}
    for name, fn in QA_FAMILY.items():
        p = out / f"{name}.stl"
        if p.exists() and not overwrite:
            raise SystemExit(f"{p} exists (use --overwrite)")
        mesh, parts = qa_build(name)
        data = trimesh.exchange.stl.export_stl(mesh)
        data = QA_HEADER.ljust(80, b" ")[:80] + data[80:]
        p.write_bytes(data)
        same = None
        if against is not None:
            q = against / ("SYNTH_qa3_" + name[len(QA_PREFIX):] + ".stl")
            same = q.is_file() and q.read_bytes()[80:] == data[80:]
        man["files"][p.name] = dict(is_synthetic=True, construction=" ".join(fn.__doc__.split()),
                                    parts=len(parts), native_height_um=round(float(mesh.extents[2]) / U, 2),
                                    part_volumes_um3=[round(float(m.volume()) / U ** 3, 0) for m in parts],
                                    extents_mm=[round(float(v), 4) for v in mesh.extents], faces=int(len(mesh.faces)),
                                    watertight=bool(mesh.is_watertight), sha256=hashlib.sha256(data).hexdigest())
        print(f"{p.name}: {man['files'][p.name]['extents_mm']} mm, {len(parts)} parts"
              + ("" if same is None else f", mesh bytes as QA's: {same}"))
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


# ------------------------------------------------------------------------------------------------ build & write
def build(name: str) -> tuple[trimesh.Trimesh, list, list, dict]:
    f = FAMILY[name]
    parts_m, geo = f["developer"](f["params"])
    parts = [_tm(m) for m in parts_m]
    whole = M.Manifold.batch_boolean(parts_m, M.OpType.Add) if hasattr(M.Manifold, "batch_boolean") else None
    if whole is None:
        whole = parts_m[0]
        for m in parts_m[1:]:
            whole = whole + m
    return _tm(whole), parts, parts_m, geo


def _fmt(name: str) -> str:
    f = FAMILY[name]
    return f["construction"].format(**{k: (v if v is not None else 0) for k, v in f["params"].items()})


def entry(name: str, mesh: trimesh.Trimesh, parts: list, parts_m: list, geo: dict, data: bytes) -> dict:
    f = FAMILY[name]
    meas = measure(name, parts, parts_m, geo)
    inter = 0.0
    for i in range(len(parts_m)):
        for j in range(i + 1, len(parts_m)):
            inter += float((parts_m[i] ^ parts_m[j]).volume())
    params = {k: v for k, v in f["params"].items()}
    return dict(is_synthetic=True, construction=_fmt(name), steps=f["steps"], hold=f["hold"], params=params,
                generator=GENERATOR, native_height_um=round(float(mesh.extents[2]) / U, 2),
                parts=len(parts), part_volumes_um3=[round(float(p.volume) / U ** 3, 0) for p in parts],
                part_centroids_um=[[round(float(v) / U, 1) for v in p.centroid] for p in parts],
                links=links_of(name), measured_ours=meas, stated=stated(name),
                parts_overlap_um3=round(inter / U ** 3, 3),
                expected=("separate parts, not articulated" if f["hold"] in ("none", "hooked") else
                          "per link: pin, else slotted loop, else loose — formulas in the manifest's expected_rule"),
                extents_mm=[round(float(v), 4) for v in mesh.extents], faces=int(len(mesh.faces)),
                watertight=bool(mesh.is_watertight), bodies=int(len(mesh.split(only_watertight=False))),
                sha256=hashlib.sha256(data).hexdigest())


def stl_bytes(mesh: trimesh.Trimesh) -> bytes:
    data = trimesh.exchange.stl.export_stl(mesh)
    return HEADER.ljust(80, b" ")[:80] + data[80:]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "synthetic_v170"))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--only", nargs="*", help="build only these names (no manifest written)")
    ap.add_argument("--qa", action="store_true", help="v1.7 work-package: QA's three link models into "
                    "fixtures/synthetic_v170_qa/ (or --out)")
    ap.add_argument("--check-against", default=None, help="with --qa: QA's folder, to compare the mesh bytes")
    a = ap.parse_args()
    if a.qa:
        qout = Path(a.out) if a.out != ap.get_default("out") else Path(__file__).resolve().parent / "synthetic_v170_qa"
        return qa_main(qout, a.overwrite, Path(a.check_against) if a.check_against else None)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"is_synthetic": True,
                "note": "SYNTHETIC TEST FIXTURES for ajslice tests — not prints, not measurements, never data",
                "generator": GENERATOR, "units": "mm",
                "_doc": "SYNTHETIC TEST FIXTURES for v1.7 (work-package): the procedural link family of "
                        "fixtures/make_links_v170.py for kit/joint_scorecard.py. Drawn at µm scale; slice at the "
                        "model's own height (native_height_um) or a multiple of it. Not data, never a print. Every "
                        "measured_ours value is computed from the mesh (ours).",
                "sizes_x_native": [0.75, 1.0, 1.5],
                "expected_rule": EXPECTED_TEXT, "files": {}}
    names = a.only or list(FAMILY)
    for name in names:
        p = out / f"{name}.stl"
        if p.exists() and not a.overwrite:
            raise SystemExit(f"{p} exists (use --overwrite)")
        mesh, parts, parts_m, geo = build(name)
        data = stl_bytes(mesh)
        p.write_bytes(data)
        e = entry(name, mesh, parts, parts_m, geo, data)
        manifest["files"][p.name] = e
        print(f"{p.name}: {e['extents_mm']} mm, {e['faces']} faces, watertight {e['watertight']}, bodies "
              f"{e['bodies']}/{e['parts']}, overlap {e['parts_overlap_um3']} µm³, closest "
              f"{[g['closest_um'] for g in e['measured_ours']['closest']]} µm, holes "
              f"{[(h['C'], h['P'], h['inscribed_diameter_um']) for h in e['measured_ours']['top_view_holes']]}")
    if not a.only:
        (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
