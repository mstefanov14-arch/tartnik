"""1.8 (package E6 stage B; `docs/v1.8/POINTED_TOP.md`): a hollow whose ceiling has a bridge is kept by giving
it a pointed top — the top cut to a point above it, or a pointed ceiling added inside — the one that changes the least
volume and prints; else today's columns or fill.  A cavity (hollow geometry) may stay so long as it is not
a bridge of suspended material.

SYNTHETIC shapes built here as section stacks (nothing is read from a file), at preset 300 (30 µm droplet, 2 µm
layer, 40°) and at preset 300-LFP (55°).  For each: which way is taken, the material before / after, the hollow's
volume kept, 0 FAIL in the redesign's own slice (`openings.redesign`, the design every chain starts from)."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math

import pytest
import shapely
from shapely.geometry import Point, box

from ajslice.model import ProcessProfile
from ajslice.optimize import elements as EL
from ajslice.optimize.contracts import SectionStack
from ajslice.optimize.openings import redesign
from ajslice.optimize.stack import volume_mm3
from ajslice.pipeline import slice_sections

PRESETS = ("300", "300-LFP")


def profile(preset: str) -> ProcessProfile:
    if preset == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle(preset)


def step(p) -> float:
    return p.layer_height_mm / math.tan(math.radians(p.critical_angle_deg))


def _stack(secs, p, name) -> SectionStack:
    dz = p.layer_height_mm
    return SectionStack(sections=list(secs), z_mm=[(k + 0.5) * dz for k in range(len(secs))], layer_height_mm=dz,
                        name=f"SYNTH_{name}")


OUTER = box(0.0, 0.0, 0.3, 0.3)


def cavity(p, voids, n=150):
    """A 300 µm block, layers 0..n−1; `voids(k)` = the cavity's section on layer k (or None)."""
    secs = []
    for k in range(n):
        v = voids(k)
        secs.append(OUTER if v is None or v.is_empty else OUTER.difference(v))
    return secs


def sq(c, h):
    return box(c[0] - h, c[1] - h, c[0] + h, c[1] + h)


def shapes(p):
    """name → sections.  Heights in layers of 2 µm."""
    d = step(p)
    out = {}
    # the triage's sealed 120 µm square cavity, flat roof (layers 20–69, roof 70)
    out["sealed_square"] = cavity(p, lambda k: sq((0.15, 0.15), 0.06) if 20 <= k < 70 else None)
    # a hole along x seen in the yz plane, sealed 50 µm short of both faces: round (Ø 120 µm) and square (120 µm)
    def along_x(halfw):
        def f(k):
            z = (k - 20) * p.layer_height_mm
            w = halfw(z)
            return box(0.05, 0.15 - w, 0.25, 0.15 + w) if w and w > 1e-4 else None
        return f
    out["yz_round"] = cavity(p, along_x(lambda z: math.sqrt(max(0.0, 0.06 ** 2 - (z - 0.06) ** 2)) if 0 <= z <= 0.12
                                        else 0.0), n=170)
    out["yz_square"] = cavity(p, along_x(lambda z: 0.06 if 0 <= z < 0.12 else 0.0), n=170)
    # \/: pointed floor (at the angle), flat top
    t = math.tan(math.radians(p.critical_angle_deg))
    out["yz_valley"] = cavity(p, along_x(lambda z: min(0.06, z / t) if 0 <= z < 0.06 * t else 0.0), n=150)
    # a flat-roofed cavity 12 µm under the top face: the cut would breach it — the ceiling is added inside
    out["near_top"] = cavity(p, lambda k: sq((0.15, 0.15), 0.06) if 20 <= k < 94 else None, n=100)
    # a flat-roofed cavity too shallow for a pointed ceiling inside and too near the top for a cut: today's fill
    out["shallow_near_top"] = cavity(p, lambda k: sq((0.15, 0.15), 0.06) if 88 <= k < 94 else None, n=100)
    # two hollows in one part
    out["two_hollows"] = cavity(p, lambda k: shapely.union_all([sq((0.08, 0.15), 0.04), sq((0.22, 0.15), 0.04)])
                                if 20 <= k < 60 else None, n=130)
    # a hollow whose ceiling already closes within the angle (0.8 δ a side a layer, to a last hole under 30 µm)
    def vault(k):
        if k < 20:
            return None
        h = 0.06 if k < 40 else 0.06 - 0.8 * d * (k - 39)
        return sq((0.15, 0.15), h) if h > 0.010 else None
    out["already_pointed"] = cavity(p, vault, n=160)
    return out


EXPECT = {"sealed_square": "pointed", "yz_round": "pointed", "yz_square": "pointed", "yz_valley": "pointed",
          "near_top": "pointed add", "shallow_near_top": None, "two_hollows": "pointed", "already_pointed": "as is"}


def run_redesign(p, secs, name):
    st = _stack(secs, p, name)
    res = slice_sections(st, p, name=st.name)
    els = EL.find_elements(st, p)
    EL.classify_hollows(els, st, p)
    EL.with_print_shares(els, res, p)
    rd = redesign(st, p, els, slice_fn=lambda s_: slice_sections(s_, p), height_um=len(secs) * 2.0)
    return st, res, els, rd


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("name", list(EXPECT))
def test_pointed_top(preset, name, record_property):
    p = profile(preset)
    secs = shapes(p)[name]
    st, res, els, rd = run_redesign(p, secs, name)
    sp = [e for e in els if e.is_space]
    fails0 = res.layer_status_counts().get("fail", 0)
    exp = EXPECT[name]
    v0, v1 = volume_mm3(st), volume_mm3(rd.stack)
    record_property("numbers", {"fails_before": fails0, "spaces": len(sp),
                                "redesign": [e.redesign for e in sp], "volume_mm3": [v0, v1],
                                "share_redesign": [e.share_redesign for e in sp]})
    if exp == "as is":                                           # nothing to do: the design is not changed
        assert fails0 == 0
        assert rd.stack is st or all(a.equals(b) for a, b in zip(st.sections, rd.stack.sections))
        return
    assert fails0 >= 1                                           # the ceiling is a bridge
    assert sp and all(e.ceiling_ok0 is False for e in sp)
    if exp is None:                                              # neither pointed top prints: not kept this way
        assert not any((e.redesign or "").startswith("pointed") for e in sp), [e.info for e in sp]
        return
    assert all((e.redesign or "").startswith(exp) for e in sp), [(e.redesign, e.info) for e in sp]
    assert all(e.viable and e.share_redesign >= EL.VIABLE_SHARE for e in sp)
    res1 = slice_sections(rd.stack, p, name=st.name)
    assert res1.layer_status_counts().get("fail", 0) == 0
    if exp == "pointed add":
        assert v1 > v0
    rep = [r for r in rd.reports if r.op == "point_hollows"]
    assert rep and "hollow" in rep[0].summary.lower()
