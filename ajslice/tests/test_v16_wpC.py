"""v1.6 — spacing from the printed edge (the clearance checks use the
calibration file, with a distinct gap measured).

The clearance is `clearance_um` (the calibration gap comb's smallest open gap, else the preset's); every pillar gap is
measured edge to edge of what PRINTS — the drop's printed disc (M1: stroke / 2 + ArcR − droplet / 2) — at the three
presets.  Synthetic geometry only (built here).  Numbers are ours.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import pytest
import trimesh

from ajslice.model import ProcessProfile, printed_arc_radius_for
from ajslice.pipeline import slice_mesh_obj

PRESETS = ("300", "300-LFP", "300-NMC")


def _prof(name: str) -> ProcessProfile:
    if name == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle(name)


def _two_posts(d_um: float, centres_um: float, h_um: float):
    """SYNTHETIC: two upright Ø d posts, centres `centres_um` apart (mm units)."""
    parts = []
    for x in (-centres_um / 2.0, centres_um / 2.0):
        c = trimesh.creation.cylinder(radius=d_um / 2000.0, height=h_um / 1000.0, sections=64)
        c.apply_translation([x / 1000.0, 0.0, h_um / 2000.0])
        parts.append(c)
    return trimesh.util.concatenate(parts)


def _clearance(res):
    return [f for f in res.plan.flags if f.code == "CLEARANCE" and f.severity.name == "WARN"]


@pytest.mark.parametrize("preset", PRESETS)
def test_two_30um_pillars_whose_printed_edges_are_closer_than_the_clearance_warn(preset):
    """Review F6: Ø30 µm pillars at 95 µm centres passed (design gap 65 µm ≥ 60); each prints one line wide, so their
    printed edges are 95 − 2·r_print apart — closer than the clearance → a CLEARANCE WARN naming that gap."""
    p = _prof(preset)
    res = slice_mesh_obj(_two_posts(30.0, 95.0, 6 * p.layer_height_um), p, name="TWO", center_xy=False, workers=1)
    assert len(res.plan.columns) == 2
    r_print = printed_arc_radius_for(p, res.plan.columns[0].radius_mm) * 1000.0
    gap = 95.0 - 2.0 * r_print
    assert gap < p.clearance_um                                  # the premise (ours)
    w = _clearance(res)
    assert w and w[0].k == 0 and f"edge gap {gap:.0f} µm" in w[0].message, (gap, [f.message for f in w])


@pytest.mark.parametrize("preset", PRESETS)
def test_pillars_whose_printed_edges_clear_the_clearance_do_not_warn(preset):
    p = _prof(preset)
    res = slice_mesh_obj(_two_posts(30.0, 95.0 + p.clearance_um, 6 * p.layer_height_um), p, name="TWO",
                         center_xy=False, workers=1)
    assert len(res.plan.columns) == 2 and not _clearance(res)


def test_the_flag_says_a_pillar_is_measured_by_its_printed_drop():
    import inspect
    from ajslice.rules import constraints as C
    from ajslice.slicer import widen as W
    for mod in (C, W):                                  # the path-clearance check and the thin-wall trace check
        src = inspect.getsource(mod)
        assert 'f"pillar = its printed drop)"' in src and 'f"pillar = arc radius)"' not in src, mod.__name__
