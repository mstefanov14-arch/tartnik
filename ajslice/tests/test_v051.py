"""
v0.5.1 (2026-10-26) — from the four troubleshooting models (trashbin, FlyinProp, articulated manta,
cup coasters):
  * outlines only, no infill (vase mode) in the app → the pipeline's fill="none" (the CLI's --fill none);
  * the verdict summarises many squared-off fillets in one line (the FlyinProp listed 198, one by one);
  * fillet regions narrower than droplet / 30 are mesh noise, not edge rounds (the manta's 372 of 373).
Synthetic meshes only (SYNTH_ prefix, built here); the third-party models are never in the repository.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math

import numpy as np
import pytest
import trimesh

from ajslice import pipeline
from ajslice.model import ProcessProfile
from ajslice.slicer import fillets as F
from ajslice.ui import _helpers as H


@pytest.fixture
def prof():
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


def _solid_wavy_bin(r=0.5, amp=0.02, n_waves=24, h=0.02, n=240) -> trimesh.Trimesh:
    """A SOLID prism (a vase-mode model) whose outline is a wavy circle: radius r ± amp, n_waves bumps (mm)."""
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    rr = r + amp * np.sin(n_waves * t)
    ring = np.c_[rr * np.cos(t), rr * np.sin(t)]
    # bottom ring 0..n-1, top ring n..2n-1, bottom centre 2n, top centre 2n+1 (no triangulation engine needed)
    v = np.r_[np.c_[ring, np.zeros(n)], np.c_[ring, np.full(n, h)], [[0, 0, 0]], [[0, 0, h]]]
    f = []
    for i in range(n):
        j = (i + 1) % n
        f += [[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]]
    m = trimesh.Trimesh(v, np.asarray(f), process=True)
    m.fix_normals()
    return m


def test_outline_only_prints_the_wavy_edge_as_one_trace_per_layer(prof, tmp_path):
    stl = tmp_path / "SYNTH_wavy_bin.stl"
    _solid_wavy_bin().export(stl)
    full = H.run_pipeline(stl, prof, target_height_mm=None, passes=1, cal_box_mm=None, workers=1)
    shell = H.run_pipeline(stl, prof, target_height_mm=None, passes=1, cal_box_mm=None, workers=1, fill="none")
    assert not full.errors and not shell.errors
    kinds_full = {p.kind for p in full.plan.paths}
    kinds_shell = {p.kind for p in shell.plan.paths}
    assert "fill" in kinds_full                                  # solid sections: outline + infill by default
    assert kinds_shell == {"outline"}                             # vase mode: the outline only
    assert len(shell.plan.paths) == shell.plan.n_layers           # one closed trace per layer
    assert all(p.closed for p in shell.plan.paths)
    # the trace follows the wavy edge, not a circle: its radius varies by about ± amp
    v = np.asarray(shell.plan.paths[0].vertices)
    rad = np.hypot(v[:, 0] - v[:, 0].mean(), v[:, 1] - v[:, 1].mean())
    assert rad.max() - rad.min() > 0.03                           # ≈ 2 × 0.02 mm


def test_run_pipeline_without_fill_keeps_the_pipeline_default(prof, tmp_path, monkeypatch):
    seen = {}

    def fake(path, profile, **kw):
        seen.update(kw)
        raise ValueError("stop here")
    monkeypatch.setattr(pipeline, "slice_stl", fake)
    stl = tmp_path / "SYNTH_box.stl"
    trimesh.creation.box((1, 1, 0.01)).export(stl)
    H.run_pipeline(stl, prof, target_height_mm=None, passes=1, cal_box_mm=None)
    assert "fill" not in seen
    H.run_pipeline(stl, prof, target_height_mm=None, passes=1, cal_box_mm=None, fill="none")
    assert seen["fill"] == "none"


def _fl(kind, h, ks):
    return {"kind": kind, "height_um": h, "layers": list(ks)}


def test_few_fillets_are_listed_one_by_one():
    line = H.fillet_line({"fillets": [_fl("bottom", 10.0, range(5)), _fl("top", 4.0, [40, 41])]})
    assert line.startswith("2 3D edge fillet(s) squared off (bottom edge ≈10.0 µm tall on k 0–4; top edge ≈4.0 µm")


def test_many_fillets_are_summarised_in_one_short_line():
    fl = [_fl("bottom", 3.3 + i * 0.1, range(0, 13)) for i in range(97)] + \
         [_fl("top", 29.7, range(200, 215)) for _ in range(100)] + [_fl("top", 57.9, [430, 431])]
    line = H.fillet_line({"fillets": fl})
    assert line.startswith("198 3D edge fillet(s) squared off (97 bottom, 101 top; ≈3.3–57.9 µm tall on k 0–12, "
                           "200–214, 430–431)")
    assert "summary.json" in line and len(line) < 260               # one line, not 198 entries
    assert line.count("edge ≈") == 0


def _post_with_noise(noise_w_um: float) -> trimesh.Trimesh:
    """A 0.6 mm square post 0.1 mm tall whose bottom edge has a sloped band `noise_w_um` wide and 4 µm tall."""
    a = 0.3
    b = a - noise_w_um / 1000.0
    pts = []
    for half, z in ((b, 0.0), (a, 0.004), (a, 0.1)):
        pts += [(-half, -half, z), (half, -half, z), (half, half, z), (-half, half, z)]
    return trimesh.convex.convex_hull(np.asarray(pts))


@pytest.mark.parametrize("w_um, found", [(0.3, False), (0.9, False), (1.2, True), (20.0, True)])
def test_fillet_regions_narrower_than_droplet_over_30_are_noise(w_um, found):
    m = _post_with_noise(w_um)
    got = F.find_edge_fillets(m, 0.030)
    assert bool(got) is found, [f.as_dict() for f in got]
    assert F.FILLET_MIN_WIDTH_DROPLETS == pytest.approx(1.0 / 30.0)


def test_short_wide_chamfer_is_still_a_fillet():
    """Height is not a noise criterion: a 2 µm tall, 100 µm wide bottom chamfer (the test_v042 foot) stays."""
    m = _post_with_noise(100.0)
    m = trimesh.convex.convex_hull(np.asarray(
        [(x, y, z) for half, z in ((0.2, 0.0), (0.3, 0.002), (0.3, 0.1))
         for x, y in ((-half, -half), (half, -half), (half, half), (-half, half))]))
    got = F.find_edge_fillets(m, 0.030)
    assert [f.kind for f in got] == ["bottom"]


# 2026-11-30 (1.8.1): `test_app_has_the_outline_only_option_off_by_default` drove the retired
# browser app and was removed; docs/v1.8/RETIRED_TESTS.md says what it checked and what covers it
# in the desktop app now.
