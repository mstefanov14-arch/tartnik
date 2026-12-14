"""v1.6: the review counters (`ajslice review`), the assumptions registry, and the packages a fresh install
needs. Synthetic meshes built here (ours); no third-party model is read."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import importlib
import subprocess
import sys

import pytest
import trimesh

from ajslice.model import ProcessProfile
from ajslice.pipeline import slice_mesh_obj
from ajslice.review import review, review_line


def _p300():
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


def _cyl(r_um, h_um, z0_um=0.0, sections=48):
    m = trimesh.creation.cylinder(radius=r_um / 1000, height=h_um / 1000, sections=sections)
    m.apply_translation([0, 0, (z0_um + h_um / 2) / 1000])
    return m


def _slice(mesh):
    return slice_mesh_obj(mesh, _p300(), name="T", scale=1.0)


def test_a_straight_post_has_no_review_defects():
    r = review(_slice(_cyl(15, 60)))
    assert r["fail"] == 0 and r["drops"] > 0 and r["drops_off"] == 0 and r["wider_starts"] == 0
    assert r["deposit_over_design"] is not None and len(r["sampled_layers"]) >= 10


def test_a_nail_head_is_a_wider_column_start():
    """Review F1: a Ø30 µm stem under a Ø90 µm head.  v1.6 (2026-11-10, after D1 and M1): the stem prints one
    line wide (printed radius 27.5 µm), the head one Arc printing r 45 µm — 17.5 µm past the stem in one layer, more
    than the flat limit (3 steps, 7.1 µm at 2 µm and 40°).  (The 1.5 fixture's Ø60 µm head now prints only 2.5 µm
    wider than its one-line stem, inside D5's WARN band.)"""
    nail = trimesh.util.concatenate([_cyl(15, 60), _cyl(45, 40, z0_um=60)])
    r = review(_slice(nail))
    assert r["wider_starts"] >= 1 and r["wider_largest_um"] > r["step_um"] and r["wider_over_flat"] >= 1


def test_a_thin_tube_is_counted_as_drops_off_the_material():
    """Review F2: a Ø200 µm tube with a 10 µm wall becomes one drop in its own hole on 1.5.0; the counter sees it."""
    outer = _cyl(100, 40, sections=96)
    inner = _cyl(90, 44, z0_um=-2, sections=96)
    tube = outer.difference(inner)
    r = review(_slice(tube))
    if r["columns"]:                 # 1.5.0 prints it as a drop; a fixed classifier prints a wall
        assert r["drops_off"] == r["drops"]
    else:
        assert r["drops_off"] == 0


def test_review_juts_counts_a_ledge_between_one_and_three_steps():
    """A Ø300 µm post under a Ø312 µm one (one body): one layer's deposit juts 6 µm (2.5 steps) — in the band D5 makes a
    WARN.  (Round, so the jut is 6 µm all round; a square's corner would reach 6·√2.)"""
    m = trimesh.boolean.union([_cyl(150, 40, sections=128), _cyl(156, 40, z0_um=40, sections=128)], engine="manifold")
    r = review(_slice(m), juts=True)
    assert r["jut_band_layers"] >= 1 and 2.38 < r["jut_band_largest_um"] <= 3 * 2.39
    assert "one-layer juts" in review_line("x.stl", r)


def test_the_assumptions_registry_holds_entries_by_module_and_name():
    from ajslice import assumptions as A
    e = A.register(A.Assumption("X_TEST", "ajslice.tests", lambda: 3, "× step", "a test entry", "ours"))
    assert A.find("X_TEST") is e and A.find("X_TEST", "ajslice.tests") is e and A.find("X_TEST", "nope") is None
    assert e in A.all_assumptions() and e.value() == 3
    A._REGISTRY.pop(("ajslice.tests", "X_TEST"))


@pytest.mark.parametrize("mod", ["openpyxl", "brotli"])
def test_the_packages_a_fresh_install_lists_are_importable(mod):
    """Review F17: openpyxl (the .xlsx height map) is a dependency, brotli is in `dev`."""
    importlib.import_module(mod)
    text = open(__file__.replace("ajslice/tests/test_v16_wp0.py", "pyproject.toml"), encoding="utf-8").read()
    assert mod in text


def test_the_review_command_prints_one_line(tmp_path):
    m = _cyl(15, 40)
    m.apply_scale(1000.0)                   # an STL in µm-as-mm, scaled back by --height
    f = tmp_path / "post.stl"
    m.export(f)
    p = subprocess.run([sys.executable, "-m", "ajslice.cli", "review", str(f), "--height", "40", "--nozzle", "300",
                        "--droplet", "30", "--layer", "2", "--crit", "40"], capture_output=True, text=True,
                       timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    last = p.stdout.strip().splitlines()[-1]
    assert last.startswith("review: post.stl | 20 layers") and "drops off the material 0 of" in last
