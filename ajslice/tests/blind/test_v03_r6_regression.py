"""
Blind v0.3 — regression: one sliced `.lsp` per kind — pillars (Arc per layer), ring walls (one closed
LWPOLYLINE per layer), fills (outline + fill LWPOLYLINEs) — has header count = the Arc + LWPOLYLINE entities I
count myself in the file (× passes through the copy loop), = the summary's predicted features.
(The full existing suite is run separately: `python3 -m pytest -p no:cacheprovider -o addopts="" -q`.)
"""
from __future__ import annotations

import pytest
import trimesh

from . import test_v03_common as C


def _pillars():
    parts = [C.vertical_cylinder(60.0, 200.0, 32, x_um=x, y_um=y) for x in (0, 300, 600) for y in (0, 300)]
    return trimesh.util.concatenate(parts)


KINDS = {
    "pillars": (_pillars, dict(arcs=6 * 100, polys=0)),
    "ring_walls": (lambda: C.bowl_wall(steep_deg=70.0, shallow_deg=60.0, h2_um=50.0).mesh, dict(arcs=0, polys=75)),
    "fills": (lambda: C.disc(600.0, 20.0), dict(arcs=0, polys=None)),
}


@pytest.mark.parametrize("passes", [1, 3])
@pytest.mark.parametrize("kind", list(KINDS))
def test_header_count_equals_my_entity_count(kind, passes, tmp_path):
    build, want = KINDS[kind]
    stl = C.write_mesh(build(), tmp_path / f"BT3_SYNTH_{kind}.stl")
    out = tmp_path / "o"
    r = C.cli("slice", stl, *C.PROFILE_ARGS, "--passes", passes, "--summary-json", "--out", out)
    assert r.rc in (0, 1), r.both[-1500:]
    c = C.count_lsp(out / f"{stl.stem}.lsp")
    s = C.summary(out, stl.stem)
    assert c.command == stl.stem
    assert c.copies == passes - 1 and c.header_passes == passes
    assert (c.header_arcs, c.header_polys) == (c.arcs, c.polylines), c
    assert c.header_predicted == c.entities == s["predicted_features"], (c, s["predicted_features"])
    assert c.calib_polylines == 0                                   # CALIB_BOX off by default
    if want["arcs"] is not None:
        assert c.arcs == want["arcs"]
    if want["polys"] is not None:
        assert c.polylines == want["polys"]
    if kind == "fills":
        assert c.polylines >= 2 * s["layers"] and c.arcs == 0       # outline + at least one fill path per layer
    if kind == "ring_walls":
        assert s["paths"] == s["layers"] and s["columns"] == 0      # ONE closed ring per layer
