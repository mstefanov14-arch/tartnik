"""
v1.1 P2 (briefs/2026-11-02_v110/FIX8_pinch_mesh.md): a design's mesh with pinch edges — the truss tower's preserve
candidate ("Solid legs + hollow support at 60°", 300-LFP) had 17 edges used by 4 faces, so its STL was refused "not
closed".

The cause (ours): a leaning strut's prism (`stack._pillar_solids`, the hull of its first and last drop) has exactly the
drop's disc as its cross-section once on every layer, mid-slab, at z = za + m·h·n/(n−1).  Where the layer's own
section holds that drop disc (a support built round its struts), the prism's side faces and the section's walls cross
in one line at all 24 corners at once, the manifold union resolves the tie with coincident vertices and the weld onto
the STL grid makes them pinch edges.  The repair (`stack.PINCH_GROW_MM`): a mesh with a pinch edge is rebuilt with its
leaning prisms 50 nm wider; a mesh without one is never rebuilt.

SYNTHETIC inputs only: a block whose sections hold a leaning strut's drops, built here.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("trimesh")
pytest.importorskip("shapely")
pytest.importorskip("manifold3d")

import shapely  # noqa: E402
from shapely.geometry import box  # noqa: E402

from ajslice.optimize import stack as S  # noqa: E402
from ajslice.optimize.contracts import PillarSpec, SectionStack  # noqa: E402
from ajslice.ui import _helpers as H  # noqa: E402

PROFILES = {"300@40": lambda: H.build_profile(300, {}), "300-LFP@55": lambda: H.build_profile("300-LFP", {})}


@pytest.fixture(scope="module", autouse=True)
def v11_prism_axis():
    """v1.6 WP-D (F3, the staircase mesh — D4): the leaning prism's axis now goes through each drop's centre at its
    slice plane, and this fixture no longer pinches at all (`test_v16_wpD`).  The defect and its repair are rebuilt
    here with the v1.1 axis (`stack.PRISM_THROUGH_DROPS = False`), so the repair stays tested."""
    keep = S.PRISM_THROUGH_DROPS
    S.PRISM_THROUGH_DROPS = False
    try:
        yield
    finally:
        S.PRISM_THROUGH_DROPS = keep
#: the strut: 60 drops leaning at 57° (the truss's own step, 1.247 / 0.317 µm a layer) and its drop radius
N_DROPS = 60
STEP_MM = (0.0012473, 0.0003168)
R_MM = 0.015281


def synth_strut_in_block(held: bool = True, h: float = 0.002) -> SectionStack:
    """A 80 × 80 µm block, 60 layers, and a strut leaning out of it from x = 35 µm (a PillarSpec).  ``held``: every
    layer's section also holds the strut's drop disc (block ∪ disc), as the optimizer's supports hold their struts."""
    cents = [(0.035 + i * STEP_MM[0], i * STEP_MM[1]) for i in range(N_DROPS)]
    blk = box(-0.04, -0.04, 0.04, 0.04)
    secs = [S.as_section(shapely.union(blk, S.pillar_disc(c, R_MM)) if held else blk) for c in cents]
    return SectionStack(sections=secs, z_mm=[(k + 0.5) * h for k in range(N_DROPS)], layer_height_mm=h,
                        name="SYNTH_p2_strut", pillars=[PillarSpec(id="S0", k0=0, centers=cents, radius_mm=R_MM)])


def edge_use(mesh) -> dict:
    _u, cnt = np.unique(np.asarray(mesh.edges_sorted), axis=0, return_counts=True)
    return {int(k): int(v) for k, v in zip(*np.unique(cnt, return_counts=True))}


def fails_of(stack, prof) -> set:
    from ajslice.pipeline import slice_sections
    return S.fail_layers_of_statuses(H.layer_status_for(slice_sections(stack, prof))["statuses"])


@pytest.fixture(scope="module")
def prof():
    return PROFILES["300-LFP@55"]()


@pytest.fixture(scope="module")
def held():
    return synth_strut_in_block(True)


@pytest.fixture(scope="module")
def unrepaired(held, prof):
    """The mesh as it was before P2: the repair switched off."""
    keep = S.PINCH_GROW_MM
    S.PINCH_GROW_MM = ()
    try:
        return S.stack_to_mesh(held, per_body=True, profile=prof)
    finally:
        S.PINCH_GROW_MM = keep


@pytest.fixture(scope="module")
def repaired(held, prof):
    return S.stack_to_mesh(held, per_body=True, profile=prof)


def test_a_strut_held_by_its_own_layers_pinched_the_mesh(unrepaired):
    """The defect, rebuilt small: edges used by 4 faces (the truss had 17), counted in the mesh report."""
    use = edge_use(unrepaired)
    assert use.get(4, 0) > 0, use
    assert unrepaired.metadata["mesh_report"].get("pinch_edges", 0) == sum(v for k, v in use.items() if k > 2)


def test_the_pinches_are_where_the_strut_prism_equals_the_layers_drop(unrepaired, held):
    """Every pinch edge ends at a height z = m·h·n/(n−1) (drop m of n, za = 0; within the 10 nm merge): where the
    straight prism's cross-section is exactly drop m's disc, mid-slab (on the truss both ends were there)."""
    F = np.asarray(unrepaired.faces)
    V = np.asarray(unrepaired.vertices)
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    z = V[u[cnt > 2], 2]                                             # (edges, 2 ends)
    h = float(held.layer_height_mm)
    zs = np.arange(N_DROPS) * h * N_DROPS / (N_DROPS - 1)
    d = np.min(np.abs(z[:, :, None] - zs[None, None, :]), axis=2)    # each end's distance to the nearest z*
    assert len(z) and np.all(d.min(axis=1) < 1e-5), np.round(z * 1e3, 4)
    mid = np.mod(z, h)                                               # those ends are mid-slab, not a cap
    near = d < 1e-5
    assert np.all((mid[near] > 1e-5) & (mid[near] < h - 1e-5))


def test_without_the_repair_no_stl_is_written(unrepaired, held, prof):
    """Never a failing STL: the pinched mesh is refused (as the truss's was).  v1.6 WP-D (F3, the staircase mesh):
    `verified_mesh` now also patches a pinch point (PINCH_PATCH_MM; it closes this one too, checked) — both repairs are
    switched off here."""
    with pytest.raises(S.ExportRefused) as ei:
        keep, keep_p = S.PINCH_GROW_MM, S.PINCH_PATCH_MM
        S.PINCH_GROW_MM, S.PINCH_PATCH_MM = (), 0.0
        try:
            S.verified_mesh(held, prof, unrepaired, design_fails=fails_of(held, prof))
        finally:
            S.PINCH_GROW_MM, S.PINCH_PATCH_MM = keep, keep_p
    assert "not closed" in ei.value.reason


@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_the_mesh_has_no_pinch_and_verified_mesh_returns_it(prof_key):
    """Every edge used by exactly two faces, every shell closed, and Export's own check (`verified_mesh`: closed,
    re-cut within a tenth of a trace, no FAIL on reopen the design does not have) passes on this very mesh."""
    p = PROFILES[prof_key]()
    st = synth_strut_in_block(True)
    m = S.stack_to_mesh(st, per_body=True, profile=p)
    assert set(edge_use(m)) == {2}, edge_use(m)
    rep = m.metadata["mesh_report"]
    assert rep["pinch_edges_repaired"] > 0 and "pinch_edges" not in rep
    assert 0 < rep["pinch_grow_mm"] <= 1e-4                       # ≤ 0.1 µm (the brief's bound)
    assert "pinch" in rep["basis"] and "nm wider" in rep["basis"]
    sh = S.mesh_shells(m)
    assert all(s["closed"] for s in sh["shells"]) and len(sh["bodies"]) == 1 and not sh["inside_out"]
    v = S.verified_mesh(st, p, m, design_fails=fails_of(st, p))
    assert len(v.faces) == len(m.faces) and np.array_equal(np.asarray(v.faces), np.asarray(m.faces))
    assert v.metadata["mesh_report"]["verified_tries"][0]["result"] == "ok"


def test_the_repair_only_adds_material(unrepaired, repaired):
    """More material, never less, and only a sliver of it: the strut 50 nm wider."""
    v0, v1 = float(unrepaired.volume), float(repaired.volume)
    assert v1 >= v0
    side = 2 * np.pi * R_MM * N_DROPS * 0.002 * 1.25                 # the strut's side area, generously
    assert v1 - v0 <= side * float(repaired.metadata["mesh_report"]["pinch_grow_mm"]), (v0, v1)


def test_a_mesh_without_a_pinch_is_never_rebuilt(prof):
    """The same strut, its drops NOT in the sections: no pinch, no repair, and the very same STL bytes with the repair
    on or off (`stack.PINCH_GROW_MM`)."""
    st = synth_strut_in_block(False)
    m = S.stack_to_mesh(st, per_body=True, profile=prof)
    rep = m.metadata["mesh_report"]
    assert set(edge_use(m)) == {2}
    assert not any(k.startswith("pinch") for k in rep) and "struts" not in rep["basis"]
    keep = S.PINCH_GROW_MM
    S.PINCH_GROW_MM = ()
    try:
        m0 = S.stack_to_mesh(st, per_body=True, profile=prof)
    finally:
        S.PINCH_GROW_MM = keep
    assert S.stl_bytes(m) == S.stl_bytes(m0)


def test_the_pinch_count_costs_nothing_on_a_closed_mesh(prof, monkeypatch):
    """`_pinch_edges` runs only when a shell came out open: never on a clean mesh."""
    calls = []
    real = S._pinch_edges
    monkeypatch.setattr(S, "_pinch_edges", lambda F: calls.append(len(F)) or real(F))
    S.stack_to_mesh(synth_strut_in_block(False), per_body=True, profile=prof)
    assert calls == []
    S.stack_to_mesh(synth_strut_in_block(True), per_body=True, profile=prof)
    assert len(calls) == 1                     # the pinched build; the rebuilt one came out closed (not counted)
