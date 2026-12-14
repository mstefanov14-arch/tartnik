"""Bodies are told apart by where their parts are, not by their order in a list.

`envelope.label_bodies` joins a part to the part of the next layer it overlaps.  Its shortcut for two layers of one
run (the same shape) used to pair the parts by their index in the list; a slice may list the same parts in another
order (QA's hooked model as *Separate parts* at 300 / 220 µm: layer 1), and the part laid apart was then put in another
body there — two bodies' prisms met face to face and the design's STL was withheld.  The shortcut now holds only when
part i lies on part i (`_same_order`); otherwise the parts are paired by overlap.
SYNTHETIC geometry only; every number is ours.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import shapely
import shapely.affinity
import pytest
from shapely.geometry import MultiPolygon, Polygon, box

from ajslice.optimize import envelope as E
from ajslice.optimize.contracts import SectionStack


def _stack(secs):
    return SectionStack(sections=list(secs), z_mm=[0.001 + 0.002 * k for k in range(len(secs))],
                        layer_height_mm=0.002, name="wpe", meta={})


def _groups(parts, ids):
    """The partition of the parts into bodies, as sets of part centroids (rounded), independent of id numbers."""
    out = {}
    for k, ps in enumerate(parts):
        for q, b in zip(ps, ids[k]):
            c = q.centroid
            out.setdefault(b, set()).add((k, round(c.x, 4), round(c.y, 4)))
    return sorted(sorted(g) for g in out.values())


A, B, C = box(0, 0, 0.1, 0.1), box(0.2, 0, 0.3, 0.1), box(0.5, 0, 0.6, 0.1)


def _three_layers(order1):
    """Three layers of one run (the same three squares); layer 1 lists them in `order1`."""
    l0 = MultiPolygon([A, B, C])
    l1 = MultiPolygon([[A, B, C][i] for i in order1])
    return _stack([l0, l1, MultiPolygon([A, B, C])])


def test_parts_in_another_order_on_one_layer_stay_in_their_own_bodies():
    st = _three_layers((2, 0, 1))
    assert len(E.layer_runs(st)) == 1                  # one run: the shortcut's case
    parts, ids, nb = E.label_bodies(st)
    assert [len(p) for p in parts] == [3, 3, 3]
    assert nb == 3
    groups = _groups(parts, ids)
    # every body is one square through all three layers (its three parts share one centroid)
    assert all(len(g) == 3 and len({(x, y) for _, x, y in g}) == 1 for g in groups), groups
    # and each layer-1 part is in the body of the layer-0 part it overlaps
    for j, q in enumerate(parts[1]):
        i = [i for i, p in enumerate(parts[0]) if p.relate_pattern(q, "T********")]
        assert len(i) == 1 and ids[0][i[0]] == ids[1][j]


def test_parts_in_the_same_order_take_the_shortcut(monkeypatch):
    """Same order: no overlap test is made (the shortcut's speed kept), the bodies as before."""
    built = []
    real = shapely.STRtree

    def counting(geoms, *a, **kw):
        built.append(len(geoms))
        return real(geoms, *a, **kw)

    monkeypatch.setattr(shapely, "STRtree", counting)
    parts, ids, nb = E.label_bodies(_three_layers((0, 1, 2)))
    assert nb == 3 and ids == [[0, 1, 2]] * 3
    assert built == []


def test_another_order_falls_back_to_the_overlap_test(monkeypatch):
    built = []
    real = shapely.STRtree

    def counting(geoms, *a, **kw):
        built.append(len(geoms))
        return real(geoms, *a, **kw)

    monkeypatch.setattr(shapely, "STRtree", counting)
    parts, ids, nb = E.label_bodies(_three_layers((1, 2, 0)))
    assert nb == 3
    assert built == [3, 3]                             # layers 0→1 and 1→2 are paired by overlap


def test_same_order_needs_the_part_on_its_partner():
    """`_same_order`: the bounds alone do not do it — the upper part's representative point must lie on the lower
    part (a solid square over a ring of the same bounds is not the same part)."""
    ring = box(0, 0, 0.1, 0.1).difference(box(0.01, 0.01, 0.09, 0.09))
    solid = box(0, 0, 0.1, 0.1)
    assert E._same_order([solid], [solid])
    assert not E._same_order([ring], [solid])
    assert not E._same_order([A, B], [B, A])
    # bounds that move by less than PAIR_TOL_RUNS × RUN_TOL_MM still match; more does not
    from ajslice.optimize.stack import RUN_TOL_MM
    tol = E.PAIR_TOL_RUNS * RUN_TOL_MM
    assert E._same_order([A], [shapely.affinity.translate(A, 0.5 * tol)])
    assert not E._same_order([A], [shapely.affinity.translate(A, 3.0 * tol)])


def test_pair_tolerance_is_a_listed_assumption():
    from ajslice import assumptions as AS
    names = {(a.module, a.name) for a in AS.all_assumptions()}
    assert ("ajslice.optimize.envelope", "PAIR_TOL_RUNS") in names


def test_a_part_laid_apart_in_another_order_meshes_closed():
    """Two bodies, one of them laid apart and listed first on layer 1 only: meshed per body, the shells are closed
    and there are two (the old index pairing put the parts in each other's bodies on layer 1)."""
    from ajslice.model import ProcessProfile
    from ajslice.optimize import stack as S
    prof = ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    big, small = box(0, 0, 0.2, 0.2), box(0.3, 0, 0.36, 0.06)
    st = _stack([MultiPolygon([big, small]), MultiPolygon([small, big]), MultiPolygon([big, small])])
    parts, ids, nb = E.label_bodies(st)
    assert nb == 2 and ids[1] == [ids[0][1], ids[0][0]]
    m = S.stack_to_mesh(st, per_body=True, profile=prof)
    sh = S.mesh_shells(m)
    assert len(sh["shells"]) == 2 and all(s["closed"] for s in sh["shells"]), sh["shells"]


# --------------------------------------------------------------------------- #
# the app's path: the worker's result keeps the precision grids of its geometries
# --------------------------------------------------------------------------- #
def _gridded_stack():
    from ajslice.optimize.contracts import SectionStack
    snapped = shapely.set_precision(box(0, 0, 0.1000003, 0.1), 1e-4)        # a part put on a 0.1 µm grid
    sec = MultiPolygon([snapped, box(0.3, 0, 0.4, 0.1)])                    # a floating collection: part 0 keeps it
    return SectionStack(sections=[sec, sec, box(0, 0, 0.1, 0.1)], z_mm=[0.001, 0.003, 0.005],
                        layer_height_mm=0.002, name="wpe-grid", meta={})


def test_worker_result_keeps_the_grids():
    import pickle
    from ajslice.optimize.candidates import _grid_tree
    from ajslice.optimize.worker import dumps_result
    st = _gridded_stack()
    assert _grid_tree(st.sections[0]) is not None
    plain = pickle.loads(pickle.dumps({"stack": st}, protocol=pickle.HIGHEST_PROTOCOL))["stack"]
    assert _grid_tree(plain.sections[0]) is None                            # what shapely's own pickle does
    back = pickle.loads(dumps_result({"stack": st}))["stack"]
    for a, b in zip(st.sections, back.sections):
        assert _grid_tree(a) == _grid_tree(b)
        assert a.wkb == b.wkb                                               # coordinates bit for bit


def test_worker_result_without_grids_is_the_same_bytes():
    import pickle
    from ajslice.optimize.worker import dumps_result
    st = _three_layers((0, 1, 2))
    obj = {"stack": st, "n": 3, "names": ["a", "b"]}
    assert dumps_result(obj) == pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)


@pytest.mark.nightly
def test_held_and_hooked_design_slices_the_same_after_the_worker():
    """QA's held_and_hooked *Jointed* design at 300-NMC / 225 µm (SYNTHETIC plan fixture; 41 of 62 layers carry
    gridded parts): sliced after the worker's pickle, it is the build the optimizer's process slices (paths 1352);
    through shapely's own pickle it would be another (1384, ours)."""
    import gzip
    import json
    import pickle
    from pathlib import Path
    from ajslice.optimize.candidates import design_plan_stack, plan_counts
    from ajslice.optimize.worker import dumps_result
    from ajslice.pipeline import slice_sections
    fix = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_v170_x"
    doc = json.loads(gzip.decompress((fix / "SYNTH_x_held_and_hooked_nmc225_jointed_plan.json.gz").read_bytes()))
    st, prof = design_plan_stack(doc["design"])
    back = pickle.loads(dumps_result(st))
    c0 = plan_counts(slice_sections(st, prof, name="a"))
    c1 = plan_counts(slice_sections(back, prof, name="a"))
    # 2026-12-13 (1.9): the plan was written before 1.9, whose SHORT warning (a short one-trace stroke on many layers
    # builds up as a cone; on by default) adds 3 SHORT flags and one WARN layer, 9 not 8: the pin is the recorded
    # build plus those (test_v17_x checks that with that check off the plan reopens as its recorded build)
    rec = doc["design"]["build"]
    assert rec["warn_layers"] == 8 and "warn:SHORT" not in rec["flags"]
    pin = {**rec, "warn_layers": 9, "flags": {**rec["flags"], "warn:SHORT": 3}}
    assert c0 == c1 == pin
    assert c1["paths"] == 1352
