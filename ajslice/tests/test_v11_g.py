"""
v1.1 G (and check 4): the optimizer offers only designs Export can write, and the export check is fast.

* THE OFFER GATE (`candidates.stl_gate`): a candidate that reaches 0 FAIL in its own slice is sliced once more as its STL
  reopens (`stack.plain_stack`: its plain sections, no strut the slicer is told about).  A new FAIL there: one cheap
  redesign is tried (the plain design repaired), else it is not offered, and the run's notes / skipped say why with the
  layers.
* The medial-axis centrelines (`classify._medial_cover`) without networkx: the same result, point for point, as the
  networkx code (`classify._medial_cover_nx`, kept as the reference).
* The Export note counts the bodies the design counts, and names a small separate piece as one.

SYNTHETIC designs only: built here in code, or the committed fixtures/optimizer/synthetic files (MANIFEST.json).  Nothing
here reads or refers to a third-party model.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import importlib
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("trimesh")
pytest.importorskip("shapely")
pytest.importorskip("manifold3d")

import shapely  # noqa: E402
import trimesh  # noqa: E402
from shapely import affinity  # noqa: E402
from shapely.geometry import LineString, Point, Polygon, box  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from ajslice import pipeline  # noqa: E402
from ajslice.optimize import stack as S  # noqa: E402
from ajslice.optimize.contracts import PillarSpec, SectionStack  # noqa: E402
from ajslice.ui import _helpers as H  # noqa: E402

from ._extrude import extrude  # noqa: E402

C = importlib.import_module("ajslice.slicer.classify")      # (the package re-exports the function `classify`)
REPO = Path(__file__).resolve().parents[2]
OPT_SYN = REPO / "fixtures" / "optimizer" / "synthetic"
PROFILES = {"300@40": lambda: H.build_profile(300, {"critical_angle_deg": 40.0, "arc_diameter_um": 30.0,
                                                    "layer_height_um": 2.0}),
            "300-LFP@55": lambda: H.build_profile("300-LFP", {})}


# --------------------------------------------------------------------------- #
# the medial-axis centrelines: identical to the networkx code
# --------------------------------------------------------------------------- #
def thin_shapes() -> list:
    """SYNTHETIC thin sections that exercise every branch of the cover: rings with spurs and spokes (one cycle carrying
    most or not), symmetric crosses and square rings (equal-length paths: Dijkstra's ties), lattices (many cycles,
    many path-cover rounds), branched strokes, disjoint pieces and stars."""
    rng = np.random.default_rng(7)
    out = []
    for i in range(48):
        kind = i % 8
        if kind == 0:
            r, t = 0.2 + 0.1 * rng.random(), 0.01 + 0.02 * rng.random()
            g = Point(0, 0).buffer(r, quad_segs=int(rng.integers(8, 64))).difference(
                Point(0, 0).buffer(r - t, quad_segs=int(rng.integers(8, 64))))
            for _ in range(int(rng.integers(0, 4))):
                a, ln = rng.random() * 2 * np.pi, 0.01 + 0.2 * rng.random()
                g = g.union(LineString([(r * np.cos(a), r * np.sin(a)), ((r + ln) * np.cos(a), (r + ln) * np.sin(a))])
                            .buffer(t * (0.5 + rng.random()), quad_segs=4))
        elif kind == 1:
            w, h, t = 0.2 + rng.random() * 0.2, 0.2 + rng.random() * 0.2, 0.01 + 0.02 * rng.random()
            g = unary_union([box(-w, -t, w, t), box(-t, -h, t, h)])
        elif kind == 2:
            n, t = int(rng.integers(2, 5)), 0.008 + 0.01 * rng.random()
            g = unary_union([box(-0.3, y - t, 0.3, y + t) for y in np.linspace(-0.3, 0.3, n)]
                            + [box(x - t, -0.3, x + t, 0.3) for x in np.linspace(-0.3, 0.3, n)])
        elif kind == 3:
            p = rng.random((int(rng.integers(3, 8)), 2)) * 0.6
            g = unary_union([LineString([p[j], p[j + 1]]).buffer(0.005 + 0.015 * rng.random(),
                                                                 quad_segs=int(rng.integers(2, 8)))
                             for j in range(len(p) - 1)])
        elif kind == 4:
            s_, t = 0.25, 0.02
            g = box(-s_, -s_, s_, s_).difference(box(-s_ + t, -s_ + t, s_ - t, s_ - t)).union(
                box(s_ - 0.001, -0.005, s_ + 0.05, 0.005)).union(box(-s_ - 0.05, -0.005, -s_ + 0.001, 0.005))
        elif kind == 5:
            outer = affinity.scale(Point(0, 0).buffer(1.0, 64), 0.25, 0.15)
            g = outer.difference(outer.buffer(-(0.01 + 0.02 * rng.random()), 32)).union(box(0.24, -0.01, 0.27, 0.01))
        elif kind == 6:
            g = unary_union([LineString([(x, 0), (x + 0.1, 0.2 * rng.random())]).buffer(0.01, quad_segs=3)
                             for x in np.linspace(0, 0.5, 4)])
        else:
            k = int(rng.integers(5, 12))
            ang = np.linspace(0, 2 * np.pi, 2 * k, endpoint=False)
            rad = np.where(np.arange(2 * k) % 2 == 0, 0.3, 0.15)
            star = Polygon(np.c_[rad * np.cos(ang), rad * np.sin(ang)])
            g = star.difference(star.buffer(-0.01 - 0.01 * rng.random()))
        out += [q for q in shapely.get_parts(g) if q.geom_type == "Polygon" and q.area > 0]
    return out


def test_medial_cover_is_the_networkx_cover_point_for_point(monkeypatch):
    """Every medial graph of the SYNTHETIC thin shapes, covered by both: the same paths, the same points, the same
    types, the same order (repr) — and the new code is faster."""
    seen = {"n": 0, "new": 0.0, "old": 0.0, "pts": 0}
    new_cover, old_cover = C._medial_cover, C._medial_cover_nx

    def both(Sx, clearance, poly, d, w):
        t0 = time.perf_counter()
        a = new_cover(Sx, clearance, poly, d, w)
        t1 = time.perf_counter()
        b = old_cover(Sx, clearance, poly, d, w)
        seen["new"] += t1 - t0
        seen["old"] += time.perf_counter() - t1
        seen["n"] += 1
        seen["pts"] += sum(len(p) for p in b)
        assert repr(a) == repr(b)
        return b
    monkeypatch.setattr(C, "_medial_cover", both)
    for q in thin_shapes():
        for mp in (3000, 12000):
            C._medial_paths(q, 0.03, mp)
    assert seen["n"] >= 90 and seen["pts"] > 10_000, seen
    assert seen["new"] < seen["old"], seen


def test_the_ring_with_a_spur_still_goes_through_simple_cycle(monkeypatch):
    """The fast cover keeps `_simple_cycle` as the ring test (test_slicer patches it): a ring with a bump is not a plain
    cycle, and it is still ONE closed ring."""
    ring = Point(0, 0).buffer(0.32, quad_segs=64).difference(Point(0, 0).buffer(0.28, quad_segs=64))
    bumpy = ring.union(box(0.31, -0.02, 0.345, 0.02))
    calls = []
    orig = C._simple_cycle
    monkeypatch.setattr(C, "_simple_cycle", lambda h: (calls.append(orig(h)), calls[-1])[1])
    paths = C.wall_centrelines(bumpy, 0.03)
    assert calls and calls[0] is None
    assert len(paths) == 1 and paths[0][0] == paths[0][-1]


@pytest.mark.parametrize("frac", [0.4, 0.7])
def test_find_thin_walls_traces_the_same_paths_as_before(monkeypatch, frac):
    """A SYNTHETIC part with many thin walls of a wider section (test_v11_s1's hull: 20 walls), sliced with the new cover
    and with the networkx one: the same plan (paths, points, flags) — so the same .lsp."""
    from ajslice.lisp.emit import emit_lisp
    from ajslice.tests.test_v11_s1 import hull_mesh
    prof = PROFILES["300@40"]()

    def plan_of(tmp):
        res = pipeline.slice_mesh_obj(hull_mesh(frac * prof.line_width_mm), prof, workers=1)
        n = sum(len(getattr(L, "thin_walls", None) or []) for L in res.plan.layers)
        emit_lisp(res.plan, tmp, slice_report=res.summary())
        return n, b"".join(p.read_bytes() for p in sorted(Path(tmp).glob("*.lsp")))
    import tempfile
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        n_new, lsp_new = plan_of(a)
        monkeypatch.setattr(C, "_medial_cover", C._medial_cover_nx)
        n_old, lsp_old = plan_of(b)
    assert n_new == n_old >= 20
    assert lsp_new == lsp_old


# --------------------------------------------------------------------------- #
# the offer gate
# --------------------------------------------------------------------------- #
def pad_on_post(prof, *, pillar: bool) -> SectionStack:
    """SYNTHETIC: a 160 × 160 µm pad on a 40 µm round post, 60 layers.  ``pillar``: the post is a PillarSpec (a drop
    column the slicer is told about), else part of the sections."""
    dz = float(prof.layer_height_mm)
    n = 60
    base = box(-0.08, -0.08, 0.08, 0.08)
    secs = [base if k < 5 else (Point(0, 0).buffer(0.02, quad_segs=16) if not pillar and k < 40 else None)
            for k in range(n)]
    secs = [s if s is not None else Polygon() for s in secs]
    pills = [PillarSpec(id="post", k0=5, centers=[(0.0, 0.0)] * 35, radius_mm=0.02)] if pillar else []
    return SectionStack(sections=secs, z_mm=[(k + 0.5) * dz for k in range(n)], layer_height_mm=dz,
                        name="SYNTH_post", pillars=pills)


def test_plain_stack_is_the_design_without_its_struts():
    prof = PROFILES["300@40"]()
    st = pad_on_post(prof, pillar=True)
    flat = S.plain_stack(st, prof)
    assert not flat.pillars and flat.n_layers == st.n_layers and flat.z_mm == st.z_mm
    for k in (0, 5, 20, 39, 45):
        a, b = S.layer_geometry(st, k), flat.sections[k]
        assert a.is_empty == b.is_empty
        if not a.is_empty:
            assert abs(a.area - b.area) <= 1e-6 * a.area and a.symmetric_difference(b).area <= 1e-6 * a.area
    assert st.pillars, "the design is never changed"


@pytest.mark.parametrize("pillar", [False, True])
def test_a_design_that_holds_as_sections_passes_the_gate_unchanged(pillar):
    """A post standing straight (as sections, or as a column the slicer is told about): its STL reopens the same, so
    the gate offers it as it is — one extra slice, nothing else."""
    from ajslice.optimize.candidates import stl_gate
    from ajslice.optimize.repair import fail_layers
    prof = PROFILES["300-LFP@55"]()
    st = pad_on_post(prof, pillar=pillar)
    res = pipeline.slice_sections(st, prof, name="SYNTH_post")
    assert not fail_layers(res)
    info: dict = {}
    st2, reps, res2, skip = stl_gate(st, [], res, prof, info=info)
    assert skip is None and st2 is st and res2 is res and reps == []
    assert info["layers"] == [] and info["redesigned"] is False and info["seconds"] >= 0.0


@pytest.fixture(scope="module")
def truss_lfp():
    """SYNTH_truss_tower at preserve, the CLI's default profile (300-LFP) and size — — the case: its
    design passed its own slice only because the slicer is told its leaning struts are struts."""
    from ajslice.io.stl import load_mesh
    from ajslice.optimize.candidates import optimize
    prof = PROFILES["300-LFP@55"]()
    return prof, optimize(load_mesh(OPT_SYN / "SYNTH_truss_tower.stl"), prof, intent="preserve")


def test_a_design_held_only_by_its_struts_is_not_offered_or_is_redesigned(truss_lfp):
    """Every offered candidate also prints as its STL reopens (0 FAIL in its plain sections), and the design whose
    struts hold only in this app's own slice is either redesigned (no strut left the STL cannot carry) or not offered,
    with the note: the layers, in plain words.

    v1.6 (D4: a design is written when its plan reopens, the STL is not the test): "not offered"
    becomes offered and written WITHOUT its STL, its plan reopened with 0 FAIL, and the same plain words (the layers)
    as the reason its STL is not written — or, when the design is dropped for itself (a FAIL, an element it closes:
    the STL gate no longer hides that), its record keeps the same words (`skipped[…]["stl_refused"]`)."""
    from ajslice.optimize.repair import fail_layers
    prof, cands = truss_lfp
    for c in cands:
        gate = c.stack.meta.get("stl_gate") or {}
        assert gate.get("layers") is not None, c.name                         # the gate ran on it
        assert c.stack.meta["plan_reopen"]["build"]["fail_layers"] == 0       # D4: its plan reopens, 0 FAIL
        if gate.get("stl_refused"):                                           # D4: offered without its STL
            assert c.stack.meta["stl_check"]["ok"] is False and gate["layers"] == sorted(gate["layers"])
            continue
        flat = S.plain_stack(c.stack, prof)
        assert not fail_layers(pipeline.slice_sections(flat, prof)), c.name  # its STL prints too
        if gate["layers"]:
            assert gate["redesigned"] and not c.stack.pillars
            assert any("so the STL reopens like the design" in r.summary for r in c.ops)
    # 2026-12-13 (1.9): the truss is also a thin-bar network, and its solid shape (no struts) is offered without its
    # STL too; its reason names the layers and no struts. An offered design's gate record counts its struts: the
    # strut words are asserted exactly when it has struts (and absent when it has none); a dropped design's record,
    # which has no count, keeps the strut words as before
    gated = [dict(layers=(c.stack.meta.get("stl_gate") or {})["layers"],
                  text=(c.stack.meta.get("stl_gate") or {})["stl_refused"],
                  struts=int((c.stack.meta.get("stl_gate") or {})["struts"])) for c in cands
             if (c.stack.meta.get("stl_gate") or {}).get("stl_refused")]
    gated += [dict(layers=s["layers"], text=s["stl_refused"], struts=None) for s in cands.skipped
              if s.get("stl_refused")]
    redesigned = [c for c in cands if (c.stack.meta.get("stl_gate") or {}).get("redesigned")]
    # v1.6 (2026-11-11; the rule "an optimized design never FAILs in the program's own slice", fix 1): a strut
    # section whose drop would jut past the layer below prints traced, and G3 seats its struts by their printed drop,
    # so a design may now also print as its STL reopens with nothing to gate — then every offered design is printable
    # both ways (the loop above: plain sections 0 FAIL, the gate found no layer).  Was: `assert gated or redesigned`
    clean = bool(cands) and all(not (c.stack.meta.get("stl_gate") or {}).get("layers") for c in cands)
    assert gated or redesigned or clean, (cands.notes, cands.skipped, [c.name for c in cands])
    assert not [s for s in cands.skipped if s.get("reason") == "stl"]        # D4: none dropped for its STL
    for s in gated:
        assert s["layers"] and s["layers"] == sorted(s["layers"])
        strut_words = "the struts hold only as printed by this app; "
        if s["struts"] is None or s["struts"] > 0:
            assert strut_words + "reopened as an STL, layer" in s["text"], s["text"]
        else:
            assert s["text"].startswith("reopened as an STL, layer") and strut_words not in s["text"], s["text"]
        assert (f"{s['layers'][0]}–{s['layers'][-1]} would fail" if len(s["layers"]) > 1 else
                f"layer {s['layers'][0]} would fail") in s["text"], s["text"]
        assert "ANGLE" not in s["text"] and "SUPPORT" not in s["text"]       # plain words, no flag codes


def test_the_gate_never_stops_a_chain_on_its_budget():
    """The gate's slice is not the chain's own work: a chain's budget does not see its time (`_Budget.paused`)."""
    from ajslice.optimize.candidates import _Budget, _Cancel
    bud = _Budget(_Cancel(None), 0.3, 1e6)
    try:
        with bud.paused():
            t0 = time.process_time()
            while time.process_time() - t0 < 0.8:                 # 0.8 s of CPU on a 0.3 s budget
                sum(i * i for i in range(2000))
        assert not bud.cancelled and bud.elapsed() >= 0.8
        assert bud.t_end - bud.t0 >= 0.3 + 0.8 - 0.05
    finally:
        bud.close(settle=False)


def test_a_simplification_that_cuts_a_tip_off_is_found():
    """`stack._cuts_off`: two parts of the simplified section on one part of the design (a sliver's tip cut off by the
    hairline closing) — `verified_mesh` then takes the whole mesh one step finer before any reopen."""
    design = box(0.0, 0.0, 0.2, 0.1).union(box(0.2, 0.049, 0.23, 0.051)).union(box(0.23, 0.045, 0.232, 0.055))
    cut = box(0.0, 0.0, 0.2, 0.1).union(box(0.2305, 0.045, 0.232, 0.055))       # the tip came off as an island
    two = box(0.0, 0.0, 0.1, 0.1).union(box(0.3, 0.0, 0.4, 0.1))                # two parts of the design: fine
    assert S._cuts_off(cut, design)
    assert not S._cuts_off(design, design) and not S._cuts_off(two, two)
    assert not S._cuts_off(box(0.0, 0.0, 0.2, 0.1), design)                     # fewer parts: never a cut


# --------------------------------------------------------------------------- #
# the Export note's body count
# --------------------------------------------------------------------------- #
def _tm(man):
    mm = man.to_mesh()
    return trimesh.Trimesh(np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts))


def test_the_export_note_counts_the_bodies_the_design_counts():
    """FlyinProp's Jointed at 300 said "7 bodies" where the design counts 6 (the seventh a separate piece of
    0.94 % of the largest body, a sliver to `metrics.bodies`).  With the design's count the note agrees with it and
    still names the piece; without it, every closed shell is a body as before (F3)."""
    import manifold3d as m3
    from ajslice.gui import design as D
    from ajslice.gui.export import design_bodies
    from ajslice.optimize.contracts import Candidate, Metrics
    big = m3.Manifold.cube([0.4, 0.4, 0.2], center=True)
    mid = m3.Manifold.cube([0.2, 0.2, 0.2], center=True).translate([0.5, 0, 0])
    small = m3.Manifold.cube([0.05, 0.05, 0.1], center=True).translate([-0.5, 0, 0])   # 0.78 % of the big one
    mesh = _tm(big + mid + small)
    assert D.bodies_text(mesh) == "3 bodies, each its own shell"
    assert S.bodies_note(mesh, 2) == ("2 bodies and 1 small piece apart from them (0.78 % of the largest body's "
                                      "volume), each its own shell")
    assert S.bodies_note(mesh, 3) == S.bodies_note(mesh, None) == S.bodies_note(mesh, 4)
    m = Metrics(volume_iou=1.0, silhouette_iou={}, mean_dist_um=0.0, max_dist_um=0.0, volume_ratio=1.0,
                added_mm3=0.0, removed_mm3=0.0, elements={"bodies": (2, 2)})
    c = Candidate(name="x", intent="preserve", ops=[], stack=None, metrics=m)
    assert design_bodies(c) == 2 and D.bodies_text(mesh, design_bodies(c)).startswith("2 bodies and 1 small piece")
