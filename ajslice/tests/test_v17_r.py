"""
v1.7 — the support repair's vertex flood (`repair._support`, the struts it carries down: `curtain`).

The tilted bore (fixtures/synthetic_v170/SYNTH_v170_tilted_bore.stl) at preset 300 / 439 µm, laid apart, has one
failing layer; its support walks ~180 layers down.  The struts it carries sit in the bore against its wall, whose
outline is the same chords on every layer with the points between the corners at other places along them; each
layer's difference against that wall added those points to the struts (collinear within 6e-17 mm): ×1.17 a layer,
138 → 550,000 coordinates over 50 layers, +1.3 GB, the chain stopped by the memory budget (ours).  The struts now
drop their collinear points once they hold more than CURTAIN_FLOOD_FACTOR × the coordinates of their shape
(`repair._carried`); below that the walk is the old one, bit for bit.

SYNTHETIC geometry only (hand-built sections) — never the models.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math

import pytest
import shapely
from shapely.geometry import Point, Polygon, box

from ajslice.model import ProcessProfile
from ajslice.optimize import repair as R
from ajslice.optimize.contracts import SectionStack
from ajslice.optimize.stack import EMPTY
from ajslice.pipeline import slice_sections

H = 0.002


def app_profile() -> ProcessProfile:
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


def _bore_wall(j: int, n: int = 24, r: float = 0.1):
    """A 400 µm block with a 200 µm bore whose wall is n chords with fixed corners and, on each chord, one more point
    that slides along it from layer to layer (as a sliced tilted cylinder's outline)."""
    t = 0.2 + 0.6 * ((j * 0.6180339887) % 1.0)
    pts = []
    for i in range(n):
        a0, a1 = 2 * math.pi * (i - 0.5) / n, 2 * math.pi * (i + 0.5) / n
        p0 = (r * math.cos(a0), r * math.sin(a0))
        p1 = (r * math.cos(a1), r * math.sin(a1))
        pts += [p0, (p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]))]
    return box(-0.2, -0.2, 0.2, 0.2).difference(Polygon(pts))


class _NoKeepOut:
    def body_at(self, k, region):
        return None

    def at(self, j, body):
        return EMPTY


def _walk(n: int, *, old: bool, monkeypatch):
    """`_support` under a 15 µm tab that juts 20 µm wide into the bore on layer n: a strut walks down the bore's wall
    to the plate.  Returns (layers walked, the largest strut set carried (coordinates), the work)."""
    p = app_profile()
    views = [_bore_wall(j) for j in range(n)]
    tab = box(0.1 - 0.015, -0.01, 0.105, 0.01)
    views.append(shapely.union(_bore_wall(n), tab))
    mt = float(p.min_trace_mm)
    w = R._Work(views=list(views), adds=[EMPTY] * (n + 1), profile=p, mt=mt,
                w_core=R.CORE_FACTOR * max(mt, float(p.droplet_mm)), keep=_NoKeepOut(), droplet=float(p.droplet_mm),
                design=list(views), views0=list(views))
    spot = shapely.difference(tab, _bore_wall(n - 1))
    f = R.Fail(n, "SUPPORT", spot, "flat", spot.centroid.coords[0])
    from ajslice.optimize.envelope import step_mm
    d = step_mm(p, H, angle_deg=p.critical_angle_deg, slack=R.SLACK)
    seen = [0, None]
    carried = (lambda g: g) if old else R._carried

    def spy(g):
        c = int(shapely.get_num_coordinates(g)) if g is not None else 0
        if c > seen[0]:
            seen[:] = [c, g]
        return carried(g)
    monkeypatch.setattr(R, "_carried", spy)
    n_lay = R._support(w, f, lambda k: d, None)
    w.biggest = seen[1]
    return n_lay, seen[0], w


def test_the_struts_carried_down_a_long_walk_do_not_flood(monkeypatch):
    """80 layers down the bore's wall: the struts carried stay within CURTAIN_FLOOD_FACTOR × their shape's
    coordinates (2,627 at most, ours) — with a generous margin, under 20,000; the old walk carried 346,482 (ours,
    112 s; here not run).  The walk still reaches the plate under one strut."""
    n_lay, most, w = _walk(80, old=False, monkeypatch=monkeypatch)
    assert n_lay == 80
    assert w.did["support"][0]["struts"] >= 1
    assert 0 < most < 20_000, most
    # the work per layer: no added section past a few hundred coordinates
    assert max(int(shapely.get_num_coordinates(a)) for a in w.adds) < 2_000


def test_the_struts_flood_without_the_cleanup_and_the_cleanup_keeps_their_shape(monkeypatch):
    """The flood is real (40 layers, the old walk: past 64 × the shape's coordinates) and `_no_collinear` moves no
    outline: the cleaned struts cover exactly the same area (symmetric difference 0, Hausdorff < 1e-15 mm)."""
    n_lay, most, w = _walk(40, old=True, monkeypatch=monkeypatch)
    assert n_lay == 40
    shape = R._no_collinear(w.biggest)                 # the largest strut set the old walk carried, cleaned
    assert most > R.CURTAIN_FLOOD_FACTOR * int(shapely.get_num_coordinates(shape)), most     # 11,056 (ours)
    assert shape.symmetric_difference(w.biggest).area == 0.0
    assert shapely.hausdorff_distance(shape, w.biggest) < 1e-15


def test_no_collinear_moves_no_outline():
    """`_no_collinear` drops only points within COLLINEAR_MM of the line through their neighbours: on a square whose
    edges carry 1,000 such points the shape is the same (symmetric difference 0) with 4 corners left; a real corner a
    nanometre deep stays."""
    pts = [(i / 1000.0 * 0.1, 0.0) for i in range(1000)] + [(0.1, 0.0), (0.1, 0.1), (0.0, 0.1)]
    sq = Polygon(pts)
    out = R._no_collinear(sq)
    assert out.symmetric_difference(sq).area == 0.0
    assert int(shapely.get_num_coordinates(out)) == 5
    notch = Polygon([(0, 0), (0.05, 1e-6), (0.1, 0), (0.1, 0.1), (0, 0.1)])
    assert int(shapely.get_num_coordinates(R._no_collinear(notch))) == 6
    assert R.COLLINEAR_MM < 1e-6                       # far under the 1 nm grid the file snaps to on a GEOS error


def test_carried_is_the_old_curtain_below_the_flood_factor():
    """Below the factor the carried struts are the very same object (the walk bit for bit the old one); past it, the
    cleaned shape."""
    sq = Polygon([(i / 100.0 * 0.1, 0.0) for i in range(100)] + [(0.1, 0.0), (0.1, 0.1), (0.0, 0.1)])
    assert R._carried(sq) is sq                        # 104 coordinates against 5: ×21, under 64
    flood = Polygon([(i / 1000.0 * 0.1, 0.0) for i in range(1000)] + [(0.1, 0.0), (0.1, 0.1), (0.0, 0.1)])
    out = R._carried(flood)                            # ×201
    assert out is not flood and int(shapely.get_num_coordinates(out)) == 5
    assert out.symmetric_difference(flood).area == 0.0


def _stack(secs, name):
    return SectionStack(list(secs), [(k + 0.5) * H for k in range(len(secs))], H, name)


#: two hand-built cases (test_v11_core3d's thin ledge at 40°, its leaning thin pillar at 300-LFP / 55°), with the
#: profile; the ledge's repair carries struts down, the pillar's did until 1.7a's row R (see the test)
UNCHANGED = {
    "thin_ledge": (lambda: _stack([box(-.1, -.02, .1, .02)] * 30
                                  + [box(-.1, -.02, .1, .02).union(box(.1, -.02, .25, -.012))] * 6, "thin_ledge"),
                   app_profile),
    "tall_thin_pillar": (lambda: _stack([box(-.1, -.1, .1, .1)] * 5
                                        + [Point(-0.03 + 0.0025 * i, 0).buffer(0.018, quad_segs=32)
                                           for i in range(25)], "tall_thin_pillar"),
                         lambda: ProcessProfile.from_nozzle("300-LFP")),
}


@pytest.mark.parametrize("case", sorted(UNCHANGED))
def test_the_repair_result_is_unchanged(case, monkeypatch):
    """The repair of a case whose struts never flood is the old one bit for bit: the repaired sections (WKB) with
    `_carried` as it is and with the old walk (`_carried` = the curtain itself) are equal — and struts were carried."""
    mk, prof = UNCHANGED[case]
    p, st = prof(), mk()
    r0 = slice_sections(st, p, name="t")
    assert R.fail_layers(r0)
    real = R._carried
    seen = []

    def spy(g):
        if g is not None and not g.is_empty:
            seen.append(int(shapely.get_num_coordinates(g)))
        return real(g)
    monkeypatch.setattr(R, "_carried", spy)
    new, _, r_new = R.repair_until_printable(st, p, r0, intent="preserve")
    if case == "tall_thin_pillar":
        # 2026-11-23, Tartnik 1.7a row R (the repair's widening of a thin part stays under the layer it holds): the
        # leaning thin pillar is now repaired by that widening alone (+14.6 % material where 1.7.0 added +36.5 %,
        # ours; no failing layer left) and no strut is carried down.  The case stays for the equality below; the walk
        # is tested by the thin ledge.
        assert not seen and not R.fail_layers(r_new)
    else:
        assert seen, "the repair carried no struts: the case does not test the walk"
    monkeypatch.setattr(R, "_carried", lambda g: g)
    old, _, r_old = R.repair_until_printable(st, p, r0, intent="preserve")
    assert [shapely.to_wkb(s) for s in new.sections] == [shapely.to_wkb(s) for s in old.sections]
    assert R.fail_layers(r_new) == R.fail_layers(r_old)
