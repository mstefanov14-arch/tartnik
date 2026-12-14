"""v1.1 builder S2 (Mike 2026-11-04, PLAN_v1.1 §4 item 31): a strut printed as one drop whose drop covers only part of
its section is a WARN on that layer — "If the question is making a single drop strut, yes, thats fine, but maybe make
it a warn layer that print speed will have to slow down significantly at these layers".

The single drop stays: the drops, the paths and the .lsp's print commands are byte-for-byte those without the rule
(only the header's flag-count comment counts the new WARN).  The flag (`STRUT_DROP`) applies where the drop's printed
disc (ArcR + droplet / 2 at the section's centroid) covers less than `STRUT_DROP_COVER_MIN` = 75 % [ASSUMED] of the
section; it is told in plain words in the inspector (one sentence per run of layers, with the numbers), the layer
panel, the CLI and the optimizer pane, and the print-time estimate says once that it leaves the slowdown out.

SYNTHETIC fixtures only: `fixtures/synthetic/SYNTH_strut_drop_L140_h100.stl` (fixtures/make_synthetic.py) — an L post
(a strut its drop covers 65.5 % of, layers 0–49), a vertical Ø110 µm and a Ø60 µm 60° cylinder (covered in full) and a
40 µm wall (a path); and the committed Ø60 µm vertical / 60° cylinders.

v1.6 WP-B3 / WP-B4 (2026-11-10; D1, Mike 2026-11-10 11:49: "if the solid post was solid in the original stl then it
should remain a solid filled pillar"; and Mike 2026-11-10: "Check the true section"): the L post is no longer a strut —
its one drop would land in its notch (off the material) and cover 59 % of it (62–63 % at WP-0's 45 µm cap; ours), so it
prints as a wall (`test_the_L_post_is_no_longer_a_strut_under_D1`).  The strut tests use `SYNTH_strut_drop_lean45_h100`
instead: a round Ø90 µm strut leaning 45° — its true section (cut square to its axis) is a circle its one drop covers,
so it is a strut; its sliced section is a 127 × 90 µm ellipse the drop covers sin 45° = 71 % of (ours), so it WARNs —
beside an upright Ø110 µm and a 75° Ø60 µm cylinder (covered in full) and the 40 µm wall.  At preset 300 (40°) that is
a WARN and no FAIL; at 300-LFP (55°) and 300-NMC (69.1°) 45° is under the critical angle and the strut FAILs ANGLE, the
WARN on the same layers (`test_under_the_critical_angle_the_strut_fails_angle_and_still_warns`): a round strut's drop
covers sin(lean) of its section, under 75 % only below 48.6°.  (WP-B3's leaning '+' is a wall / fill under WP-B4:
`test_v16_wpB4.py`.)"""
from __future__ import annotations

import dataclasses
import importlib
import math
import re
from dataclasses import dataclass

import pytest
import shapely
from shapely import affinity
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from ajslice import pipeline
from ajslice.model import Flag, ProcessProfile, Severity, printed_arc_radius_for
from ajslice.ui import _helpers as H
from ajslice.ui import plain as P

C = importlib.import_module("ajslice.slicer.classify")     # (ajslice.slicer.classify is also a function)

# v1.6 work-package (2026-11-10, D1 + "Check the true section"): the strut tests' fixture is the round strut leaning 45° (was
# the L post, now a wall: L_FIXTURE; work-package's leaning '+' is a wall / fill now)
FIXTURE = "SYNTH_strut_drop_lean45_h100"
L_FIXTURE = "SYNTH_strut_drop_L140_h100"
PROFILES = {"300": lambda: ProcessProfile.from_nozzle(300, droplet_um=30, layer_height_um=2, critical_angle_deg=40),
            "300-LFP": lambda: ProcessProfile.from_nozzle("300-LFP"),
            "300-NMC": lambda: ProcessProfile.from_nozzle("300-NMC")}          # v1.6 work-package: the third preset (M3)
# the leaning strut as built (fixtures/make_synthetic.py::strut_drop_lean_set, `tilted_cylinder`: a 64-gon): radius,
# lean from the substrate, top; and the wall's top (mm, °)
STRUT_R_MM, STRUT_LEAN_DEG, STRUT_TOP_MM, STRUT_SIDES = 0.045, 45.0, 0.1, 64
WALL_TOP_MM = 0.06
# v1.6 work-package (D1, M1): its drop prints its true width, Ø 89.9 µm by the 64-gon's area (ArcR 32.5 µm at 300, 31.8 µm at
# the 56.3 µm line), and covers 71 % of its sliced section at every preset (ours; derived from the program's functions
# in `test_the_leaning_strut_numbers_come_from_the_drop_model`).  (The L post at work-package: 62 / 63 %, ArcR 45 µm, a 115 /
# 116 µm disc; 1.5: 66 %, 120 µm.)
COVER_PCT = {"300": "71", "300-LFP": "71", "300-NMC": "71"}
DROP_ROW = {"300": "ArcR 32.5 µm, a 90 µm disc", "300-LFP": "ArcR 31.8 µm, a 90 µm disc",
            "300-NMC": "ArcR 31.8 µm, a 90 µm disc"}                        # (the text rounds to 0.1 / 1 µm)
_CACHE: dict = {}


def prints_45(prof_key: str) -> bool:
    """v1.6 WP-B4: the 45° strut is steep enough only at preset 300 (40°); 300-LFP (55°) / 300-NMC (69.1°) FAIL ANGLE."""
    return PROFILES[prof_key]().critical_angle_deg <= STRUT_LEAN_DEG


def n_below(top_mm: float, prof: ProcessProfile) -> int:
    """Layers whose slice plane z = (k + ½)·h lies under `top_mm` (v1.6 WP-B3: 50 at 2 µm, 28 at 300-NMC's 3.59 µm)."""
    return int(math.floor(top_mm / prof.layer_height_mm - 0.5)) + 1


def strut_sentence(prof_key: str, n: int) -> str:
    """The run's sentence for the strut's n layers (v1.6 WP-B3 / B4; was the L post's "Layers 0–49")."""
    return (f"Layers 0–{n - 1}: a strut printed as one drop covers only {COVER_PCT[prof_key]} % of its section — slow "
            "the print speed well down at these layers.")


def strut_true_section():
    """The strut's true section (cut square to its axis), centred on the origin: the 64-gon of radius 45 µm."""
    a = [2.0 * math.pi * i / STRUT_SIDES for i in range(STRUT_SIDES)]
    return Polygon([(STRUT_R_MM * math.cos(t), STRUT_R_MM * math.sin(t)) for t in a])


def strut_true_width_mm() -> float:
    """Its width by area, as the slicer takes it (89.9 µm; ours)."""
    return 2.0 * math.sqrt(strut_true_section().area / math.pi)


def strut_section():
    """Its horizontal section: the true one stretched by 1 / sin(lean) along the lean (x) — a 127 × 90 µm ellipse."""
    return affinity.scale(strut_true_section(), 1.0 / math.sin(math.radians(STRUT_LEAN_DEG)), 1.0, origin=(0.0, 0.0))


def sliced(synth, prof_key: str, rule: bool = True, name: str = FIXTURE):
    """The fixture sliced at its own size (×1), with the STRUT_DROP rule or without it (cached)."""
    key = (name, prof_key, rule)
    if key not in _CACHE:
        with pytest.MonkeyPatch.context() as mp:
            if not rule:
                mp.setattr(C, "_strut_drop_flags", lambda *a, **k: [])
            _CACHE[key] = pipeline.slice_stl(synth(name), PROFILES[prof_key](), workers=1)
    return _CACHE[key]


def strut_flags(plan) -> list:
    return [f for f in plan.flags if f.code == C.STRUT_DROP_CODE]


def strut_column(plan):
    """The leaning strut's column: the one that ends below the top (the cylinders run to the top).  (v1.6 WP-B3: was
    `post_column`, the L post's.)"""
    cols = [c for c in plan.columns if c.k_end < plan.n_layers]
    assert len(cols) == 1, [(c.id, c.k_start, c.k_end) for c in plan.columns]
    return cols[0]


# --------------------------------------------------------------------------- the rule
def test_cover_is_the_drop_disc_over_the_section():
    """area(disc ∩ section) / area(section), disc = the printed drop (v1.6 M1: line / 2 + ArcR − droplet / 2) at the
    centroid; 1.0 when inside the disc."""
    from ajslice.model import printed_arc_radius_mm
    d, r = 0.03, 0.045                                                  # the disc: 27.5 + 45 − 15 = 57.5 µm (v1.6 M1)
    rp = printed_arc_radius_mm(r, d)
    assert C.strut_drop_cover(box(-0.04, -0.04, 0.04, 0.04), 0.0, 0.0, r, d) == 1.0    # corners 56.6 µm out: inside
    sq = box(-0.05, -0.05, 0.05, 0.05)                                                  # corners 70.7 µm out: not
    want_sq = sq.intersection(Point(0, 0).buffer(rp, quad_segs=256)).area / sq.area
    assert C.strut_drop_cover(sq, 0.0, 0.0, r, d) == pytest.approx(want_sq, abs=2e-3) and 0.9 < want_sq < 1.0
    ell = unary_union([box(0, 0, 0.14, 0.04), box(0, 0, 0.04, 0.14)])
    c = ell.centroid
    want = ell.intersection(Point(c.x, c.y).buffer(rp, quad_segs=256)).area / ell.area
    assert C.strut_drop_cover(ell, c.x, c.y, r, d) == pytest.approx(want, abs=2e-3)
    assert 0.62 < want < 0.63                                          # v1.6 M1 (1.5: 0.65–0.66)
    assert C.strut_drop_cover(box(0, 0, 0, 0), 0.0, 0.0, r, d) == 1.0                   # no area: nothing to cover
    assert C.STRUT_DROP_COVER_MIN == 0.75


@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_the_leaning_strut_numbers_come_from_the_drop_model(prof_key):
    """v1.6 WP-B4 (2026-11-10; D1 / M1 and Mike's "Check the true section"): the fixture's numbers from the program's
    own functions.  The round strut's drop prints its true width (D1: ArcR = d/2 + (W − line)/2) and covers its true
    section in full — a strut; the lean stretches its sliced section to a 127 × 90 µm ellipse the drop covers 71 % of —
    under 75 %: the WARN.  A round strut's drop covers sin(lean) of its sliced section: under 75 % only below 48.6°,
    which only preset 300 (40°) prints."""
    p = PROFILES[prof_key]()
    w = strut_true_width_mm()
    assert 1000 * w == pytest.approx(89.93, abs=0.01)                       # the 64-gon by area (ours)
    assert w <= C.strut_max_width_mm(p)                                     # one Arc prints it to size (D1)
    r = C.strut_arc_radius_mm(p, w)
    assert 2 * printed_arc_radius_for(p, r) == pytest.approx(w)             # ... at its width
    assert 1000 * r == pytest.approx(32.46 if prof_key == "300" else 31.81, abs=0.01)
    assert C.strut_drop_cover(strut_true_section(), 0.0, 0.0, r, p.droplet_mm, p.arc_stroke_mm) > 0.999  # a strut
    cv = C.strut_drop_cover(strut_section(), 0.0, 0.0, r, p.droplet_mm, p.arc_stroke_mm)
    assert cv < C.STRUT_DROP_COVER_MIN and C._cover_pct_text(cv) == COVER_PCT[prof_key]
    assert DROP_ROW[prof_key] == (f"ArcR {float(f'{1000 * r:.1f}'):g} µm, a "
                                  f"{float(f'{2000 * printed_arc_radius_for(p, r):.0f}'):g} µm disc")
    s = C._measure(strut_section())
    lean, a_u, d_u = C._untilt(s, 1.0 / math.tan(math.radians(STRUT_LEAN_DEG)), 0.0)
    assert lean == pytest.approx(STRUT_LEAN_DEG) and a_u < s.aspect and a_u <= C.PILLAR_MAX_ASPECT
    assert d_u == pytest.approx(w) and C._drop_lands_on_section(s)
    t = C._true_section(s, 1.0 / math.tan(math.radians(STRUT_LEAN_DEG)), 0.0)            # v1.6 work-package: what decides
    assert t.poly.area == pytest.approx(strut_true_section().area, rel=1e-9)
    assert C.strut_drop_cover(t.poly, t.cx, t.cy, r, p.droplet_mm, p.arc_stroke_mm) > 0.999   # (64-gon vertices)
    assert prints_45(prof_key) == (prof_key == "300")                       # LFP 55°, NMC 69.1°: under them
    for lean_deg in (45.0, 60.0, p.critical_angle_deg):                      # a round strut: sin(lean)
        sn = math.sin(math.radians(lean_deg))
        ell = affinity.scale(Point(0, 0).buffer(0.045, quad_segs=64), 1.0 / sn, 1.0)
        rr = C.strut_arc_radius_mm(p, 0.09)
        assert C.strut_drop_cover(ell, 0.0, 0.0, rr, p.droplet_mm, p.arc_stroke_mm) == pytest.approx(sn, abs=2e-3)
    assert (math.sin(math.radians(p.critical_angle_deg)) < C.STRUT_DROP_COVER_MIN) == (prof_key == "300")


@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_partly_covered_strut_warns_on_exactly_its_layers(synth, prof_key):
    # v1.6 work-package / work-package (2026-11-10, D1, "Check the true section"): on the round strut leaning 45° (was the L post), at
    # three presets; its layers 0–49 at 2 µm, 0–27 at 300-NMC's 3.59 µm (`n_below`); its ArcR is D1's for its width (was
    # the cap, 45 µm).  The WARN-only story holds where 45° prints (300); at 300-LFP / NMC the strut also FAILs ANGLE —
    # `test_under_the_critical_angle_the_strut_fails_angle_and_still_warns`
    res = sliced(synth, prof_key)
    plan = res.plan
    col = strut_column(plan)
    fl = strut_flags(plan)
    n = n_below(STRUT_TOP_MM, plan.profile)
    assert n == (28 if prof_key == "300-NMC" else 50)
    assert fl and all(f.severity == Severity.WARN for f in fl)
    assert {f.feature_id for f in fl} == {col.id}                       # only the leaning strut: the cylinders are covered
    assert sorted(f.k for f in fl) == [k for (k, _, _) in col.centers] == list(range(0, n))
    # the numbers: the drop's disc over the layer's own section, measured here
    want = C.strut_drop_cover(strut_section(), 0.0, 0.0, C.strut_arc_radius_mm(plan.profile, strut_true_width_mm()),
                              plan.profile.droplet_mm, plan.profile.arc_stroke_mm)
    for f in fl[::7]:
        sec = min(plan.layers[f.k].polygons, key=lambda p: p.centroid.distance(Point(*f.xy_mm)))   # (on the strut)
        assert sec.centroid.distance(Point(*f.xy_mm)) < 1e-9
        cover = sec.intersection(Point(*f.xy_mm).buffer(printed_arc_radius_for(plan.profile, col.radius_mm),
                                                        quad_segs=256)).area / sec.area          # v1.6 M1
        assert cover < C.STRUT_DROP_COVER_MIN
        assert cover == pytest.approx(want, abs=2e-3)                    # the strut as built (v1.6 work-package)
        assert re.search(r"covers only (\d+(?:\.\d)?) % of its", f.message).group(1) == C._cover_pct_text(cover)
        assert abs(float(C._cover_pct_text(cover)) - 100 * cover) <= 0.5
        assert "slow the print speed well down" in f.message and "[ASSUMED]" in f.message
    assert col.radius_mm == pytest.approx(C.strut_arc_radius_mm(plan.profile, strut_true_width_mm()), abs=1e-6)
    if prints_45(prof_key):
        # a WARN, never a FAIL: the layers are amber, nothing else on them
        st = H.layer_status_for(res)
        c = H.status_counts(st["statuses"])
        assert c["fail"] == 0 and c["warn"] == n
        assert all(tuple(s.codes) == ("STRUT_DROP",) for s in st["statuses"] if s.k < n)


@pytest.mark.parametrize("prof_key", [k for k in PROFILES if k != "300"])
def test_under_the_critical_angle_the_strut_fails_angle_and_still_warns(synth, prof_key):
    """v1.6 WP-B4 (2026-11-10): at 300-LFP (55°) and 300-NMC (69.1°) the 45° strut leans further than the ink stacks —
    ANGLE FAILs on its layers 1–49 / 1–27 (each step from the layer below) and the mesh overhang once; the STRUT_DROP
    WARN sits on the same layers (0–49 / 0–27) and is still said.  Nothing else fails: the cylinders and the wall print.

    v1.6.0 (orchestrator, 2026-11-12): no SUPPORT on those layers.  WP-B4 wrote this before WP-A4's fix 3 (2026-11-11,
    merged into 1.6.0b1): a drop whose step is already an ANGLE FAIL of its column is ANGLE's alone — SUPPORT does not
    repeat it (Mike's wave-1 rule: "a moving drop of a leaning column is checked unless ANGLE already fails that
    step").  The drop still juts 2 / 3.59 µm a layer, over the 1.40 / 1.37 µm step (ours); ANGLE says so."""
    from ajslice.gui import adapters as A
    from ajslice.optimize.candidates import diagnose
    res = sliced(synth, prof_key)
    plan = res.plan
    col = strut_column(plan)
    n = n_below(STRUT_TOP_MM, plan.profile)
    ang = [f for f in plan.flags if f.code == "ANGLE"]
    assert ang and all(f.severity == Severity.FAIL and f.feature_id == col.id for f in ang)
    assert sorted(f.k for f in ang) == list(range(1, n))
    fails = [f for f in plan.flags if f.severity == Severity.FAIL]
    assert {f.code for f in fails} == {"ANGLE", "OVERHANG"}, sorted({f.code for f in fails})   # SUPPORT: ANGLE's (A4)
    assert all(f.feature_id == col.id for f in fails if f.code != "OVERHANG")
    assert all(f.k in range(n) for f in fails)                            # on the strut's layers only
    assert sorted(f.k for f in strut_flags(plan)) == list(range(n))       # the WARN on the same layers
    st = H.layer_status_for(res)
    assert H.status_counts(st["statuses"])["fail"] == n - 1
    assert all(s.severity == "ok" for s in st["statuses"] if s.k >= n)
    v = A.verdict_for(plan, res.summary(), st["statuses"], st["ranges"], list(res.lean_report or []), stl_mode=True)
    assert v.kind == "fail" and v.optimize is not None
    assert [ln.sentence for ln in v.lines if ln.code == P.STRUT_DROP] == [strut_sentence(prof_key, n)]
    diag = diagnose(res)
    assert not diag.printable
    rs = {r.code: r for r in diag.reasons}
    assert rs["ANGLE"].severity == "fail" and (rs["ANGLE"].k0, rs["ANGLE"].k1) == (1, n - 1)
    assert rs["STRUT_DROP"].severity == "warn" and (rs["STRUT_DROP"].k0, rs["STRUT_DROP"].k1) == (0, n - 1)
    assert P.fix_layers(rs["STRUT_DROP"].detail.get("plain") or "") == strut_sentence(prof_key, n)


@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_the_single_drop_stays_drops_paths_and_lsp_unchanged(synth, prof_key, tmp_path):
    """Mike: "a single drop strut, yes, thats fine" — the rule only adds the WARN."""
    from ajslice.lisp.emit import emit_lisp
    from ajslice.slicer.growth import growth_ratios, passes_at
    # v1.6 work-package / work-package (2026-11-10, D1, "Check the true section"): the leaning strut's n layers (50, 28 at 300-NMC; was
    # the L post's 50) and the wall's (30, 17 at 300-NMC: its paths repeat to keep up with the layer height there —
    # `slicer.growth`); at 300-LFP / NMC the strut also FAILs ANGLE — the rule still only adds the WARN
    on, off = sliced(synth, prof_key).plan, sliced(synth, prof_key, rule=False).plan
    n = n_below(STRUT_TOP_MM, on.profile)
    assert not strut_flags(off) and len(strut_flags(on)) == n

    def cols(p):
        return [(c.id, c.centers, c.radius_mm, dict(c.extra_drops), c.layer_name) for c in p.columns]

    def paths(p):
        return [(f.k, f.kind, f.vertices, f.bulges, f.closed, f.layer_name, f.id, f.repeat) for f in p.paths]
    assert cols(on) == cols(off) and len(on.columns) == 3
    wall = list(range(n_below(WALL_TOP_MM, on.profile)))
    assert len(wall) == (17 if prof_key == "300-NMC" else 30)
    passes = sum(passes_at(k, growth_ratios(on.profile)["wall"]) for k in wall)
    assert paths(on) == paths(off) and len(on.paths) == passes                    # the wall only, as it grows
    assert len({(f.k, tuple(f.vertices)) for f in on.paths}) == len(wall)        # the wall: one path per layer
    assert sorted({f.k for f in on.paths}) == wall
    a = emit_lisp(on, tmp_path / "on").path.read_text(encoding="utf-8").splitlines()
    b = emit_lisp(off, tmp_path / "off").path.read_text(encoding="utf-8").splitlines()
    assert len(a) == len(b)
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    assert len(diff) == 1 and "flags (whole part)" in diff[0][0], diff        # the header's flag count, nothing else
    assert f"STRUT_DROP {n}" in diff[0][0] and "STRUT_DROP" not in diff[0][1]
    body = [ln for ln in a if not ln.startswith(";")]
    assert body == [ln for ln in b if not ln.startswith(";")]
    # the print-time estimate is the same (it leaves the slowdown out)
    assert sliced(synth, prof_key).summary()["print_time"] == sliced(synth, prof_key, rule=False).summary()["print_time"]


@pytest.mark.parametrize("name", ["SYNTH_cyl_vertical_d60_h400", "SYNTH_cyl_tilt60_d60_h400"])
def test_a_strut_its_drop_covers_fully_gets_no_new_warn(synth, name):
    on, off = sliced(synth, "300", name=name), sliced(synth, "300", rule=False, name=name)
    assert not strut_flags(on.plan) and len(on.plan.columns) == 1
    warn = lambda r: sorted((f.k, f.code) for f in r.plan.flags if f.severity != Severity.INFO)   # noqa: E731
    assert warn(on) == warn(off)
    assert H.status_counts(H.layer_status_for(on)["statuses"]) == H.status_counts(H.layer_status_for(off)["statuses"])


@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_the_L_post_is_no_longer_a_strut_under_D1(synth, prof_key):
    """v1.6 D1 (Mike 2026-11-10 11:49: "if the solid post was solid in the original stl then it should remain a solid
    filled pillar") / WP-B3 (2026-11-10): the L post (arms 140 µm, 40 µm thick, 100 µm tall) is a compact upright section
    whose one drop would sit in its notch — its centroid, 49.2 µm in from the outer corner on both sides, is off the
    material (review T08) — and cover 59 % of it at D1's ArcR (62–63 % at WP-0's 45 µm cap; ours), under 75 %.  So it is
    no strut: no column and no STRUT_DROP; it prints as a wall, one path per layer, its 40 µm arms one bead wide and
    centred (the rules card's "one line wide" exception, said once), and every layer of it is covered (≥ 99 %; ours
    99.6 %)."""
    from ajslice.preview.coverage import bead_width_mm, deposited_geometry
    res = sliced(synth, prof_key, name=L_FIXTURE)
    plan = res.plan
    p = plan.profile
    post = list(range(n_below(0.1, p)))                                  # the post is 100 µm tall: 0–49 (0–27 at NMC)
    assert not strut_flags(plan)
    assert len(plan.columns) == 2 and all(c.k_end == plan.n_layers for c in plan.columns)   # the two cylinders only
    assert res.classify_counts["strut_off_material"] == len(post)        # each layer's drop would land off the post
    for k in post:
        sec = min(plan.layers[k].polygons, key=lambda g: g.centroid.x)   # the L post: the left-most section
        assert sec.area == pytest.approx(2 * 0.14 * 0.04 - 0.04 ** 2, rel=1e-6)
        c = sec.centroid
        assert not shapely.intersects_xy(sec, c.x, c.y)                  # in the notch
        near = sec.buffer(0.05)
        assert not [col.id for col in plan.columns for (kk, x, y) in col.centers if kk == k and near.contains(Point(x, y))]
        ps = [f for f in plan.paths if f.k == k and near.intersects(Point(f.vertices[0]))]
        assert ps and {f.kind for f in ps} == {"wall"}, (k, [f.kind for f in ps])
        assert len({tuple(f.vertices) for f in ps}) == 1, k                # one path (300-NMC repeats it to keep up)
        dep = deposited_geometry(plan, k).intersection(near)
        assert dep.intersection(sec).area / sec.area > 0.99, k
        # one bead wide, centred: no further out than half the bead past the 40 µm arm (the bead widens with the layers
        # stacked at 300-LFP / NMC — `preview.coverage.bead_width_mm`)
        out = dep.difference(sec)
        far = 0.0 if out.is_empty else max(sec.distance(Point(xy)) for xy in shapely.get_coordinates(out))
        assert far <= (bead_width_mm(p, k + 1) - 0.04) / 2 + 1e-3, (k, far)
    d_eq = 2 * math.sqrt(sec.area / math.pi)
    cv = C.strut_drop_cover(sec, c.x, c.y, C.strut_arc_radius_mm(p, d_eq), p.droplet_mm, p.arc_stroke_mm)
    assert cv < C.STRUT_DROP_COVER_MIN and C._cover_pct_text(cv) == "59"
    one = [f for f in plan.flags if f.code == C.NARROW_CODE]
    assert len(one) == 1 and f"one line ({p.line_width_um:g} µm)" in one[0].message


# --------------------------------------------------------------------------- plain words everywhere
@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_inspector_one_sentence_per_run_with_the_numbers(synth, prof_key):
    from ajslice.gui import adapters as A
    # v1.6 work-package / work-package (2026-11-10, D1, "Check the true section"): the round strut leaning 45° at three presets — its
    # n layers (50; 28 at 300-NMC) and its numbers (71 %, ArcR 32.5 / 31.8 µm, a 90 µm disc; the L post's were 62 / 63 %,
    # ArcR 45 µm, 115 / 116 µm, 1.5: 66 %, 120); the verdict is "to check" where 45° prints (300), a FAIL under 300-LFP's
    # / NMC's critical angle (`test_under_the_critical_angle_the_strut_fails_angle_and_still_warns`)
    res = sliced(synth, prof_key)
    plan = res.plan
    n = n_below(STRUT_TOP_MM, plan.profile)
    st = H.layer_status_for(res)
    v = A.verdict_for(plan, res.summary(), st["statuses"], st["ranges"], list(res.lean_report or []), stl_mode=True)
    sd = [ln for ln in v.lines if ln.code == P.STRUT_DROP]
    assert [ln.sentence for ln in sd] == [strut_sentence(prof_key, n)] and sd[0].severity == "warn" and sd[0].k0 == 0
    for ln in v.lines:                                                  # never a raw code in a plain sentence
        assert "STRUT_DROP" not in ln.sentence and "strut_drop" not in ln.sentence
    rows = dict(sd[0].rationale.rows)
    assert rows["Covered"] == f"{COVER_PCT[prof_key]} % of the section by its one drop"
    assert rows["Drop"] == DROP_ROW[prof_key]
    assert rows["Limit"] == "≥ 75 % of the section covered [ASSUMED]"
    assert rows["Where"] == f"k 0–{n - 1}" and rows["Layers"] == str(n)
    assert any("print-time estimate does not include" in b for b in sd[0].rationale.bullets)
    assert all(P.word_count(p, numbers=True) <= P.MAX_PARA_WORDS for p in sd[0].rationale.paragraphs())
    # the print-time line says once that the estimate leaves the slowdown out
    assert v.time_line and v.time_line.count("does not include slowing down") == 1
    assert f"at the {n} layers where a strut prints as one drop" in v.time_line
    # WARN only: the verdict is "to check", and there is no "Optimize for AJ…" prompt
    if prints_45(prof_key):
        assert v.kind == "warn" and v.optimize is None and v.layer_counts == {"fail": 0, "warn": n}
    else:                                                               # the strut's ANGLE FAIL leads (v1.6 work-package)
        assert v.kind == "fail" and v.layer_counts == {"fail": n - 1, "warn": 1}


def test_layer_panel_says_it_with_this_layers_number(synth):
    from ajslice.gui import adapters as A
    res = sliced(synth, "300")
    plan = res.plan
    st = H.layer_status_for(res)["statuses"]
    lv = A.layer_view(plan, 12, st, H.explain_for(res, plan, 12, st[12]), has_mesh=True)
    assert lv.status == "warn"
    # v1.6 work-package / work-package (2026-11-10, D1, "Check the true section"): the leaning strut's 71 % (the L post's: 62 %);
    # layer 70 is above it (it ends at 49)
    assert lv.sentence == (f"A strut printed as one drop covers only {COVER_PCT['300']} % of its section — slow the "
                           "print speed well down at this layer.")
    assert "strut covered in part by one drop" in lv.codes_text
    ok = A.layer_view(plan, 70, st, None, has_mesh=True)
    assert ok.status == "ok" and "strut" not in ok.sentence
    # beside another reason the slowdown is still said
    plan2 = type(plan)(name=plan.name, profile=plan.profile, layers=plan.layers, columns=plan.columns,
                       paths=plan.paths, flags=list(plan.flags) + [Flag(Severity.WARN, "CLEARANCE", "k=12: close", k=12)])
    s12 = dataclasses.replace(st[12], codes=("CLEARANCE", "STRUT_DROP"))
    lv2 = A.layer_view(plan2, 12, [s12 if s.k == 12 else s for s in st], None, has_mesh=True)
    assert lv2.sentence.startswith("Two features sit so close")
    assert lv2.sentence.endswith(f"covers only {COVER_PCT['300']} % of its section — slow the print speed well down at "
                                 "this layer.")


def test_cli_prints_the_sentence_and_the_time_note(synth, tmp_path, monkeypatch, capsys):
    from ajslice.cli import main
    monkeypatch.chdir(tmp_path)
    rc = main(["slice", str(synth(FIXTURE)), "--nozzle", "300", "--droplet", "30", "--layer", "2", "--crit", "40",
               "--scale", "1", "--out", "o", "--workers", "1"])
    out = capsys.readouterr().out.splitlines()
    assert rc == 0
    # v1.6 work-package / work-package (2026-11-10, D1, "Check the true section"): the leaning strut (FIXTURE), its 50 layers at preset
    # 300 (was the L post's)
    n = n_below(STRUT_TOP_MM, PROFILES["300"]())
    assert strut_sentence("300", n) in out                               # (the CLI run is at preset 300)
    notes = [ln for ln in out if "does not include slowing down" in ln]
    assert len(notes) == 1 and f"{n} layers where a strut prints as one drop" in notes[0]
    i_time = next(i for i, ln in enumerate(out) if ln.startswith("print time (ours)"))
    assert out[i_time + 1] == notes[0]                                  # right under the estimate
    assert not [ln for ln in out if FIXTURE not in ln and "strut_drop" in ln.lower()]     # (the file's own name aside)


def test_optimizer_pane_never_shows_the_code_and_a_warn_never_fails(synth):
    from ajslice.optimize.candidates import diagnose
    res = sliced(synth, "300")
    diag = diagnose(res)
    assert diag.printable                                               # a WARN never fails a design
    rs = [r for r in diag.reasons if r.code == "STRUT_DROP"]
    n = n_below(STRUT_TOP_MM, res.plan.profile)                         # v1.6 work-package / B4: the leaning strut, 0–49
    assert len(rs) == 1 and rs[0].severity == "warn" and (rs[0].k0, rs[0].k1) == (0, n - 1) == (0, 49)
    shown = P.fix_layers(rs[0].detail.get("plain") or "")              # what the optimizer pane shows (gui/optimizer)
    assert "strut_drop" not in shown.lower() and "STRUT" not in shown
    # v1.1 F9 (QA3 defect 6): the share, as the slicer's own sentence says it
    assert shown == P.strut_drop_lines(res.plan.flags)[0] and re.match(
        r"Layers 0–49: a strut printed as one drop covers only \d+ % of its section — slow the print speed well down at "
        r"these layers\.$", shown), shown
    assert P.fix_layers("Layers 7: strut_drop problem.") == (
        "Layer 7: a strut printed as one drop covers only part of its section — slow the print speed well down here.")
    assert P.fix_layers("Layers 9–60: thin pillars lean over too far to stand.") == \
        "Layers 9–60: thin pillars lean over too far to stand."          # other sentences as before


# --------------------------------------------------------------------------- the plain table on its own
@dataclass
class _St:
    k: int
    severity: str
    codes: tuple = ()
    z_mm: float = 0.0


@dataclass
class _Rg:
    k0: int
    k1: int
    severity: str = "warn"
    codes: tuple = ()
    z0_mm: float = 0.0
    z1_mm: float = 0.0


def _strut(k: int, pct: int, fid: str = "P000") -> Flag:
    return Flag(Severity.WARN, "STRUT_DROP", f"k={k}: strut {fid} prints as one drop (ArcR 45.0 µm, a 120 µm disc) that "
                                             f"covers only {pct} % of its 140 × 140 µm section (9,600 µm²) — under "
                                             "75 % [ASSUMED]: slow the print speed well down at this layer",
                k=k, feature_id=fid)


def test_group_ranges_tells_each_run_once_and_leaves_other_reasons_alone():
    """Layers 0–9 CLEARANCE, 3–5 also STRUT_DROP, 20 STRUT_DROP alone, 21 STRUT_DROP twice: the CLEARANCE sentence is
    not split by the strut layers, layer 20 is in no other group, and each strut run is its own sentence."""
    flags = [Flag(Severity.WARN, "CLEARANCE", f"k={k}: close", k=k) for k in range(10)]
    flags += [_strut(3, 49), _strut(4, 50), _strut(5, 50), _strut(20, 39), _strut(21, 71), _strut(21, 44, "P001")]
    sts = [_St(k, "warn", ("CLEARANCE", "STRUT_DROP") if 3 <= k <= 5 else ("CLEARANCE",)) for k in range(10)]
    sts += [_St(k, "ok") for k in range(10, 20)] + [_St(20, "warn", ("STRUT_DROP",)), _St(21, "warn", ("STRUT_DROP",))]
    rg = [_Rg(0, 9, codes=("CLEARANCE", "STRUT_DROP")), _Rg(20, 21, codes=("STRUT_DROP",))]
    gs = P.group_ranges(rg, flags, max_groups=0, statuses=sts)
    assert [(g.code, g.runs) for g in gs] == [("CLEARANCE", [(0, 9)]), ("STRUT_DROP", [(3, 5)]),
                                              ("STRUT_DROP", [(20, 21)])]
    assert gs[1].sentence() == ("Layers 3–5: a strut printed as one drop covers only 49–50 % of its section — slow the "
                                "print speed well down at these layers.")
    assert gs[2].sentence() == ("Layers 20–21: struts printed as one drop each cover only 39–71 % of their sections — "
                                "slow the print speed well down at these layers.")
    assert gs[0].codes == ["CLEARANCE"] and gs[0].sentence() == \
        "Layers 0–9: two features sit so close that the spray may join them."
    # the CLEARANCE dropdown quotes its own flags only
    r = P.range_rationale(gs[0].codes, gs[0].runs, "warn", flags=[f for f in flags if f.k <= 9])
    assert not any("strut" in b for b in r.basis)
    # no flags at hand: the run from the statuses, said without numbers
    g2 = P.group_ranges(rg, (), max_groups=0, statuses=sts)
    assert [x.sentence() for x in g2 if x.code == "STRUT_DROP"] == [
        "Layers 3–5: a strut printed as one drop covers only part of its section — slow the print speed well down at "
        "these layers.",
        "Layers 20–21: a strut printed as one drop covers only part of its section — slow the print speed well down "
        "at these layers."]


def test_sentences_single_layer_and_none():
    assert P.strut_drop_lines([_strut(164, 39)]) == [
        "Layer 164: a strut printed as one drop covers only 39 % of its section — slow the print speed well down at "
        "this layer."]
    assert P.strut_drop_lines([]) == [] and P.strut_drop_time_note([]) is None
    assert P.strut_drop_layer_sentence([_strut(3, 49)], 4) is None
    assert P.strut_drop_time_note([_strut(1, 50), _strut(1, 60, "P001")]) == (
        "The print time does not include slowing down at the 1 layer where a strut prints as one drop — the factor "
        "is not known yet.")
    assert P.code_sentence("STRUT_DROP", "warn") == P.code_sentence("STRUT_DROP", "fail")
    assert H.code_short("STRUT_DROP") != "STRUT_DROP"                    # the codes legend has a plain name for it
    assert P.primary_code(["STRUT_DROP", "CLEARANCE"]) == "CLEARANCE"     # its own sentence says it either way
    assert P.primary_code(["STRUT_DROP"]) == "STRUT_DROP"
