"""
v1.3 items 6 and 8 (Builder S) — the Size step's request carries into *Optimize for AJ*, and *Find a size*.

Mike 2026-11-06 01:43 (item 6): "If i set a box bound for the coasters (lets say 4mm x 4mm x 150 micron) when i
optimize for AJ these settings should carry over. Same for similar other definitions."  01:43 / 01:49 (item 8): the
Eiffel's *Optimize for AJ* was "just a yellow box of warning text suggesting a new height", and that height failed
again — "there should be some method to sweep and pull a viable number if any".  02:15: "If find a size finds nothing,
i think the closest attempt, and a large text warning".

Function tests on SYNTHETIC inputs only (fixtures/optimizer/synthetic, or built here), one property each.  The sheet's
*Find a size* runs with a FAKE optimizer (in-process, fast): a model printable only above H0, one never printable, a
slow one for *Stop*.
"""
from __future__ import annotations

import math
import time
import types
from pathlib import Path

import numpy as np
import pytest
import trimesh

from ajslice.model import ProcessProfile
from ajslice.optimize import find_size as FS

ROOT = Path(__file__).resolve().parents[2]
SYN = ROOT / "fixtures" / "optimizer" / "synthetic"
MUSHROOM = SYN / "SYNTH_mushroom.stl"


@pytest.fixture(scope="module")
def p300():
    return ProcessProfile.from_nozzle(300)                            # critical 40°


@pytest.fixture(scope="module")
def lfp():
    return ProcessProfile.from_nozzle("300-LFP")                      # 55° [ASSUMED]


@pytest.fixture(scope="module")
def mushroom():
    return trimesh.load(str(MUSHROOM))                                 # 20 × 20 × 14 mm as loaded


# --------------------------------------------------------------------------- #
# item 6 — a box carries into optimize()
# --------------------------------------------------------------------------- #
def test_a_box_fits_the_design_into_it(mushroom, p300):
    """Uniform: the largest scale that fits every limit — here the height (150 µm of 14 mm), X / Y follow."""
    from ajslice.optimize.stack import stack_from_mesh
    st = stack_from_mesh(mushroom, p300, box_mm=(1.0, 1.0, 0.15))
    x, y, z = st.meta["extents_mm"]
    assert x <= 1.0 + 1e-9 and y <= 1.0 + 1e-9 and z <= 0.15 + 1e-9
    assert z == pytest.approx(0.15, rel=1e-6) and x == pytest.approx(0.15 * 20.0 / 14.0, rel=1e-6)
    assert st.meta.get("z_scale") is None and st.meta["box_mm"] == [1.0, 1.0, 0.15]
    st2 = stack_from_mesh(mushroom, p300, box_mm=(0.1, None, None))           # one limit given: X decides
    assert st2.meta["extents_mm"][0] == pytest.approx(0.1, rel=1e-6)


def test_separate_z_scales_only_the_height(mushroom, p300):
    """*Scale height separately*: X / Y fill the box with one factor, Z gets its own — the box's Z."""
    from ajslice.optimize.stack import stack_from_mesh
    st = stack_from_mesh(mushroom, p300, box_mm=(1.0, 1.0, 0.15), separate_z=True)
    x, y, z = st.meta["extents_mm"]
    assert x == pytest.approx(1.0, rel=1e-6) and y == pytest.approx(1.0, rel=1e-6)
    assert z == pytest.approx(0.15, rel=1e-6)
    assert st.meta["scale"] == pytest.approx(1.0 / 20.0) and st.meta["z_scale"] == pytest.approx(0.15 / 14.0)
    assert st.n_layers == 75                                                     # 150 µm at 2 µm


def test_optimize_takes_the_box(mushroom, p300):
    """A real (short) run: every candidate is inside the box, its height scaled on its own."""
    from ajslice.optimize.candidates import optimize
    cands = optimize(mushroom, p300, intent="solid", box_mm=(1.0, 1.0, 0.15), separate_z=True,
                     operators=["widen_below"], max_candidates=1)
    assert len(cands) >= 1
    for c in cands:
        x, y, z = c.stack.meta["extents_mm"]
        assert (x, y, z) == pytest.approx((1.0, 1.0, 0.15), rel=1e-6)
        assert c.stack.n_layers == 75 and int(c.metrics.fail_layers) == 0
        assert "(z x" in c.result.plan.extra_header[-1]                       # the provenance line says Z's own scale


def test_the_settings_columns_slice_options_reach_every_slice(mushroom, p300, monkeypatch):
    """Fill edges, print order, widen and growth: every slice_sections call of the run gets them; the module function
    is put back after the run."""
    from ajslice import pipeline as PL
    from ajslice.optimize.candidates import optimize
    real = PL.slice_sections
    seen = []

    def spy(stack, profile, **kw):
        seen.append({k: kw.get(k) for k in ("edge", "order", "thin", "growth")})
        return real(stack, profile, **kw)
    monkeypatch.setattr(PL, "slice_sections", spy)
    opts = {"edge": "inset", "order": "rows", "thin": "widen", "growth": "off"}
    cands = optimize(mushroom, p300, intent="solid", target_height_mm=0.1, operators=["widen_below"],
                     max_candidates=1, slice_options=opts)
    assert cands and len(seen) >= 2
    assert all(s == opts for s in seen), seen[:3]
    assert PL.slice_sections is spy                                            # restored to what it was
    with pytest.raises(ValueError):
        optimize(mushroom, p300, intent="solid", target_height_mm=0.1, slice_options={"order": "spiral"})


def test_the_size_steps_request(qapp):
    """The Size step hands over its mode and values: a box (+ separate), a height, a scale."""
    from ajslice.gui.stl_panel import ModelSizeCard, memory_model
    card = ModelSizeCard()
    card.set_model(memory_model(trimesh.creation.box(extents=(20.0, 20.0, 1.0)), "flat"))
    card.mode.set_current("fit")
    card.stack.setCurrentIndex(2)
    card.fit_w.setValue(4000.0)
    card.fit_d.setValue(4000.0)
    card.fit_h.setValue(150.0)
    card.fit_sep.setChecked(True)
    r = card.size_request()
    assert r["mode"] == "box" and r["box_um"] == [4000.0, 4000.0, 150.0] and r["separate"] is True
    card.mode.set_current("height")
    card.height.setValue(250.0)
    card._typed("height")
    r = card.size_request()
    assert r["mode"] == "height" and r["height_um"] == pytest.approx(250.0) and r["width_um"] == pytest.approx(5000.0)
    card.mode.set_current("scale")
    card.scale.setValue(0.01)
    card._typed("scale")
    r = card.size_request()
    assert r["mode"] == "scale" and r["scale"] == pytest.approx(0.01) and r["height_um"] == pytest.approx(10.0)


# --------------------------------------------------------------------------- #
# the sheet (offscreen Qt)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from ajslice.gui import style
    app = QApplication.instance() or QApplication([])
    style.apply(app, "dark")
    return app


def pump(seconds: float = 0.05) -> None:
    from PySide6.QtCore import QCoreApplication, QEventLoop
    app = QCoreApplication.instance()
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        time.sleep(0.003)


def wait(cond, timeout_s: float = 30.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        pump(0.02)
        if cond():
            return True
    return False


FLAT = trimesh.creation.box(extents=(20.0, 20.0, 1.0))                # a flat SYNTHETIC part (20 : 1)


@pytest.fixture
def sheet(qapp, p300):
    """An OptimizerSheet on its own (no window): a SYNTHETIC flat part's slice and model."""
    from PySide6.QtWidgets import QWidget
    from ajslice.gui.optimizer import OptimizerSheet
    from ajslice.gui.stl_panel import memory_model
    from ajslice.pipeline import slice_mesh_obj
    host = QWidget()
    host.resize(1600, 1000)
    sh = OptimizerSheet(host, active_profile=lambda: ("300", p300),
                        slice_options=lambda: {"edge": "auto", "order": "nearest", "thin": "widen", "growth": "auto"})
    res = slice_mesh_obj(FLAT.copy(), p300, target_height_mm=0.1)
    from ajslice.ui import _helpers as H
    stat = H.layer_status_for(res)
    ps = types.SimpleNamespace(plan=res.plan, statuses=stat["statuses"], key=("syn", "flat"), result=res,
                               mesh=None)
    model = memory_model(FLAT.copy(), "flat")
    sh._ps_model = (ps, model)
    yield sh
    if sh.job is not None and sh.job.running:
        sh.job.cancel()
        wait(lambda: not sh.running(), 10)
    sh.deleteLater()
    host.deleteLater()


def open_with(sh, size):
    ps, model = sh._ps_model
    sh.set_source(ps, model=model, nozzle="300", size=size)
    sh.open_sheet() if hasattr(sh, "open_sheet") else sh.show()
    pump(0.05)


def test_the_pane_opens_with_the_size_steps_box(sheet):
    req = {"mode": "box", "sha": "x", "box_um": [4000.0, 4000.0, 150.0], "separate": True}
    open_with(sheet, req)
    sh = sheet
    assert sh.env_mode.current() == "box"
    assert [sh.box_x.value(), sh.box_y.value(), sh.box_z.value()] == [4000.0, 4000.0, 150.0]
    assert sh.box_sep.isChecked()
    head = sh.size_from.text()
    # v1.3 fix round (2026-11-07), pinned wording changed: "(from the Size step)". Was: "… · from Size"
    assert head == "Box 4 × 4 mm × 150 µm · 150 µm tall · height separate (from the Size step)" and len(head) <= 100
    prm = sh.params()
    assert prm["box_mm"] == pytest.approx((4.0, 4.0, 0.15)) and prm["separate_z"] is True
    assert prm["target_height_mm"] == pytest.approx(0.15)
    assert prm["slice_options"] == {"edge": "auto", "order": "nearest", "thin": "widen", "growth": "auto"}
    sh.box_z.setValue(200.0)                                                   # the fields stay editable
    sh._env_edited()
    # v1.3 fix round (2026-11-07): "(edited here)". Was: .endswith("· edited")
    assert sh.size_from.text().endswith("(edited here)") and sh.params()["box_mm"][2] == pytest.approx(0.2)
    open_with(sh, req)                                                         # the same request: the edit stays
    assert sh.box_z.value() == 200.0


def test_the_pane_opens_with_the_size_steps_height(sheet):
    open_with(sheet, {"mode": "height", "sha": "x", "height_um": 150.0, "width_um": 3000.0})
    sh = sheet
    assert sh.env_mode.current() == "height" and sh.height.value() == pytest.approx(150.0)
    # v1.3 fix round (2026-11-07): "(from the Size step)". Was: .endswith("from Size")
    assert sh.size_from.text().startswith("150 µm tall") and sh.size_from.text().endswith("(from the Size step)")
    open_with(sh, {"mode": "height", "sha": "x", "height_um": 500.0, "width_um": 10000.0})
    # v1.4 (item 5 / R12, 2026-11-08): the max width is blank (no limit) unless typed — it still never caps the request.
    # Was: assert sh.width.value() >= 10000.0
    assert sh.width.value() is None or sh.width.value() >= 10000.0              # the max width never caps the request


# --------------------------------------------------------------------------- #
# item 8 — Find a size (pure)
# --------------------------------------------------------------------------- #
def _row(h, ok, *, feats=None, n=0):
    if ok:
        return {"height_um": h, "ok": True, "name": "Solid support", "text": "Printable · Solid support", "tip": ""}
    return {"height_um": h, "ok": False, "fail_layers": n, "features": feats or [], "text": f"{n} layers fail",
            "tip": "", "timed_out": False}


def test_the_ladder_is_log_spaced_on_whole_layers():
    hs = FS.ladder(100.0, 1600.0, 2.0)
    assert len(hs) == 5 and hs[0] == 100.0 and hs[-1] == 1600.0
    assert all(h % 2.0 == 0 for h in hs)
    r = [hs[i + 1] / hs[i] for i in range(4)]
    assert max(r) / min(r) < 1.02                                              # log-spaced


@pytest.mark.parametrize("h0", [137.0, 333.0, 812.0])
def test_find_a_size_lands_within_one_bisection_step_of_h0(h0):
    """A model printable only above H0: the pick is a tested printable height, at or above H0, within the last
    bisection interval of it — and never an untested height."""
    s = FS.SizeSearch(asked_um=150.0, lo_um=100.0, hi_um=1600.0, layer_um=2.0)
    FS.run_find_size(lambda h: _row(h, h >= h0, n=3), s)
    pick = s.pick()
    assert pick is not None and pick["height_um"] >= h0
    lo, hi = s.boundary()
    assert hi - lo >= pick["height_um"] - h0 and lo < h0 <= hi
    assert pick["height_um"] in {r["height_um"] for r in s.rows}              # tested
    # v1.5 (S1, 2026-11-09): nearest the asked height first, an early stop once nothing left can beat the best pass, then
    # at most 2 halving steps — so not every height is run. Was: s.bisected == FS.BISECT_MAX and
    # len(s.rows) == 5 + FS.BISECT_MAX (all five ladder heights, then 3 bisection steps)
    assert s.bisected <= FS.BISECT_MAX and len(s.rows) <= len(s.heights) + FS.BISECT_MAX


def test_the_pick_is_the_printable_height_closest_to_the_one_asked():
    s = FS.SizeSearch(asked_um=900.0, lo_um=100.0, hi_um=1600.0, layer_um=2.0)
    FS.run_find_size(lambda h: _row(h, True), s)
    assert s.pick()["height_um"] == min(s.heights, key=lambda h: abs(h - 900.0))
    assert s.boundary() is None and s.bisected == 0                            # nothing to narrow


def _feat(k0, k1, n, *, code="SUPPORT", kind="floating", noun="platform", w=1400.0):
    return {"code": code, "kind": kind, "noun": noun, "k0": k0, "k1": k1, "layers": k1 - k0 + 1, "z0": k0 / n,
            "z1": (k1 + 1) / n, "width_um": w, "xy": (0.0, 0.0)}


def test_the_cause_is_the_feature_that_fails_at_the_most_heights():
    """Platforms 2–3 (of three, from the bottom) fail at every height; a pillar only at one → the warning names the
    platforms, "at all scales"."""
    s = FS.SizeSearch(asked_um=150.0, lo_um=100.0, hi_um=800.0, layer_um=2.0)

    def probe(h):
        n = int(h / 2)
        feats = [_feat(int(0.40 * n), int(0.42 * n), n), _feat(int(0.70 * n), int(0.72 * n), n)]
        if h < 150:
            feats.append(_feat(int(0.2 * n), int(0.25 * n), n, code="ANGLE", kind="", noun="thin pillar", w=None))
        feats.append(_feat(int(0.05 * n), int(0.05 * n), n, w=900.0) if h > 700 else _feat(1, 1, n, w=None,
                                                                                               kind="flat",
                                                                                               noun="ledge"))
        return _row(h, False, feats=sorted(feats, key=lambda f: f["k0"]), n=12)
    FS.run_find_size(probe, s)
    assert s.pick() is None
    c = s.cause()
    assert c["all"] and c["heights"] == len(s.rows)
    assert c["text"] == "platforms 2–3 have nothing under them (1.4 mm wide)", c
    l1, l2 = s.warning_lines()
    # v1.3 fix round (2026-11-07), pinned wording changed: user/process words, the grammar fixed. Was: "Cause of failure is
    # likely platforms 2–3 have nothing under them (1.4 mm wide)." / "…base model, as this feature struggles…"
    assert l1 == "Cause of failure: likely platforms 2–3, with nothing under them (1.4 mm wide)."
    assert l2 == "Consider a redesign of the base model — this feature struggles at all scales."
    assert len(l1) <= 100 and len(l2) <= 100


def test_at_the_sizes_tried_when_it_did_not_fail_everywhere():
    s = FS.SizeSearch(asked_um=150.0, lo_um=100.0, hi_um=800.0, layer_um=2.0)
    FS.run_find_size(lambda h: _row(h, False, n=4, feats=[_feat(10, 12, int(h / 2), code="ANGLE", kind="",
                                                                noun="thin pillar", w=None)] if h < 300 else []), s)
    assert s.warning_lines()[1].endswith("struggles at the sizes tried.")


def test_fail_features_of_a_real_slice(p300):
    """A SYNTHETIC slab floating over a thin stem: its FAILs read as a SUPPORT feature with its layers and width."""
    import shapely
    from ajslice.optimize.contracts import SectionStack
    from ajslice.pipeline import slice_sections
    stem, cap = shapely.box(-0.05, -0.05, 0.05, 0.05), shapely.box(-0.4, -0.4, 0.4, 0.4)
    secs = [stem] * 20 + [cap] * 10
    st = SectionStack(sections=secs, z_mm=[(k + 0.5) * 0.002 for k in range(30)], layer_height_mm=0.002)
    feats = FS.fail_features(slice_sections(st, p300), p300)
    sup = [f for f in feats if f["code"] == "SUPPORT"]
    assert sup and sup[0]["k0"] == 20 and sup[0]["width_um"] > 300.0
    assert 0.6 < sup[0]["z0"] < 0.7


# --------------------------------------------------------------------------- #
# item 8 — the closest attempt from the real optimizer (its repair stubbed to fail)
# --------------------------------------------------------------------------- #
def test_a_probe_keeps_the_closest_attempt_and_never_offers_it(mushroom, p300, monkeypatch):
    from ajslice.optimize import candidates as C
    from ajslice.pipeline import slice_sections
    real = C._repaired

    def never(st, reps, res, profile, *a, **kw):            # every redesign "still fails": the original's own slice
        st2, reps2, res2, _skip = real(st, reps, res, profile, *a, **kw)
        orig = C._source_stack(mushroom, p300, 0.1, None, "m")[0]
        return orig, reps2, slice_sections(orig, p300), "test: it still fails"
    monkeypatch.setattr(C, "_repaired", never)
    out = C.optimize(mushroom, p300, intent="solid", target_height_mm=0.1, operators=["widen_below"], probe=True,
                     chain_budget_s=120)
    assert len(out) == 0 and out.closest is not None
    cl = out.closest
    meta = cl.stack.meta["closest_attempt"]
    assert cl.stack.meta["not_printable"] and meta["fail_layers"] and int(cl.metrics.fail_layers) > 0
    assert any(f["code"] == "SUPPORT" for f in meta["features"])
    row = FS.probe_row(100.0, out)
    assert row["ok"] is False and row["fail_layers"] == len(meta["fail_layers"])
    assert row["text"].startswith(f"{len(meta['fail_layers'])} layer") and "fail" in row["text"] and "layer" in row["tip"]


# --------------------------------------------------------------------------- #
# item 8 — Find a size in the sheet, with a fake optimizer
# --------------------------------------------------------------------------- #
def _fake_height(kw):
    if kw.get("box_mm") is not None:
        return float(kw["box_mm"][2]) * 1000.0
    return float(kw["target_height_mm"]) * 1000.0


def _fake_closest(h, n_fail=7):
    """A not-printable design for the fake: a tiny stack, its mesh, failing layers and a platform feature."""
    import shapely
    from ajslice.optimize.contracts import Candidate, Metrics, SectionStack
    # v1.3 (2026-11-07, dated edit): at least 100 layers, so the platform's middle sits near 40 % at every height
    # (within find_size.SAME_FEATURE_SHARE) — Find a size's ladder now starts at one layer (no 50-layer minimum).
    # Was max(2, …): at 2 µm the fake put it at 0 %, at 20 µm its 3–7 failing layers spread it to 65 %.
    n = max(100, int(round(h / 2.0)))
    st = SectionStack(sections=[shapely.box(-1, -1, 1, 1)] * n, z_mm=[(k + 0.5) * 0.002 for k in range(n)],
                      layer_height_mm=0.002)
    k0 = int(0.4 * n)
    st.meta["not_printable"] = True
    st.meta["closest_attempt"] = {"fail_layers": list(range(k0, k0 + n_fail)), "chain": "Solid support",
                                  "features": [_feat(k0, k0 + n_fail - 1, n)], "why": "", "height_um": h}
    m = Metrics(volume_iou=0.9, silhouette_iou={"top": 1.0, "front": 1.0, "side": 1.0}, mean_dist_um=1.0,
                max_dist_um=2.0, volume_ratio=1.1, added_mm3=0.0, removed_mm3=0.0, fail_layers=n_fail)
    c = Candidate(name="Solid support", intent="solid", ops=[], stack=st, metrics=m, result=None)
    c.mesh = trimesh.creation.box(extents=(2.0, 2.0, n * 0.002))
    c.mesh.apply_translation((0, 0, n * 0.001))
    return c


def install_fake(monkeypatch, decide, delay=0.0):
    """candidates.optimize → a fake (the worker runs it in-process): printable when decide(h) is True."""
    from ajslice.optimize import candidates as C
    from ajslice.progress import Cancelled
    calls = []

    def fake(source, profile, *, cancel=None, progress=None, chain_budget_s="auto", box_mm=None, separate_z=False,
             slice_options=None, probe=False, **kw):
        kw.update(box_mm=box_mm, separate_z=separate_z, slice_options=slice_options, probe=probe)
        h = _fake_height(kw)
        calls.append(dict(kw, height_um=h, chain_budget_s=chain_budget_s))
        t0 = time.monotonic()
        while time.monotonic() - t0 < delay:
            if cancel is not None and cancel():
                raise Cancelled("cancelled")
            time.sleep(0.02)
        if decide(h):
            from ajslice.optimize.contracts import Candidate
            from ajslice.optimize.stack import stack_from_mesh
            # v1.5 (S1, 2026-11-09): a pass needs the design's shape (Find a size measures its outline against the
            # model's), so the stand-in design is the model itself at that size. Was: stack=None
            sk = {"box_mm": box_mm, "separate_z": separate_z} if box_mm is not None else \
                {"target_height_mm": kw.get("target_height_mm"), "max_width_mm": kw.get("max_width_mm")}
            return C.Candidates([Candidate(name="Solid support", intent="solid", ops=[],
                                           stack=stack_from_mesh(source, profile, **sk),
                                           metrics=types.SimpleNamespace(fail_layers=0), result=None)])
        out = C.Candidates([], why="test: nothing prints")
        out.closest = _fake_closest(h, n_fail=3 + int(h) % 5)
        return out
    monkeypatch.setattr(C, "optimize", fake)
    return calls


def test_find_a_size_in_the_sheet_offers_only_a_tested_printable_height(sheet, monkeypatch):
    # v1.5 (S1, 2026-11-09): the heights now reach 2 × the asked 150 µm (300 µm), no longer 4 ×. Was: h0 = 333.0
    h0 = 200.0
    calls = install_fake(monkeypatch, lambda h: h >= h0)
    open_with(sheet, {"mode": "height", "sha": "x", "height_um": 150.0, "width_um": 3000.0})
    sh = sheet
    sh.start_find_size()
    assert wait(lambda: sh._find is not None and not sh._find["active"], 60)
    s = sh._find["search"]
    assert all(c.get("probe") for c in calls) and all(c.get("chain_budget_s") == 120.0 for c in calls)
    assert sh.find_table.rowCount() == len(s.rows) == len(calls)
    pick = s.pick()
    assert pick is not None and pick["height_um"] >= h0
    lo, hi = s.boundary()
    assert pick["height_um"] - h0 <= hi - lo
    assert sh.find_use.isVisibleTo(sh) and "Printable at" in sh.find_pick._text.text()
    assert pick["height_um"] in {c["height_um"] for c in calls}                # tested by a run
    assert sh.tested_at(pick["height_um"]) is True and sh.tested_at(lo) is False
    started = []
    sh.start = lambda **kw: started.append(sh.height.value())
    sh.find_use.click()
    assert started == [pytest.approx(pick["height_um"])]


def test_never_printable_shows_the_closest_attempt_read_only_under_a_large_warning(sheet, monkeypatch):
    install_fake(monkeypatch, lambda h: False)
    open_with(sheet, {"mode": "box", "sha": "x", "box_um": [4000.0, 4000.0, 150.0], "separate": True})
    sh = sheet
    used = []
    sh.useRequested.connect(used.append)
    sh.start_find_size()
    assert wait(lambda: sh._find is not None and not sh._find["active"], 60)
    assert sh.pages.currentIndex() == 1 and sh.cmp_warn.isVisibleTo(sh)
    # v1.3 fix round (2026-11-07): "Cause of failure: likely …". Was: .startswith("Cause of failure is likely")
    assert sh.cmp_warn_cause.text().startswith("Cause of failure: likely")
    assert sh.cmp_warn_advice.text().endswith("struggles at all scales.")
    pane = sh.closest_pane
    assert pane is not None and pane.read_only and pane.use is None
    assert pane.not_printable_tag is not None and pane.not_printable_tag.isVisibleTo(sh)
    assert sh.candidates == [] and not used                                   # nothing to Use, nothing to Export
    from ajslice.gui.widgets import Button
    assert not [b for b in sh.findChildren(Button) if b.text() == "Use this design" and b.isVisibleTo(sh)]
    md = pane.md_heat
    assert md is not None and md.face_rgba is not None and "failing layers" in md.legend[0][2]
    fewest = min(sh._find["search"].failed_rows(), key=lambda r: (r["fail_layers"], abs(r["height_um"] - 150.0)))
    assert sh._find["closest_h"] == fewest["height_um"]                       # the attempt with the fewest FAIL layers
    assert not sh.find_use.isVisibleTo(sh)


def test_stop_ends_find_a_size_within_2_s(sheet, monkeypatch):
    install_fake(monkeypatch, lambda h: False, delay=30.0)
    open_with(sheet, {"mode": "height", "sha": "x", "height_um": 150.0, "width_um": 3000.0})
    sh = sheet
    sh.start_find_size()
    assert wait(lambda: sh.job is not None and sh.job.running, 10)
    pump(0.3)
    t0 = time.monotonic()
    sh.find_bar.stop.click()
    assert wait(lambda: not sh.running() and not sh._find["active"], 5)
    assert time.monotonic() - t0 < 2.0
    s = sh._find["search"]
    assert s.stopped and s.pick() is None and s.rows[0].get("stopped")
    assert sh.find_table.item(0, 1).text() == "Stopped" and not sh.find_use.isVisibleTo(sh)


def test_the_yellow_box_shows_only_tested_heights(sheet):
    from ajslice.gui.optimizer import NoCandidate
    open_with(sheet, {"mode": "height", "sha": "x", "height_um": 150.0, "width_um": 3000.0})
    sh = sheet
    why = ("No redesign prints at this size: it still fails on 2 layers after 4 repair rounds. What could work: a "
           "larger size (about 590 µm tall).")
    run = types.SimpleNamespace(reasons=[why], notes=[why], suggestions=[], skipped=[], size_um=590.0)
    sh.show_no_candidate(NoCandidate(None, sh.params(), run=run))
    assert sh.empty_est.text() == "About 590 µm tall may print: estimate — not tested"
    assert sh.empty_try.text() == "Test it" and sh.empty_find.isVisibleTo(sh)
    from PySide6.QtWidgets import QLabel
    blob = " ".join(w.text() for w in sh.empty.findChildren(QLabel))
    assert "about 590 µm tall — estimate, not tested" in blob
    sh._note_tested(dict(sh.params(), target_height_mm=0.59), False)            # tested: it failed there
    sh.show_no_candidate(NoCandidate(None, sh.params(), run=run))
    assert sh.empty_est.text() == "590 µm tall: tested — it fails there too" and not sh.empty_try.isVisibleTo(sh)
    sh._note_tested(dict(sh.params(), target_height_mm=0.59), True)
    sh.show_no_candidate(NoCandidate(None, sh.params(), run=run))
    assert sh.empty_try.text() == "Use this size" and sh.empty_try.isVisibleTo(sh)


def test_the_missing_half_says_an_untested_height_is_an_estimate(qapp):
    from ajslice.gui.optimizer import MissingPane
    mp = MissingPane("solid", "Not offered: it still fails", height_um=640.0)
    assert mp.try_btn.text() == "Test it" and "estimate, not tested" in mp.way.text()
    assert MissingPane("solid", "x", height_um=640.0, tested=False).try_btn is None


# --------------------------------------------------------------------------- #
# item 6 (Builder J's note) — a Jointed design printed apart is scored as assembled
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def hinge_apart(lfp):
    from ajslice.optimize.joints import articulate_chevron
    from ajslice.optimize.stack import stack_from_mesh
    st = stack_from_mesh(trimesh.load(str(SYN / "SYNTH_pin_hinge.stl")), lfp, target_height_mm=0.2, name="hinge")
    new, rep = articulate_chevron(st, lfp)
    return st, new, rep


def test_parts_printed_apart_are_scored_in_their_assembled_pose(hinge_apart, lfp):
    """The pin printed apart (tier 6): moved back by its offset, the design matches the original far better than the
    laid-apart plate does, and its parts sit where the original's are."""
    from ajslice.optimize.candidates import assembled_stack
    from ajslice.optimize.metrics import compare
    from ajslice.optimize.stack import volume_mm3
    st, new, rep = hinge_apart
    off = rep.params["links"][0]["offset_mm"]
    assert math.hypot(*off) > 0                                                # a part prints apart
    asm = assembled_stack(new, [rep])
    assert asm is not None and asm.meta["pose"] == "assembled"
    assert volume_mm3(asm) == pytest.approx(volume_mm3(new), rel=1e-6)         # nothing lost or added by the move
    m_apart = compare(st, new, profile=lfp, with_elements=False)
    m_asm = compare(st, asm, profile=lfp, with_elements=False)
    assert m_asm.volume_iou > m_apart.volume_iou + 0.2
    assert m_asm.silhouette_iou["top"] > m_apart.silhouette_iou["top"]
    import shapely
    proj = lambda s: shapely.union_all([g for g in s.sections if g is not None and not g.is_empty])  # noqa: E731
    assert proj(asm).difference(proj(st).buffer(0.05)).area < 0.05 * proj(asm).area


def test_a_design_with_nothing_apart_is_scored_as_printed(lfp):
    from ajslice.optimize.candidates import assembled_stack
    from ajslice.optimize.contracts import OpReport
    import shapely
    from ajslice.optimize.contracts import SectionStack
    st = SectionStack(sections=[shapely.box(0, 0, 1, 1)] * 3, z_mm=[0.001, 0.003, 0.005], layer_height_mm=0.002)
    assert assembled_stack(st, [OpReport(op="articulate_chevron", params={"assembly": {"bodies": []}})]) is None
    assert assembled_stack(st, []) is None


def test_the_score_rows_say_as_assembled(qapp):
    from ajslice.gui.optimizer import ASSEMBLED_TIP, CandidatePane
    from ajslice.optimize.contracts import Candidate, Metrics, SectionStack
    import shapely
    st = SectionStack(sections=[shapely.box(0, 0, 1, 1)] * 3, z_mm=[0.001, 0.003, 0.005], layer_height_mm=0.002,
                      meta={"scored_as": "assembled"})
    m = Metrics(volume_iou=0.9, silhouette_iou={"top": 0.9, "front": 0.9, "side": 0.9}, mean_dist_um=1.0,
                max_dist_um=2.0, volume_ratio=1.1, added_mm3=0.0, removed_mm3=0.0)
    pane = CandidatePane("A · x", candidate=Candidate(name="x", intent="preserve", ops=[], stack=st, metrics=m),
                         gl=False)
    tips = {w._text.text().split(" ")[0]: w.toolTip() for w in pane.score_rows}
    assert tips["Volume"] == ASSEMBLED_TIP and tips["Material"] == ASSEMBLED_TIP and tips["Outline"] == ASSEMBLED_TIP
    assert tips["Printable:"] == ""
    assert "as assembled" in ASSEMBLED_TIP.lower()
