"""1.9 (B5, B5b): the build-up view draws the printed layers below the slider's layer as solid slabs.

* `gui.buildup_solid.build_solid` makes ONE mesh per plan: each layer's footprint at the bead width (a path buffered to
  its bead at the stack height under it, a pillar Arc as the disc it prints), a part repeated unchanged on consecutive
  layers merged into one prism, the triangles ordered by first layer so the layers below k are a prefix; a vertex
  budget thins the layers and says so; a set cancel token stops the build between layers.
* An 8 x 8 lattice 500 um tall, made by the program: seen from the side, the solid covers every drop the plan prints,
  the arms between the pillars included — measured against the plan's own drops (`model.printed_arc_radius_for`), not
  against the mesh code — and the merged runs hold fewer prisms than there are layer footprints.
* The build-up view builds that mesh on a thread of its own with a cancel token and holds it plus the line sketch of
  layer k: it draws the prefix of the layers below k, cut at k; the same plan shown again keeps its mesh; Solid / Lines
  switches between the mesh and the lines, is saved and restored like the view's other choices, and is a row of the
  Settings navigator bound to the toolbar's control.

Offscreen: no OpenGL on this platform, so the view is made without being shown and its GL paint is not run here (the
mesh, the item's data and counts and the view's state are). Every plan is made by the program (SYNTHETIC)."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math
import threading
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("shapely")

from ajslice.model import BuildPlan, PathFeature, ProcessProfile, printed_arc_radius_for  # noqa: E402

PRESETS = [pytest.param("300", id="p300"), pytest.param("300-LFP", id="p300LFP")]


def _prof(preset: str) -> ProcessProfile:
    if preset == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle("300-LFP")


_SMALL: dict = {}


def _small_lattice(preset: str):
    """A 2 x 2 pillar-strut lattice at its smallest height (a few seconds to make)."""
    if preset not in _SMALL:
        from ajslice import lattice as L
        _SMALL[preset] = L.lattice("pillar_strut", _prof(preset), cell_um=150.0, nx=2, ny=2)
    return _SMALL[preset]


def _drops(plan):
    """(k, x µm, y µm, printed radius µm, column) of every drop the plan prints — the plan's own numbers."""
    out = []
    for c in plan.columns:
        for (k, x, y) in c.centers:
            if int(c.extra_drops.get(k, 0)) > -1:
                r = printed_arc_radius_for(plan.profile, c.radius_at(k))
                out.append((int(k), x * 1000.0, y * 1000.0, r * 1000.0, c))
    return out


# --------------------------------------------------------------------------------------------- the mesh
@pytest.mark.parametrize("preset", PRESETS)
def test_one_mesh_ordered_by_layer_with_merged_runs(preset):
    from ajslice.gui import buildup_solid as S
    plan = _small_lattice(preset)
    sm = S.build_solid(plan)
    n = plan.n_layers
    assert sm.n_layers == n and sm.stride == 1 and sm.n_vertices % 3 == 0 and sm.n_vertices > 0
    assert len(sm.tri_prism) == sm.n_vertices // 3
    # one buffer ordered by first layer: the layers below k are a prefix of it
    assert np.all(np.diff(sm.k0) >= 0) and np.all(np.diff(sm.tri_prism) >= 0)
    assert sm.offs[0] == 0 and sm.offs[n] == sm.n_vertices and np.all(np.diff(sm.offs) >= 0)
    for k in (1, n // 3, n // 2, n - 1):
        m = sm.offs[k] // 3
        assert np.all(sm.k0[sm.tri_prism[:m]] < k)
        assert m == sm.n_vertices // 3 or sm.k0[sm.tri_prism[m]] >= k
    # merged runs: fewer prisms than layer footprints, and a straight pillar stands as one prism over many layers
    assert sm.n_prisms < sm.n_parts == sm.n_parts_all
    assert int((sm.k1 - sm.k0).max()) >= 5
    # prisms stand between their layers' bottoms and tops, unit normals
    z = sm.pos[:, 2]
    assert z.min() >= -1e-3 and z.max() <= n * sm.dz_um + 1e-3
    assert np.allclose(np.linalg.norm(sm.nrm, axis=1), 1.0, atol=1e-4)
    # every printed drop lies inside a footprint part of its own layer (the disc it prints, to the display tolerance)
    lp = S.layer_parts(plan)
    import shapely
    for (k, x, y, r, _c) in _drops(plan)[::7]:
        parts = [p[1] for p in lp["parts"][k]]
        assert any(shapely.contains_xy(p, x / 1000.0, y / 1000.0) for p in parts), (k, x, y)


@pytest.mark.parametrize("preset", PRESETS)
def test_bead_and_disc_sizes_follow_the_plan(preset):
    """A straight trace printed on 6 layers and one drop column: the trace's footprint is its bead width at the stack
    height under it (one prism without a width table; one per width with one), the drop's disc its printed radius."""
    from ajslice.gui import buildup_solid as S
    from ajslice.model import Column, bead_width_at_mm
    from ajslice.preview.coverage import bead_layers
    p = _prof(preset)
    paths = [PathFeature(k=k, kind="wall", vertices=[(0.0, 0.0), (0.5, 0.0)], bulges=[0.0, 0.0], id=f"w{k}")
             for k in range(6)]
    col = Column(id="c", centers=[(k, 0.25, 0.4) for k in range(6)], radius_mm=p.droplet_mm / 2.0)
    plan = BuildPlan(name="SYNTH_solid_sizes", profile=p, columns=[col], paths=paths, cal_box_mm=None)
    lp = S.layer_parts(plan, tol_um=0.05)
    for k in range(6):
        parts = sorted(lp["parts"][k], key=lambda t: t[1].centroid.y)
        assert len(parts) == 2, k
        trace, disc = parts[0][1], parts[1][1]
        w = bead_width_at_mm(p, bead_layers(plan, paths[k], k))
        assert trace.area == pytest.approx(0.5 * w + math.pi * (w / 2.0) ** 2, rel=0.02)
        assert trace.bounds[3] - trace.bounds[1] == pytest.approx(w, rel=1e-3)
        r = printed_arc_radius_for(p, col.radius_mm)
        assert disc.bounds[2] - disc.bounds[0] == pytest.approx(2.0 * r, rel=1e-3)
    sm = S.build_solid(plan, tol_um=0.05)
    widths = {round(bead_width_at_mm(p, bead_layers(plan, paths[k], k)), 9) for k in range(6)}
    # the column merges into one prism; the trace into one prism per bead width it prints at
    assert sm.n_prisms == 1 + len(widths)
    assert (len(widths) == 1) == (not p.width_table())


def test_cancel_stops_the_build_between_layers():
    from ajslice.gui import buildup_solid as S
    plan = _small_lattice("300")
    ev = threading.Event()
    seen = []

    def progress(done, total):
        seen.append(done)
        if done == 3:
            ev.set()
    with pytest.raises(S.SolidCancelled):
        S.build_solid(plan, cancel_token=ev, progress=progress)
    assert seen and max(seen) == 3 < plan.n_layers


def test_ink_hook_keeps_colours_apart_and_colours_them():
    from ajslice.gui import buildup_solid as S
    from ajslice.gui.viewdata import view_colors
    plan = _small_lattice("300")
    half = plan.n_layers // 2
    sm = S.build_solid(plan, ink=lambda k, feat: "#C04020" if k < half else None)
    assert set(sm.ink) == {"#C04020", None}
    for i in range(sm.n_prisms):                       # no prism spans the change of ink
        assert (sm.k1[i] <= half) if sm.ink[i] else (sm.k0[i] >= half)
    cols = S.solid_colors(sm, view_colors("dark"))
    inked = np.repeat(np.array([bool(c) for c in sm.ink])[sm.tri_prism], 3)
    assert np.allclose(cols[inked, :3], np.array([0xC0, 0x40, 0x20]) / 255.0, atol=1e-6)
    assert np.all(cols[~inked, 3] < 0)                 # today's colour, graded by the view's shader
    plain = S.solid_colors(sm, view_colors("dark"), graded_in_shader=False)
    assert np.all(plain[:, 3] == 1.0)


def test_a_small_budget_thins_the_layers_and_says_so():
    from ajslice.gui import buildup_solid as S
    plan = _small_lattice("300")
    full = S.build_solid(plan)
    thin = S.build_solid(plan, budget=full.n_vertices // 3)
    assert thin.stride > 1 and thin.n_vertices <= full.n_vertices // 3
    assert any("every" in n and "stands for" in n for n in thin.notes)
    assert thin.offs[plan.n_layers] == thin.n_vertices


# --------------------------------------------------------------------------------------------- 8 x 8 lattice, 500 µm
_BIG: dict = {}


def _big_lattice(preset: str):
    if preset not in _BIG:
        from ajslice import lattice as L
        _BIG[preset] = L.lattice("pillar_strut", _prof(preset), cell_um=300.0, nx=8, ny=8, height_um=500.0)
    return _BIG[preset]


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_8x8_lattice_500um_shows_solid_arms_from_the_side(preset):
    """From the side (along y, then along x) the solid as the view draws it at the top covers every drop the plan
    prints on the layers it draws — the arms between the pillars included — and reaches no further than the drops."""
    from ajslice.gui import buildup_solid as S
    plan = _big_lattice(preset)
    n = plan.n_layers
    assert 245 <= n <= 255 and len(plan.columns) > 64                     # 500 µm of 2 µm layers, pillars + struts
    sm = S.build_solid(plan)                                              # the app's budget (hardware OpenGL)
    assert sm.n_vertices <= S.SOLID_MAX_VERTICES and sm.n_prisms < sm.n_parts
    s = sm.stride
    res = 2.0
    drops = _drops(plan)
    moving = {id(c) for c in plan.columns if len({(round(x, 9), round(y, 9)) for (_k, x, y) in c.centers}) > 1}
    assert moving, "the lattice has no arms"
    for axis in (0, 1):
        img, (h0, h1, _z0, _z1) = S.side_silhouette(sm, axis=axis, res_um=res)
        ref = np.zeros_like(img)                   # pixels wholly inside a drop seen from the side
        near = np.zeros_like(img)                  # pixels touching a drop, one pixel of slack
        arms = np.zeros_like(img)
        drawn = [d for d in drops if d[0] % s == 0]      # every s-th footprint stands for s layers
        for (k, x, y, r, c) in drawn:
            h = x if axis == 0 else y
            z0, z1 = k * sm.dz_um, min(k + s, n) * sm.dz_um
            rows = slice(int(math.floor(z0 / res)), int(math.ceil(z1 / res)))
            a, b = (h - r - h0) / res, (h + r - h0) / res
            ref[rows, int(math.ceil(a)):int(math.floor(b))] = True
            near[rows, max(int(math.floor(a)) - 1, 0):int(math.ceil(b)) + 2] = True
            if id(c) in moving:
                arms[rows, int(math.ceil(a)):int(math.floor(b))] = True
        assert arms.sum() > 0.05 * ref.sum()
        assert (img & arms).sum() >= 0.995 * arms.sum(), f"arms not covered from the side (axis {axis})"
        assert (img & ref).sum() >= 0.995 * ref.sum(), f"drops not covered from the side (axis {axis})"
        assert (img & ~near).sum() <= 0.005 * img.sum(), f"the solid reaches beyond the drops (axis {axis})"
        lo = min(d[1 + axis] - d[3] for d in drawn)
        hi = max(d[1 + axis] + d[3] for d in drawn)
        assert h0 == pytest.approx(lo, abs=2.0) and h1 == pytest.approx(hi, abs=2.0)


# --------------------------------------------------------------------------------------------- the view
@pytest.fixture(scope="module")
def qapp():
    from PySide6 import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _wait(cond, timeout_s: float = 60.0) -> bool:
    from PySide6.QtCore import QCoreApplication, QEventLoop
    app = QCoreApplication.instance()
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        if cond():
            return True
        time.sleep(0.005)
    return False


def _view():
    from ajslice.gui import view3d as V3
    bv = V3.make_buildup_view()                        # made, never shown: no GL paint on this platform
    bv.resize(900, 700)
    return bv


@pytest.mark.parametrize("preset", PRESETS)
def test_view_builds_one_mesh_in_the_background_and_draws_its_prefix(qapp, preset):
    from ajslice.gui import viewdata as VD
    bv = _view()
    plan = _small_lattice(preset)
    pd = VD.PlanData(plan, [])
    bv.set_plan(pd)
    assert bv.solid_on and (bv.solid_building() or bv.sm is not None)
    assert not bv.solid_shown() or bv.sm is not None
    assert bv.below.visible() or bv.sm is not None              # the lines stand in while it builds
    assert _wait(lambda: bv.sm is not None, 60)
    sm = bv.sm
    assert bv.solid_shown() and bv.solid.visible() and not bv.below.visible()
    assert bv.solid._n == sm.n_vertices and bv.solid_build_s is not None and bv.solid_build_s > 0
    for k in (0, 7, plan.n_layers // 2, plan.n_layers - 1):
        bv.set_layer(k)
        assert bv.solid.drawn() == sm.offs[k]                     # the prisms with a layer below k, one buffer
        assert bv.solid.zcut == pytest.approx(k * sm.dz_um)       # cut at layer k's bottom = its sketch's height
        assert bv.current.drawn() == len(bv.bb.layer_segments(k))  # layer k stays the line sketch
    assert "solid:" in bv.caption.text() and "prisms" in bv.caption.text()
    assert any("solid" in e[2] for e in bv.legend.entries)
    # the same plan shown again keeps its mesh; Lines shows the lines and keeps the mesh for Solid
    bv.set_plan(VD.PlanData(plan, []), keep_camera=True)
    assert bv.sm is sm and not bv.solid_building()
    bv.set_solid(False)
    assert bv.below.visible() and not bv.solid.visible() and "solid:" not in bv.caption.text()
    bv.set_solid(True)
    assert bv.sm is sm and bv.solid.visible() and not bv.below.visible()
    # a colour hook builds it again, coloured
    bv.set_ink_colors(lambda k, f: "#3060C0")
    assert bv.sm is None and bv.solid_building() and bv.below.visible()
    assert _wait(lambda: bv.sm is not None, 60)
    assert set(bv.sm.ink) == {"#3060C0"}
    bv.shutdown_solid()
    bv.deleteLater()


def test_view_cancels_its_build_when_closed_or_given_a_new_plan(qapp, monkeypatch):
    """A build that is still running when the window closes is cancelled and waited for; a new plan stops the old
    build and shows its own; a cancelled build is never shown."""
    from ajslice.gui import buildup_solid as S
    from ajslice.gui import viewdata as VD
    held = _small_lattice("300-LFP")                    # its build waits until it is cancelled (a long build)
    started = []
    real = S.build_solid

    def build(plan, *a, cancel_token=None, **kw):
        if plan is held:
            started.append(cancel_token)
            cancel_token.event.wait(20)
        return real(plan, *a, cancel_token=cancel_token, **kw)
    monkeypatch.setattr(S, "build_solid", build)
    bv = _view()
    try:
        bv.set_plan(VD.PlanData(held, []))
        job = bv._solid_job
        assert job is not None and job.running and _wait(lambda: bool(started), 10)
        t0 = time.monotonic()
        bv.shutdown_solid()                              # the window closes: cancelled and waited for
        assert not job._thread.is_alive() and time.monotonic() - t0 < 5.0
        assert started[0].is_set()
        _wait(lambda: False, 0.2)
        assert bv.sm is None and not bv.solid_shown()   # a cancelled build is never shown
        # a new plan while one builds: the old build stops, the new plan's is the one shown
        bv.set_plan(VD.PlanData(held, []))
        old = bv._solid_job
        assert old is not None and old.running
        small = _small_lattice("300")
        bv.set_plan(VD.PlanData(small, []))
        old.join(5.0)
        assert not old._thread.is_alive()
        assert _wait(lambda: bv.sm is not None, 60) and bv.sm.n_layers == small.n_layers
    finally:
        bv.shutdown_solid()
        bv.deleteLater()


def test_the_switch_saves_and_restores(qapp, tmp_path, monkeypatch):
    from PySide6 import QtCore
    from ajslice.gui import workspace as W
    path = str(tmp_path / "ajslice.ini")
    monkeypatch.setattr(W, "_settings", lambda: QtCore.QSettings(path, QtCore.QSettings.Format.IniFormat))
    ws = W.Workspace(persist=True)
    assert ws._solid is True and ws.solid_btn.text() == "Solid" and ws.solid_actions[True].isChecked()  # default
    ws.solid_actions[False].trigger()                       # the toolbar's menu: Lines
    assert ws._solid is False and ws.solid_btn.text() == "Lines"
    ws.close()
    ws2 = W.Workspace(persist=True)
    assert ws2._solid is False and ws2.solid_btn.text() == "Lines" and ws2.solid_actions[False].isChecked()
    ws2.set_solid(True)
    ws2.close()
    ws3 = W.Workspace(persist=True)
    assert ws3._solid is True
    ws3.close()
    assert ws.solid_btn in ws.groups["buildup"].findChildren(type(ws.solid_btn))
    assert "--" not in ws.solid_btn.toolTip() and all("--" not in a.text() for a in ws.solid_actions.values())


def test_the_settings_navigator_has_the_switch(qapp, tmp_path, monkeypatch):
    from ajslice.gui import settings_nav as N
    from ajslice.ui import jobs as J
    from .test_v11_g3 import close_win, make_win, pump
    monkeypatch.setenv("AJSLICE_LIBRARY", str(tmp_path / "lib"))
    J.RESULTS.clear()
    win = make_win(tmp_path, monkeypatch)
    try:
        e = N.entry("ws.solid")
        assert e is not None and e.section == "views"
        assert N.app_setting_sources(win)["ws.solid"] is win.ws.solid_btn
        nav = win.open_settings_nav("views")
        pump(0.1)
        row = nav.rows["ws.solid"]
        assert row.b.target is win.ws.solid_btn
        row.b.set("lines")
        assert win.ws._solid is False and win.ws.solid_btn.text() == "Lines"
        win.ws.set_solid(True)
        pump(0.05)
        assert row.b.get() == "solid"
    finally:
        close_win(win)
