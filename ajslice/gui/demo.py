"""
ajslice.gui.demo — headless screenshot states for `python -m ajslice.gui --screenshot PATH --demo NAME` (v0.8, Q1).

Each demo drives the real window through its public workflow methods with the repository's committed SYNTHETIC
fixtures (fixtures/synthetic, `fixtures/optimizer/synthetic/SYNTH_truss_tower.stl` for the slicing state) or a generator — never third-party
models.  A demo that saves to the library writes only into the `--library` folder it was given.
"""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QCoreApplication, QEventLoop

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
SYNTH = FIXTURES / "synthetic"
FAIL_MODEL = SYNTH / "SYNTH_cyl_tilt30_d60_h400.stl"         # ANGLE + OVERHANG FAIL (MANIFEST)
OK_MODEL = SYNTH / "SYNTH_bowl60_w50_h100.stl"
TALL_MODEL = SYNTH / "SYNTH_cyl_vertical_d60_h400.stl"      # 7,000 µm tall → 3,500 layers: the confirmation
SLOW_MODEL = FIXTURES / "optimizer" / "synthetic" / "SYNTH_truss_tower.stl"


def pump(seconds: float = 0.05) -> None:
    app = QCoreApplication.instance()
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        time.sleep(0.005)


def wait(cond: Callable[[], bool], timeout_s: float = 120.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        pump(0.03)
        if cond():
            return True
    return False


def settle(win, timeout_s: float = 180.0) -> None:
    """Every background task and the slice job finished, timers fired."""
    wait(lambda: not win.bg.busy() and (win.job is None or not win.job.running)
         and not win._settings_timer.isActive() and not win._est_timer.isActive(), timeout_s)
    win.bg.wait_idle(timeout_s)
    pump(0.3)


def load(win, path: Path, confirm: bool = True) -> None:
    if confirm:
        win.settings.confirm.setChecked(True)
    win.open_model(str(path))
    wait(lambda: win.model is not None, 60)
    settle(win)


def slice_now(win) -> None:
    win.begin_slice()
    pump(0.2)
    if win.inspector.action.page() == "confirm":
        win._confirm_continue()
    wait(lambda: win.job is None, 300)
    settle(win)


def d_empty(win) -> None:
    settle(win)


def d_model(win) -> None:
    load(win, FAIL_MODEL, confirm=False)


def d_result(win) -> None:
    load(win, FAIL_MODEL)
    slice_now(win)
    first = win.ps.ranges[0].k0 if win.ps and win.ps.ranges else 0
    win.go_layer(int(first))
    settle(win)


def d_flags(win) -> None:
    d_result(win)
    win.inspector.tabs.setCurrentIndex(1)
    pump(0.2)


def d_slicing(win) -> None:
    win.settings.confirm.setChecked(True)
    win.open_model(str(SLOW_MODEL))
    wait(lambda: win.model is not None, 60)
    settle(win)
    req = win.current_request()
    if req is not None:
        win._confirmed_keys.add(req["key"])
    win.begin_slice()
    if win.inspector.action.page() == "confirm":
        win._confirm_continue()
    wait(lambda: win.job is not None and (win.job.snapshot().get("fraction") or 0) > 0.08, 40)
    wait(lambda: win._thumb_png is not None, 6)
    pump(0.4)
    win._poll_job()
    pump(0.1)


def d_export(win) -> None:
    d_result(win)
    win.open_export()
    pump(0.3)
    settle(win)
    pump(0.3)


def d_parametric(win) -> None:
    win.set_source("param")
    pump(0.1)
    win.generate()
    settle(win)


def d_grid(win) -> None:
    win.set_source("param")
    win.struct_card.kind.set_current("grid", emit=True)
    pump(0.1)
    win.generate()
    settle(win)
    if win.ps and win.ps.ranges:
        win.go_layer(int(win.ps.ranges[0].k0))
    settle(win)


def d_coupon(win) -> None:
    win.set_source("param")
    win.struct_card.kind.set_current("coupon", emit=True)
    pump(0.1)
    win.generate()
    settle(win)
    if win.ps and win.ps.ranges:
        win.go_layer(int(win.ps.ranges[0].k0))
    settle(win)


def d_library(win) -> None:
    d_parametric(win)
    # never the repository's library/.  v1.6 (work-package, review F18): a folder name with no code-like identifier in it
    # (the toast shows the path; a temp name such as "ajslice_demo_lib_x1" read as one on some machines)
    root = Path(tempfile.gettempdir()) / f"Tartnik demo library {os.getpid()}"
    root.mkdir(parents=True, exist_ok=True)
    win.library.set_root(str(root))
    win.save_to_library("pads", win.ps.plan.name, "demo save (screenshot)")
    settle(win)
    win.set_source("lib")
    win.library.refresh()
    settle(win)


def d_shortcuts(win) -> None:
    settle(win)
    win.open_shortcuts()
    pump(0.2)


def d_about(win) -> None:
    settle(win)
    win.open_about()
    pump(0.2)


def d_search(win) -> None:
    settle(win)
    win.settings.search.setText("clearance")
    pump(0.2)


def d_nomatch(win) -> None:
    settle(win)
    win.set_panel("left", True)
    win.settings.search.setText("no such setting")
    pump(0.2)


def d_confirm(win) -> None:
    """The inline large-slice confirmation (Enter = Continue, Esc = Cancel)."""
    load(win, TALL_MODEL)
    win.model_card.height.setValue(7000.0)
    win.model_card._typed("height")
    settle(win)
    win.begin_slice()
    pump(0.3)
    settle(win)


def d_toasts(win) -> None:
    """A result with a save confirmation (a long folder path, elided in the middle) and an error that stays."""
    d_result(win)
    folder = Path(tempfile.gettempdir()) / "ajslice_demo" / "a_long_folder_name_for_the_lab_runs" / "2026-10-30"
    win.toast("ok", f"Saved 4 file(s) to {folder / 'SYNTH_cyl_tilt30_d60_h400_bands'}", folder=folder)
    bad = Path(tempfile.gettempdir()) / "ajslice_demo" / "broken_part.stl"       # (an empty file: no faces)
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(b"")
    win.toast("fail", f"cannot read {bad.name}: not a mesh Tartnik reads (no faces in the file)")
    pump(0.3)


def d_map(win) -> None:
    """The coupon's feature map, enlarged (a click on the thumbnail)."""
    d_coupon(win)
    win.struct_card.open_map()
    pump(0.4)


def d_switch(win) -> None:
    """An STL result, then the Parametric source: its own (empty) state — never the STL card over another result."""
    d_result(win)
    win.set_source("param")
    pump(0.2)
    settle(win)


# --------------------------------------------------------------------------- #
# v1.0 (module): progressive disclosure, print playback, the optimizer
# --------------------------------------------------------------------------- #
OPT_MODEL = FIXTURES / "optimizer" / "synthetic" / "SYNTH_mushroom.stl"   # a flat overhang (MANIFEST)


def d_detail(win) -> None:
    """The result with Engineering detail on: every Why dropdown and detail group open."""
    d_result(win)
    win.set_engineering(True, save=False)
    pump(0.3)


def d_dropdown(win) -> None:
    """The result with the first range's Why dropdown and the layer's Why open (the formatted rationale)."""
    d_result(win)
    ins = win.inspector
    if ins.verdict.line_views:
        ins.verdict.line_views[0].why.set_expanded(True)
    ins.layer.set_why_open(True)
    pump(0.3)


def _print_pad(win, pitch: str, seek: float) -> None:
    win.set_source("param")
    pump(0.1)
    win.struct_card.pad_d.setValue(1.0)
    win.struct_card.pitch_mode.set_current(pitch, emit=True)
    win.struct_card._edited()
    win.generate()
    settle(win)
    win.ws.set_mode("split")
    win.ws.set_print_mode(True)
    pump(0.3)
    win.ws.coverage_now()
    win.ws.print_seek(seek)
    pump(0.4)


def d_print(win) -> None:
    """Print playback mid-layer, split 2D | 3D, with the coverage map: the group-style pad (100 µm per turn) — the
    open bands between the turns in red (user/process SEM), the chip with the largest gap."""
    _print_pad(win, "group", 0.55)


def d_print_dense(win) -> None:
    """The same pad at the auto (dense) pitch: no gaps."""
    _print_pad(win, "auto", 0.55)


def d_print_coupon(win) -> None:
    """Print playback on the calibration coupon (layer 2D, the layers below shown, mid-layer)."""
    d_coupon(win)
    win.ws.set_mode("layer")
    win.ws.set_print_mode(True)
    win.ws.set_print_below(True)
    pump(0.2)
    win.ws.coverage_now()
    win.ws.print_seek(0.5)
    pump(0.4)


def _ensure_optimizer() -> None:
    """The real optimizer when this build has it; else the CONTRACT STUB of the GUI tests (its candidates say "stub")."""
    from .window import optimizer_available
    if not optimizer_available()[0]:
        from ..tests import _v10_stub_optimizer as stub
        stub.install()


def d_optimizer(win) -> None:
    """The optimizer sheet (setup) after a FAIL slice."""
    _ensure_optimizer()
    load(win, OPT_MODEL)
    win.model_card.height.setValue(100.0)
    win.model_card._typed("height")
    settle(win)
    slice_now(win)
    win.open_optimizer()
    pump(0.4)


def d_compare(win) -> None:
    """The candidates side by side (before / after 3D, the deviation heatmap, the scores, What changed)."""
    d_optimizer(win)
    sh = win._opt_sheet
    sh.height.setValue(150.0)
    sh.start()
    wait(lambda: sh.job is None, 300)
    pump(0.8)
    for pane in sh.panes:
        if pane.changes is not None:
            pane.changes.set_expanded(True)
            break
    pump(0.4)


CUP_MODEL = FIXTURES / "optimizer" / "synthetic" / "SYNTH_scalloped_cup.stl"     # 24 scallops: too fine at 500 µm


def d_model_confirmed(win) -> None:
    """A model loaded, the values confirmed (the setup card before a slice — QA v1.0 p7)."""
    load(win, FAIL_MODEL)
    pump(0.3)


def d_lost_detail(win) -> None:
    """The scalloped cup at 500 µm: it prints, but its scallops are finer than one printed line — the DETAIL warning
    (`candidates.diagnose`, QA v1.0 M5) with its Why dropdown open."""
    load(win, CUP_MODEL)
    win.model_card.height.setValue(500.0)
    win.model_card._typed("height")
    settle(win)
    slice_now(win)
    wait(lambda: win.ps is not None and win.ps.reasons is not None, 120)
    pump(0.3)
    for lv in win.inspector.verdict.line_views:
        if lv.line.code == "DETAIL":
            lv.why.set_expanded(True) if hasattr(lv.why, "set_expanded") else lv.why.toggle()
    pump(0.3)


def d_optimizer_cup(win) -> None:
    """The optimizer sheet (setup) for the scalloped cup sliced at 500 µm (its reason: the lost detail)."""
    d_lost_detail(win)
    win.open_optimizer()
    pump(0.4)


def d_no_candidate(win) -> None:
    """The sheet's no-candidate state (QA v1.0 M5), FORCED: the run is replaced by an empty candidate list, so what
    shows is the sheet's own reason at the envelope (the cup sliced at it and diagnosed) and its "Try … µm" offer."""
    d_optimizer_cup(win)
    import importlib
    C = importlib.import_module("ajslice.optimize.candidates")
    real = C.optimize
    C.optimize = lambda source, profile, **kw: []
    try:
        sh = win._opt_sheet
        sh.start()
        wait(lambda: sh.job is None, 300)
    finally:
        C.optimize = real
    pump(0.6)


def d_optimized(win) -> None:
    """After *Use this design*: the optimizer's own slice is the result — Export is next (QA v1.0 m7); v1.1 A1: the
    design is held in memory, "Optimized design — not saved" in the title, the model card and the status bar."""
    d_compare(win)
    sh = win._opt_sheet
    pane = next((p for p in sh.panes if p.candidate is not None), None)
    if pane is None:
        return
    pane.use.click()                                    # no folder: nothing is written until Export
    pump(0.5)
    settle(win)
    pump(0.5)


def d_profile_change(win) -> None:
    """v1.1 A2: the optimizer sheet's active-profile line with its Change… editor open (it writes to the header)."""
    d_optimizer(win)
    sh = win._opt_sheet
    sh._toggle_profile_editor()
    pump(0.4)


WATCH_MODEL = SYNTH / "SYNTH_cyl_tilt30_d60_h400.stl"


def d_watch(win) -> None:
    """v1.1 A4: Watch it print mid-run in Split 2D | 3D — the labelled control on the navigator, the bar, the nozzle
    in 2D and 3D on the same layer, the 3D build-up grown to it."""
    load(win, WATCH_MODEL)
    slice_now(win)
    ws = win.ws
    ws.set_mode("split")
    k = max(0, int(win.ps.plan.n_layers * 0.45))
    win.go_layer(k)
    settle(win)
    ws.set_print_speed(4)
    ws.watch(True)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 2.5:
        pump(0.05)
    ws.print_play(False)
    ws.coverage_now()
    pump(0.4)


def d_pad_layers(win) -> None:
    """v1.1 A5: the pad card with Layers (8), the height it makes at the layer height, the live estimate and — when
    module's generator has it — Rotate each layer."""
    win.set_source("param")
    sc = win.struct_card
    sc.kind.set_current("pad", emit=True)
    pump(0.1)
    sc.pad_layers.setValue(8)
    sc._layers_edited("pad")
    pump(0.1)
    sc.shape_estimate_now()
    win.generate()
    settle(win)
    pump(0.3)


LINK_MODEL = FIXTURES / "optimizer" / "synthetic" / "SYNTH_link_pair.stl"


def d_jointed(win) -> None:
    """v1.1 A7: the SYNTHETIC link pair at 500 µm, optimized — "Jointed (N of M links move)": the bodies in their
    colours, each link said, the section at the joint layer with its open gap."""
    _ensure_optimizer()
    load(win, LINK_MODEL)
    win.model_card.height.setValue(500.0)
    win.model_card._typed("height")
    settle(win)
    slice_now(win)
    win.open_optimizer()
    pump(0.3)
    sh = win._opt_sheet
    sh.height.setValue(500.0)
    sh.start()
    wait(lambda: sh.job is None, 600)
    pump(0.8)


def d_jointed_use(win) -> None:
    """v1.1 A7: the jointed link pair after Use this design — the Model view one colour per body, the banner's Show a
    joint."""
    d_jointed(win)
    sh = win._opt_sheet
    pane = next((p for p in sh.panes if p.candidate is not None), None)
    if pane is None:
        return
    pane.use.click()
    pump(0.5)
    settle(win)
    win.ws.set_mode("model")
    pump(0.5)


def d_joint(win) -> None:
    """Parametric → Joint coupon: 300-LFP (said on the page), Layout, Tongue layers, both layouts' time (QA v1.0 m2)."""
    win.set_source("param")
    win.struct_card.kind.set_current("joint", emit=True)
    pump(0.1)
    if hasattr(win.struct_card, "joint_estimate_now"):
        win.struct_card.joint_estimate_now()
    win.generate()
    settle(win)
    pump(0.3)


# --------------------------------------------------------------------------- #
# v1.1 Phase 2 (module): lattices, the electrode card — generated here (no third-party model)
# --------------------------------------------------------------------------- #
#: SYNTHETIC test ink for the electrode demo — made-up values, clearly not a measured ink
TEST_INK = {"dried_density_g_cm3": 2.0, "solids_fraction": 0.5, "name": "TEST ink (made-up values, not measured)"}


def _lattice(win, family: str, n: int = 3, *, generate: bool = True, **values) -> None:
    """Parametric → Lattice → `family`, n × n cells (and any other card values), the live estimate, Generate."""
    win.settings.confirm.setChecked(True)                # user/process values (preset 300: 30 µm, 2 µm, 40°) confirmed
    win.set_source("param")
    sc = win.struct_card
    sc.kind.set_current("lattice", emit=True)
    pump(0.1)
    lp = sc.lattice
    lp.set_family(family)
    f = lp.form()
    f.set_value("nx", n)
    f.set_value("ny", n)
    for k, v in values.items():
        f.set_value(k, v)
    pump(0.1)
    lp.estimate_now()
    if generate:
        win.generate()
        settle(win)
    pump(0.3)


def _top(win) -> None:
    """Build-up 3D at the top layer: every layer below drawn (the struts leaning from pillar to pillar)."""
    win.ws.set_mode("build")
    if win.ps is not None and win.ps.plan.n_layers:
        win.go_layer(win.ps.plan.n_layers - 1)
    settle(win)
    pump(0.5)


def d_lattice_ps(win) -> None:
    """The Lattice card (pillar-strut micro-lattice, 3 × 3) generated, Build-up 3D: the struts lean at ≥ 40°."""
    _lattice(win, "pillar_strut")
    _top(win)


def d_lattice_truss(win) -> None:
    """The Lattice card (truss, BCC on its square grid, 3 × 3) generated, Build-up 3D."""
    _lattice(win, "truss")
    _top(win)


def d_lattice_cellular(win) -> None:
    """The Lattice card (cellular honeycomb walls, 3 × 3, 20 layers) generated, Build-up 3D."""
    _lattice(win, "cellular")
    _top(win)


def d_lattice_limit(win) -> None:
    """A strut angle below the critical angle (35° at 40°): the plain limit under the field, Generate waits."""
    _lattice(win, "pillar_strut", generate=False, strut_angle_deg=35.0)
    pump(0.3)


def d_lattice_long(win) -> None:
    """The default 10 × 10 pillar-strut lattice before Generate: the amber overall print-time warning (ours)."""
    _lattice(win, "pillar_strut", 10, generate=False)
    pump(0.3)


def d_lattice_busy(win) -> None:
    """Generate running on the default 10 × 10 lattice: the busy bar with Cancel (the demo cancels after the shot)."""
    _lattice(win, "pillar_strut", 10, generate=False)
    win.generate()
    t0 = time.monotonic()
    while time.monotonic() - t0 < 2.0:
        pump(0.05)


def d_lattice_watch(win) -> None:
    """A generated pillar-strut lattice in Split 2D | 3D during Watch it print (the struts leaning in 3D)."""
    _lattice(win, "pillar_strut")
    ws = win.ws
    ws.set_mode("split")
    k = max(0, int(win.ps.plan.n_layers * 0.55))
    win.go_layer(k)
    settle(win)
    ws.set_print_speed(16)
    ws.watch(True)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 2.5:
        pump(0.05)
    ws.print_play(False)
    pump(0.4)


def _show_electrode(win) -> None:
    ins = win.inspector
    wait(lambda: ins.electrode.metrics is not None, 60)
    ins.electrode.set_expanded(True)                    # folded by default (≤ 60 words): the demo opens it
    pump(0.2)
    ins.summary_scroll.ensureWidgetVisible(ins.electrode, 0, 8)
    pump(0.3)


def d_electrode(win) -> None:
    """The electrode card on a generated lattice (pillar-strut, trimmed to Ø1,200 µm with a base pad) — no ink: the
    areal loading is [MISSING]."""
    _lattice(win, "pillar_strut", trim_dia_um=1200.0, base_pad=True)
    _top(win)
    _show_electrode(win)


def d_electrode_ink(win) -> None:
    """The same card with a SYNTHETIC test ink in Settings › Ink (made-up values, named so): the loading is a number."""
    _lattice(win, "pillar_strut", trim_dia_um=1200.0, base_pad=True)
    win.settings.set_ink(TEST_INK)
    win.focus_ink()
    _top(win)
    _show_electrode(win)


# --------------------------------------------------------------------------- #
# v1.1 Phase 2 (module): Calibrate from images — module's SYNTHETIC images only (fixtures/synthetic/images)
# --------------------------------------------------------------------------- #
SYNTH_IMAGES = FIXTURES / "synthetic" / "images"


def synthetic_feature_map():
    """ONE feature map for the synthetic images (lines L1–L3, side pillars P25 / P50 / P100, the height-map pad D8),
    from module's own generator (`calib_images.synth`) — a SYNTHETIC design, never a real coupon."""
    from ..calib_images import synth
    from ..calib_images.types import FeatureMap
    feats, rows = [], []
    for name in ("SYNTH_lines_1p75um.png", "SYNTH_side_pillars.png", "SYNTH_heightmap_pad10.png"):
        _px, fm, _t = synth.FIXTURES[name]()
        if not fm.sheet_rows:
            try:
                from ..calib_images.design import _with_sheet
                _with_sheet(fm)
            except Exception:
                pass
        feats += fm.features
        rows += [dict(r) for r in fm.sheet_rows]
    return FeatureMap("SYNTH_calibration_images", "synthetic — not a real coupon", feats,
                      "coupon", None, None, ["SYNTHETIC test design for the GUI demos"], rows)


def synth_truth(name: str) -> dict:
    import json
    return json.loads((SYNTH_IMAGES / "MANIFEST.json").read_text(encoding="utf-8"))["files"][name]["truth"]


def _calib_sheet(win, images: list):
    sh = win.open_calib_images()
    sh.set_design("synthetic", fm=synthetic_feature_map(), label_text="SYNTHETIC demo design (calib_images.synth)")
    sh.add_images([SYNTH_IMAGES / n for n in images])
    pump(0.2)
    return sh


def d_calib_lines(win) -> None:
    """Calibrate from images: the synthetic lines (scale bar by two clicks + its typed label, two anchors), measured;
    the overlays and the review table. The side view next to it is still "proposed" (not confirmed)."""
    sh = _calib_sheet(win, ["SYNTH_lines_1p75um.png", "SYNTH_side_pillars.png"])
    e = sh.entry("SYNTH_lines_1p75um.png")
    tr = synth_truth(e.name)
    bar = sh.ci.find_scale_bar(e.image)                  # where the two clicks land (V snaps clicks to the ends)
    sh.set_bar_clicks(e, bar[0], bar[1], length_um=tr["bar_um"])
    sh.add_anchor(e, "L1:start", tr["anchors"]["L1:start"])
    sh.add_anchor(e, "L3:end", tr["anchors"]["L3:end"])
    e.confirm()
    sh.select(e)
    sh.measure(e, wait=True)
    sh._refresh_list()
    pump(0.4)


def d_calib_heightmap(win) -> None:
    """Calibrate from images: the synthetic Keyence screenshot — the feature set by hand (the classifier named none),
    the colour bar's labels typed, the pad's thickness from the local substrate with its ring drawn."""
    sh = _calib_sheet(win, ["SYNTH_heightmap_pad10.png"])
    e = sh.entry("SYNTH_heightmap_pad10.png")
    tr = synth_truth(e.name)
    sh.assign(e, view="height_map", features=["D8"])
    e.z_range = tuple(tr["z_range_um"])
    sh.add_anchor(e, "D8", tr["pad_centre_px"])
    sh.select(e)
    sh.measure(e, wait=True)
    sh.only_this.set_current("this", emit=True)
    pump(0.4)


# --------------------------------------------------------------------------- #
# v1.1 Phase 3 (module): projects, undo, the optimizer worker, diagnostics
# --------------------------------------------------------------------------- #
def _shot_dir(win) -> Path:
    """The screenshot's own temporary folder (next to its temporary settings) — never the user's."""
    try:
        return Path(win.prefs.s.fileName()).parent
    except Exception:
        return Path(tempfile.mkdtemp(prefix="ajslice_shot_"))


def _user_edit(win, field, text: str) -> None:
    from PySide6.QtTest import QTest
    field.setFocus()
    pump(0.05)
    field.selectAll()
    QTest.keyClicks(field, text)
    pump(0.2)


def _saved_project(win) -> Path:
    """The tilted cylinder sliced, saved as a project in the screenshot's own folder."""
    load(win, FAIL_MODEL)
    slice_now(win)
    p = _shot_dir(win) / "tilt_cylinder_trials.ajslice"
    win.dialogs.save_path = lambda *a: str(p)
    win.save_project_as()
    settle(win)
    return p


def d_project_title(win) -> None:
    """v1.1 G3: a project open with an unsaved change — the title "tilt_cylinder_trials.ajslice • — …" (the strip at
    the top of the picture is the window's title bar, which a headless grab has none of)."""
    _saved_project(win)
    _user_edit(win, win.settings._rows["critical_angle_deg"].field, "45")
    win._shot_title = True
    pump(0.3)


def d_edit_menu(win) -> None:
    """v1.1 G3: the ⋯ menu's Edit submenu with "Undo Critical angle 40 → 45" (two steps done)."""
    _saved_project(win)
    _user_edit(win, win.settings._rows["clearance_um"].field, "75")
    _user_edit(win, win.settings._rows["critical_angle_deg"].field, "45")
    win._shot_title = True
    btn = win.header.menu_btn
    from PySide6.QtCore import QPoint
    m = win.menu
    m.popup(btn.mapToGlobal(QPoint(btn.width() - m.sizeHint().width(), btn.height())))
    pump(0.3)
    act = next(a for a in m.actions() if a.menu() is win.edit_menu)
    m.setActiveAction(act)                              # opens the submenu (to the right: off a 1920 px grab)
    pump(0.4)
    r = m.actionGeometry(act)
    em = win.edit_menu
    if not em.isVisible():
        em.popup(m.mapToGlobal(QPoint(0, r.top())))
        pump(0.2)
    em.move(m.mapToGlobal(QPoint(r.left() - em.width() + 4, r.top())))     # on its left, inside the window
    pump(0.3)


def d_recovery(win) -> None:
    """v1.1 G3: the start after a crash — "Recover the unsaved project from HH:MM?" (a recovery file of an earlier,
    crashed session seeded in the screenshot's own recovery folder)."""
    from . import project as PRJ
    load(win, FAIL_MODEL)
    win.settings.set_values({"critical_angle_deg": 45.0})
    settle(win)
    data, members = win.g3_capture(recovery=True)
    data["recovery"] = dict(data.get("recovery") or {}, project_path=str(_shot_dir(win) / "lfp_cylinder.ajslice"),
                            saved=__import__("datetime").datetime.now().replace(hour=14, minute=32, second=0,
                                                                                  microsecond=0).isoformat())
    rdir = PRJ.recovery_dir(win.prefs)
    PRJ.write_project(rdir / "session-20261102-143000-99999.ajslice", data, members)
    win.dialogs.ask = lambda *a: "later"
    win.reset()
    settle(win)
    pend = win._g3_store().pending()
    title, text, choices = PRJ.recovery_prompt(pend[0])
    box = win.g3_message_box(title, text, choices)
    box.show()
    pump(0.2)
    g = win.frameGeometry()
    box.move(g.center().x() - box.width() // 2, g.top() + g.height() // 3)
    win._shot_boxes = [box]
    pump(0.3)


def _opt_run(win, hook: str = "", model=None, height_um: float = 500.0):
    _ensure_optimizer()
    load(win, model or LINK_MODEL)
    win.model_card.height.setValue(height_um)
    win.model_card._typed("height")
    settle(win)
    slice_now(win)
    win.open_optimizer()
    pump(0.3)
    sh = win._opt_sheet
    sh.height.setValue(height_um)
    sh._test_hook = hook
    sh.start()
    return sh


def d_opt_running(win) -> None:
    """v1.1 G3: the optimizer sheet while the worker process runs (its controls disabled except Cancel; the note that
    the window stays usable) — the SYNTHETIC link pair at 500 µm."""
    sh = _opt_run(win)
    wait(lambda: sh.job is not None and (sh.job.fraction or 0) > 0.25, 120)
    pump(0.3)
    win._shot_after = lambda: sh.job.cancel() if sh.job is not None else None


def d_opt_running_closed(win) -> None:
    """v1.1 G3: the same run with the sheet closed — the window works (Layer 2D of the slice) and the status bar says
    "optimizing · N % · time"."""
    sh = _opt_run(win)
    wait(lambda: sh.job is not None and (sh.job.fraction or 0) > 0.25, 120)
    sh.close_sheet()
    win._ws("set_mode", "layer")
    pump(1.2)
    win._shot_after = lambda: sh.job.cancel() if sh.job is not None else None


def d_opt_cancelled(win) -> None:
    """v1.1 G3: Cancel during a run — the process ended at once, "Cancelled", nothing half-finished shown."""
    sh = _opt_run(win)
    wait(lambda: sh.job is not None and (sh.job.fraction or 0) > 0.1, 120)
    sh.cancel.click()
    wait(lambda: sh.job is None, 10)
    pump(0.4)


def d_opt_crashed(win) -> None:
    """v1.1 G3: a worker that dies (here on purpose: exit code 9, the test hook) — the sheet says so, the app is
    fine, the worker's last lines below."""
    sh = _opt_run(win, hook="exit9")
    wait(lambda: sh.job is None, 60)
    pump(0.4)


def d_multimat(win) -> None:
    """v1.8: interactive Multi-material sheet open on the synthetic stack fixture with live preview."""
    stack = FIXTURES / "synthetic_mm" / "SYNTH_mm_stack.stl"
    if stack.is_file():
        load(win, stack, confirm=False)
    sh = win.open_multi()
    sh.set_mode("height")
    sh.set_segments_text("300-LFP:20,300:top")
    sh.name_edit.setText("StackDemo")
    sh.start_slice()
    sh.wait_idle(timeout_s=60.0)
    pump(0.4)


def d_diagnostics(win) -> None:
    """v1.1 G3: Help › Save diagnostics… — every file and its size before anything is written; the model only when
    ticked."""
    load(win, FAIL_MODEL)
    slice_now(win)
    win.open_diagnostics()
    pump(0.4)


DEMOS: dict[str, Callable] = {"empty": d_empty, "model": d_model, "result": d_result, "flags": d_flags,
                              "slicing": d_slicing, "export": d_export, "parametric": d_parametric, "grid": d_grid,
                              "coupon": d_coupon, "library": d_library, "shortcuts": d_shortcuts, "about": d_about,
                              "search": d_search, "nomatch": d_nomatch, "confirm": d_confirm, "toasts": d_toasts,
                              "map": d_map, "switch": d_switch, "detail": d_detail, "dropdown": d_dropdown,
                              "print": d_print, "print_dense": d_print_dense, "print_coupon": d_print_coupon, "optimizer": d_optimizer,
                              "compare": d_compare, "model_confirmed": d_model_confirmed,
                              "lost_detail": d_lost_detail, "optimizer_cup": d_optimizer_cup,
                              "no_candidate": d_no_candidate, "optimized": d_optimized, "joint": d_joint,
                              # v1.1 Phase 1 (module)
                              "profile_change": d_profile_change, "watch": d_watch, "pad_layers": d_pad_layers,
                              "jointed": d_jointed, "jointed_use": d_jointed_use,
                              # v1.1 Phase 2 (module)
                              "lattice_ps": d_lattice_ps, "lattice_truss": d_lattice_truss,
                              "lattice_cellular": d_lattice_cellular, "lattice_limit": d_lattice_limit,
                              "lattice_long": d_lattice_long, "lattice_busy": d_lattice_busy,
                              "lattice_watch": d_lattice_watch, "electrode": d_electrode,
                              "electrode_ink": d_electrode_ink, "calib_lines": d_calib_lines,
                              "calib_heightmap": d_calib_heightmap,
                              # v1.1 Phase 3 (module)
                              "project_title": d_project_title, "edit_menu": d_edit_menu, "recovery": d_recovery,
                              "opt_running": d_opt_running, "opt_running_closed": d_opt_running_closed,
                              "opt_cancelled": d_opt_cancelled, "opt_crashed": d_opt_crashed,
                              "diagnostics": d_diagnostics, "multimat": d_multimat}


def screenshot(win, demo: str, out: Path, size: tuple[int, int]) -> bool:
    win.resize(*size)
    win.show()
    pump(0.3)
    DEMOS[demo](win)
    pump(0.3)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ok = _grab(win).save(str(out))
    after = getattr(win, "_shot_after", None)           # v1.1 G3: e.g. cancel the optimizer worker of the picture
    if callable(after):
        after()
    job = win.job
    if job is not None and job.running:
        job.cancel()
        wait(lambda: not job.running, 30)
    if win.bg.job("generate") is not None:          # v1.1 (G2): a lattice Generate still running (lattice_busy)
        win.cancel_generate()
    return bool(ok)


def _grab(win):
    """The window as a picture + (v1.1 G3) what a headless grab leaves out: open menus and message boxes (they are
    their own windows) painted where they are, and the title bar when the demo asks for it (`_shot_title`)."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtGui import QColor, QFont, QPainter, QPixmap
    from PySide6.QtWidgets import QApplication, QMenu
    from . import style as S
    pm = win.grab()
    extra = [w for w in QApplication.topLevelWidgets() if w.isVisible() and isinstance(w, QMenu)]
    extra += list(getattr(win, "_shot_boxes", []) or [])
    title = bool(getattr(win, "_shot_title", False))
    if not extra and not title:
        return pm
    bar = 34 if title else 0
    dpr = pm.devicePixelRatio()
    out = QPixmap(pm.width(), pm.height() + int(bar * dpr))
    out.setDevicePixelRatio(dpr)
    pal = S.pal()
    out.fill(QColor(pal.get("surface_2", "#202020")[:7]))
    p = QPainter(out)
    if title:
        p.fillRect(0, 0, int(pm.width() / dpr), bar, QColor(pal.get("surface_1", "#181818")[:7]))
        f = QFont(win.font())
        f.setPointSizeF(max(9.0, f.pointSizeF()))
        p.setFont(f)
        p.setPen(QColor(pal.get("text", "#ffffff")[:7]))
        p.drawText(14, 0, int(pm.width() / dpr) - 28, bar, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                   win.windowTitle())
        p.setPen(QColor(pal.get("text_3", pal.get("text_2", "#999999"))[:7]))
        p.drawText(0, 0, int(pm.width() / dpr) - 14, bar, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                   "—   ☐   ✕")
    p.drawPixmap(0, bar, pm)
    origin = win.mapToGlobal(QPoint(0, 0))
    for w in extra:
        g = w.mapToGlobal(QPoint(0, 0)) - origin
        p.drawPixmap(g.x(), g.y() + bar, w.grab())
    p.end()
    return out


# v1.1 G4 (module): presets & inks, the report, the help viewer, print records — gui/demo_g4.py
from .demo_g4 import G4_DEMOS as _G4_DEMOS  # noqa: E402

DEMOS.update(_G4_DEMOS)
