"""
Tests of the desktop application shell (v0.8): the window in both themes, the settings → profile mapping,
the three-values gate, a SYNTHETIC slice through the background job (= pipeline.slice_stl), Cancel, the large-slice
confirmation, the result cache, the inspector following the workspace, the flags table, every export's bytes
(= H.build_exports / H.build_bands), and that no button or action is a dead control.

Offscreen (no OpenGL needed): the window uses the workspace when it is merged, otherwise the dev
placeholder (AJSLICE_GUI_DEV_WORKSPACE=1).  Fixtures: the committed fixtures/synthetic meshes only.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import io
import json
import os
import re
import time
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
if not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QSettings, SIGNAL  # noqa: E402
from PySide6.QtWidgets import (QAbstractButton, QApplication, QLineEdit, QScrollBar,  # noqa: E402
                               QTabBar, QToolButton)

from ajslice import pipeline  # noqa: E402
from ajslice.gui import adapters as A  # noqa: E402
from ajslice.gui import contracts as C  # noqa: E402
from ajslice.gui import style as S  # noqa: E402
from ajslice.gui import tokens as T  # noqa: E402
from ajslice.ui import _helpers as H  # noqa: E402
from ajslice.ui import jobs as J  # noqa: E402

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic"
VERTICAL = FIX / "SYNTH_cyl_vertical_d60_h400.stl"
TILT30 = FIX / "SYNTH_cyl_tilt30_d60_h400.stl"

#: (2026-11-14): this module's tests share one window,
#: reset between tests, and the app's slices (ajslice/tests/test_v17_t4.py).  Files that import `win` from here keep
#: one window per test unless they set SHARED_WINDOW themselves.
SHARED_WINDOW = True
#: tests whose subject is the slice job itself: they start with the app's result cache empty
OWN_SLICE = {"test_slice_through_the_job_equals_the_pipeline": "the job's result against the pipeline",
             "test_cancel_stops_the_job_and_keeps_the_previous_result": "a running job is cancelled"}
#: tests whose subject is a window being made: a window of their own, made as before
OWN_WINDOW = {"test_window_builds_in_both_themes": "the window as it is made"}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def pump(seconds: float = 0.05) -> None:
    app = QCoreApplication.instance()
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        time.sleep(0.003)


def wait(cond, timeout_s: float = 60.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        pump(0.02)
        if cond():
            return True
    return False


def settle(win, timeout_s: float = 90.0) -> None:
    assert wait(lambda: not win.bg.busy() and (win.job is None or not win.job.running)
                and not win._settings_timer.isActive() and not win._est_timer.isActive(), timeout_s)
    win.bg.wait_idle(timeout_s)
    pump(0.05)


class StubDialogs:
    """Native dialogs replaced: saves go into tmp, opens return what the test queued."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = Path(tmp)
        self.opens: list[str] = []
        self.revealed: list[Path] = []
        self.saved: list[Path] = []
        self.folder_path = self.tmp / "folder"

    def open_path(self, title, start, filt):
        return self.opens.pop(0) if self.opens else None

    def save_path(self, title, start, filt):
        p = self.tmp / "saves" / Path(start).name
        p.parent.mkdir(parents=True, exist_ok=True)
        self.saved.append(p)
        return str(p)

    def folder(self, title, start):
        self.folder_path.mkdir(parents=True, exist_ok=True)
        return str(self.folder_path)

    def reveal(self, path):
        self.revealed.append(Path(path))


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _ws_class(monkeypatch):
    """The workspace factory: the real Workspace (the placeholder only without one), never persisting options —
    the tests never read or write the user's QSettings."""
    from ajslice.gui import window as W
    monkeypatch.setenv("AJSLICE_GUI_DEV_WORKSPACE", "1")
    cls = W.workspace_class()
    return lambda: W.make_workspace(cls, persist=False, theme="dark")


def _build_win(tmp_path: Path, monkeypatch):
    from ajslice.gui.window import MainWindow, Prefs
    monkeypatch.setenv("AJSLICE_LIBRARY", str(tmp_path / "lib"))
    prefs = Prefs(QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat))
    w = MainWindow(theme="dark", prefs=prefs, workspace_factory=_ws_class(monkeypatch))
    w.dialogs = StubDialogs(tmp_path)
    w.resize(1600, 960)
    w.show()
    pump(0.1)
    return w


def _close_win(w) -> None:
    if w.job is not None and w.job.running:
        w.job.cancel()
        wait(lambda: not w.job.running, 20)
    w.close()
    w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    pump(0.05)


def _module_build(tmp):
    with pytest.MonkeyPatch.context() as mp:                # the environment only while the window is made
        return _build_win(tmp, mp)


@pytest.fixture
def win(qapp, tmp_path, monkeypatch, request):
    """A new window per test; in a module with SHARED_WINDOW = True the module's window, reset (2026-11-14)."""
    from ajslice.tests import test_v17_t4 as K
    if K.shared(request):
        own_window, own_slice = K.module_opts(request)
        monkeypatch.setenv("AJSLICE_LIBRARY", str(tmp_path / "lib"))          # the environment the test had before
        monkeypatch.setenv("AJSLICE_GUI_DEV_WORKSPACE", "1")
        sw = K.module_window(request, _module_build, _close_win, StubDialogs)
        w, own = sw.get(tmp_path, request.node.name, own_window=own_window, own_slice=own_slice)
        yield w
        if own:
            _close_win(w)
        else:
            sw.release()
        return
    J.RESULTS.clear()
    w = _build_win(tmp_path, monkeypatch)
    yield w
    _close_win(w)


def load(win, path: Path, confirm: bool = True) -> None:
    if confirm:
        win.settings.confirm.setChecked(True)
    win.open_model(str(path))
    assert wait(lambda: win.model is not None, 30)
    settle(win)


def type_into(field: QLineEdit, text: str) -> None:
    field.setText(text)
    field.textEdited.emit(text)
    pump(0.01)


def slice_and_wait(win) -> None:
    assert wait(lambda: win.slice_gate()["enabled"], 90), win.slice_gate()
    win.begin_slice()
    pump(0.05)
    if win.inspector.action.page() == "confirm":
        win._confirm_continue()
    assert wait(lambda: win.job is None, 90)
    settle(win)
    assert win.ps is not None, win._job_msg


# --------------------------------------------------------------------------- #
# the window
# --------------------------------------------------------------------------- #
def test_window_builds_in_both_themes(win):
    assert C.check_workspace(win.ws) == []
    assert win.windowTitle() == "Tartnik"      # v1.2 (2026-11-05): the display name (was "ajslice")
    qss = QApplication.instance().styleSheet()
    assert T.DARK["bg_app"] in qss and S.current_theme() == "dark"
    win.set_theme("light")
    assert S.current_theme() == "light" and T.LIGHT["bg_app"] in QApplication.instance().styleSheet()
    assert ("set_theme", "light") in getattr(win.ws, "calls", [("set_theme", "light")])
    assert win.prefs.theme() == "light"
    win.set_theme("dark")
    assert S.current_theme() == "dark"


def test_spinbox_without_buttons_keeps_its_editor(win):
    """Under the stylesheet a QSpinBox with NoButtons got a 1-px editor (Qt's stylesheet style);
    style.py marks such spin boxes and zeroes their button subcontrols."""
    from PySide6.QtWidgets import QAbstractSpinBox, QDoubleSpinBox, QSpinBox
    s = QSpinBox()
    s.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
    s.setFixedWidth(60)
    d = QDoubleSpinBox()
    d.setFixedWidth(80)
    for w in (s, d):
        w.show()
    pump(0.05)
    assert s.property("nobuttons") == "true" and s.lineEdit().width() >= 50
    assert d.property("nobuttons") == "false" and 50 <= d.lineEdit().width() < 80      # room for its buttons
    win.set_theme("light")
    pump(0.05)
    assert s.lineEdit().width() >= 50
    win.set_theme("dark")
    s.deleteLater()
    d.deleteLater()


def test_sources_switch_center_and_inspector(win):
    win.set_source("param")
    assert win.inspector.setup_stack.currentWidget() is win.struct_card and win.center.currentIndex() == 0
    win.set_source("lib")
    assert win.center.currentWidget() is win.library and not win.inspector.action.isVisible()
    win.set_source("stl")
    assert win.inspector.setup_stack.currentWidget() is win.open_card
    for i, key in enumerate(("stl", "param", "lib")):          # Ctrl+1/2/3
        win.a_src[i].trigger()
        assert win.source == key


def test_panels_toggle_and_remembered(win):
    win.set_panel("left", False)
    assert not win.settings.isVisible() and not win.header.left_btn.isChecked()
    win.a_left.trigger()
    assert win.settings.isVisible()
    win.set_panel("right", False)
    win.save_prefs()
    assert str(win.prefs.get("window/right")) == "0"


# --------------------------------------------------------------------------- #
# settings → the profile the pipeline receives
# --------------------------------------------------------------------------- #
def _expected(win, confirm=False):
    vals = win.settings.values()
    return A.build_profile(win.settings.nozzle(), vals, confirmed=H.CRITICAL_USER_FIELDS if confirm else ())


def test_untouched_settings_are_exactly_the_preset(win):
    for n in H.nozzle_options():
        win.settings.set_nozzle(n)
        st = win.settings.state()
        ref = H.build_profile(n, {f: None for f in H.PROFILE_WIDGET_FIELDS})
        assert H.profile_key(st.prof) == H.profile_key(ref), n          # no display rounding drift
        assert st.prof.user_supplied == ()
        assert (st.passes, st.cal, st.workers, st.square_fillets, st.outline_only, st.thin, st.growth, st.order,
                st.edge) == (1, None, None, True, False, "widen", "auto", "nearest", "auto")


def test_every_settings_control_reaches_the_profile(win):
    s = win.settings
    rows = s.rows()
    edits = {"arc_diameter_um": "35", "layer_height_um": "2.5", "critical_angle_deg": "45", "min_trace_um": "28",
             "clearance_um": "70", "scan_speed_mm_s": "0.3", "focus_ratio": "3", "pillar_max_diam_um": "150",
             "leaning_clearance_um": "350", "line_width_um": "58"}
    for f, txt in edits.items():
        type_into(rows[f].field, txt)
        prof = s.state().prof
        assert getattr(prof, f) == pytest.approx(float(txt)), f
        assert f in prof.user_supplied, f
        assert H.profile_key(prof) == H.profile_key(_expected(win)), f
    type_into(rows["shutter_cycle_s"].field, "0.3")                       # v0.8 Time per feature (adapter)
    assert s.state().prof.shutter_cycle_s == pytest.approx(0.3)
    assert "shutter_cycle_s" in s.state().prof.user_supplied
    type_into(rows["passes"].field, "3")
    type_into(rows["workers"].field, "2")
    t = s.toggles()
    t["square_fillets"].box.setChecked(False)
    t["outline_only"].box.setChecked(True)
    t["thin_widen"].box.setChecked(False)
    t["growth_match"].box.setChecked(False)
    t["cal_box"].box.setChecked(True)
    s.segs()["print_order"].seg.set_current("chain", emit=True)
    s.segs()["edge"].seg.set_current("inset", emit=True)
    st = s.state()
    assert (st.passes, st.workers, st.square_fillets, st.outline_only, st.thin, st.growth, st.cal, st.order,
            st.edge) == (3, 2, False, True, "drop", "off", 10.0, "chain", "inset")
    # reset to the preset
    rows["arc_diameter_um"].reset.click()
    assert s.state().prof.arc_diameter_um == H.preset_defaults(s.nozzle())["arc_diameter_um"]
    assert "arc_diameter_um" not in s.state().prof.user_supplied


def test_confirmation_records_the_three_values_and_resets_with_the_preset(win):
    s = win.settings
    s.confirm.setChecked(True)
    prof = s.state().prof
    assert set(H.CRITICAL_USER_FIELDS) <= set(prof.user_supplied)
    assert H.profile_key(prof) == H.profile_key(_expected(win, confirm=True))
    assert H.unconfirmed_critical(prof) == []
    assert win.header.confirm_chip.property("status") == "ok"
    other = [n for n in H.nozzle_options() if n != s.nozzle()][0]
    s.set_nozzle(other)
    assert not s.confirm.isChecked() and H.unconfirmed_critical(s.state().prof)
    assert win.header.confirm_chip.property("status") == "warn"


def test_invalid_value_is_inline_and_blocks(win):
    f = win.settings.rows()["arc_diameter_um"].field
    type_into(f, "abc")
    assert f.property("invalid") == "true" and not f.isValid()
    assert not win.settings.state().valid
    type_into(f, "30")
    assert f.isValid() and win.settings.state().valid


def test_settings_search_filters_rows(win):
    s = win.settings
    s.search.setText("clearance")
    pump(0.02)
    vis = [k for k, r in s.rows().items() if r.isVisibleTo(s)]
    assert "clearance_um" in vis and "leaning_clearance_um" in vis and "arc_diameter_um" not in vis
    s.search.clear()
    pump(0.02)
    assert s.rows()["arc_diameter_um"].isVisibleTo(s)


def test_provenance_pills(win):
    rows = win.settings.rows()
    assert rows["layer_height_um"].tag.text() == "ASSUMED"
    assert rows["critical_angle_deg"].tag.text() == "ASSUMED"
    win.settings.confirm.setChecked(True)
    assert rows["critical_angle_deg"].tag.text() in ("yours", "ASSUMED")
    assert rows["layer_height_um"].tag.text() == "ASSUMED"           # always an estimate in the outputs


# --------------------------------------------------------------------------- #
# STL workflow: suggestion → estimate → gate → job → result
# --------------------------------------------------------------------------- #
def test_three_values_gate_blocks_the_slice(win):
    load(win, VERTICAL, confirm=False)
    g = win.slice_gate()
    assert not g["enabled"] and g["review"] and "Confirm your values" in g["gate"][1]
    win.begin_slice()
    assert win.job is None
    win.settings.confirm.setChecked(True)
    settle(win)
    assert win.slice_gate()["enabled"]
    assert win.inspector.action.primary.isEnabled()


def test_suggestion_prefills_the_size(win):
    # 2026-12-12 (1.9, row B2): a model keeps its size as loaded (×1) and the suggestion is a read-only estimate; the
    # size follows the suggestion only when a project or undo step says so (apply_suggestion, below). Was: the
    # suggestion was the size on load (size_src "suggestion", from_sugg)
    load(win, VERTICAL)
    card = win.model_card
    sug = card.suggestion()
    assert sug.get("scale") and card.size_src == "loaded"
    assert card.height.value() == pytest.approx(round(float(win.model.info.extents_mm[2]) * 1000.0, 2))
    size = card.size_choice(win.settings.state().prof)
    assert not size.from_sugg and size.scale == 1.0 and size.height_mm is None
    type_into(card.height, "200")                                   # a typed size replaces the suggestion
    size = card.size_choice(win.settings.state().prof)
    assert card.size_src == "height" and size.height_mm == pytest.approx(0.2) and size.scale is None
    card.mode.set_current("fit", emit=True)
    type_into(card.fit_h, "150")
    size = card.size_choice(win.settings.state().prof)
    fit, _ = H.fit_for(win.model.info.extents_mm, None, None, 150.0, False, 2.0)
    assert size.scale == pytest.approx(fit.scale) and not size.from_sugg
    card.apply_suggestion(round(sug["height_mm"] * 1000.0, 2))
    assert card.size_choice(win.settings.state().prof).from_sugg


def test_slice_through_the_job_equals_the_pipeline(win):
    load(win, TILT30)
    req = win.current_request()
    assert req is not None and win.slice_gate()["enabled"]
    slice_and_wait(win)
    ps = win.ps
    assert ps is not None and ps.kind == "stl" and ps.key == req["key"]
    prof = H.profile_from_key(req["prof_key"])
    res = pipeline.slice_stl(Path(req["path"]), prof, name=req["name"], target_height_mm=req["height_mm"],
                             scale=req["scale"], passes=req["passes"], cal_box_mm=req["cal"],
                             square_fillets=req["square_fillets"], workers=1)
    ref = res.summary()
    for k in ("layers", "columns", "paths", "predicted_features", "predicted_features_with_cal_box",
              "dropped_subtrace", "flag_counts"):
        assert ps.summary[k] == ref[k], k
    res.plan.source_stl = ps.plan.source_stl
    assert H.plan_to_json(ps.plan) == H.plan_to_json(res.plan)
    # the window shows it: workspace, verdict, status bar, stepper, "up to date"
    assert win._ws_has_plan and win.ws.mode() in C.MODES and win.ws.mode() != "model"   # contract: show_plan
    assert win.inspector.verdict.isVisible() and win.inspector.verdict.chip.property("status") == "fail"
    assert win.statusbar_w.counts["fail"].text().endswith("fail")
    # v1.3 (2026-11-07), pinned wording changed: a button says ≤ 3 words ("Up to date"; "Sliced — up to
    # date" leads its tooltip). Was: assert win.slice_gate()["text"] == "Sliced — up to date"
    # v1.4 (/ R24, 2026-11-08), pinned wording changed: up to date → Export… in the primary slot.
    # Was: assert win.slice_gate()["text"] == "Up to date"
    assert win.slice_gate()["text"] == "Export…" and win.slice_gate()["action"] == "export"
    assert J.RESULTS.get(req["key"]) is not None
    assert win.inspector.stepper.states().get("Review") == "cur"


def test_result_cache_and_stale_banner(win):
    load(win, VERTICAL)
    slice_and_wait(win)
    key = win.ps.key
    type_into(win.model_card.name, "Other_name")
    settle(win)
    assert win.inspector.stale.isVisible()                         # inputs changed since this slice
    type_into(win.model_card.name, win.ps.plan.name)
    settle(win)
    win.reset()
    assert win.ps is None and win.model is None
    load(win, VERTICAL)
    assert win.current_request()["key"] == key
    assert wait(lambda: win.slice_gate()["enabled"], 90)
    win.begin_slice()
    pump(0.05)
    assert win.job is None and win.ps is not None and win.ps.key == key        # installed from the cache
    assert any("from the cache" in t.text.text() for t in win.toasts.toasts())


def test_cancel_stops_the_job_and_keeps_the_previous_result(win, monkeypatch):
    load(win, VERTICAL)
    from ajslice.progress import ProgressEvent

    def slow(path, profile, *, progress=None, cancel=None, **kw):
        for i in range(2000):
            if progress:
                progress(ProgressEvent(stage="slice", message=f"slicing layer {i}", fraction=i / 2000, k=i,
                                       n_layers=2000))
            cancel.check()
            time.sleep(0.005)
        raise AssertionError("never cancelled")
    monkeypatch.setattr(H, "run_pipeline", slow)
    assert wait(lambda: win.slice_gate()["enabled"], 90)
    win.begin_slice()
    assert wait(lambda: win.job is not None and win.job.n_events > 3, 10)
    assert win.inspector.action.page() == "progress" and win.a_cancel.isEnabled()
    assert win.statusbar_w.bar.isVisible()
    win.a_cancel.trigger()                                          # Esc
    assert wait(lambda: win.job is None, 20)
    assert win.ps is None and win.last_job["status"] == "cancelled"
    assert "cancelled" in win.statusbar_w.job.text()
    assert any("cancelled" in t.text.text() for t in win.toasts.toasts())
    assert win.inspector.action.page() == "idle"


def test_large_slice_asks_first(win, monkeypatch):
    load(win, VERTICAL)
    monkeypatch.setattr(H, "needs_confirmation", lambda est: True)
    assert wait(lambda: win.slice_gate()["enabled"], 90)
    win.begin_slice()
    pump(0.05)
    bar = win.inspector.action
    assert bar.page() == "confirm" and win.job is None
    assert "This will slice" in bar.confirm._text.text()
    bar.confirm.b_no.click()
    assert bar.page() == "idle" and win.job is None
    win.begin_slice()
    pump(0.02)
    bar.confirm.b_go.click()
    assert wait(lambda: win.job is None, 60)
    settle(win)
    assert win.ps is not None


# --------------------------------------------------------------------------- #
# inspector, flags, exports
# --------------------------------------------------------------------------- #
def test_inspector_follows_the_layer_and_flags_go_to_layers(win):
    load(win, TILT30)
    slice_and_wait(win)
    ps = win.ps
    k = ps.ranges[0].k0 if ps.ranges else ps.plan.n_layers // 2
    win.go_layer(k + 3)
    assert wait(lambda: win.inspector.layer.title.text() == f"Layer {k + 3:,}", 5)
    lv = A.layer_view(ps.plan, k + 3, ps.statuses, win._explain(k + 3), has_mesh=True)
    assert win.inspector.layer.question.isVisible() == bool(lv.question or lv.ok_title)
    flags = win.inspector.flags
    rows = flags.model.rows()
    # v1.3 (/ H3, 2026-11-07), pinned wording changed: the Flags tab shows the core messages through
    # adapters.ui_marks ("(est.)", never "(ours)"). Was: assert rows == H.flags_table(…) as written in files
    want = H.flags_table(ps.plan.flags, {"fail", "warn"}, {c["code"] for c in H.flag_code_counts(ps.plan.flags)})
    for r in want:
        for key in ("message", "detail"):
            if isinstance(r.get(key), str):
                r[key] = A.ui_marks(r[key])
    # v1.4 (/ R14, 2026-11-08): the tab groups the flags by run of layers (adapters.group_flag_rows) — one row
    # per run, the same flags. Was: assert rows == want
    assert rows == A.group_flag_rows(want) and not any("(ours)" in str(r.get("message")) for r in rows)
    assert sum(r["n"] for r in rows) == len(want)
    with_k = next(r for r in rows if r.get("k") is not None)
    flags.layerRequested.emit(int(with_k["k"]))
    assert wait(lambda: win.ws.layer() == int(with_k["k"]), 5)
    win.statusbar_w.counts["fail"].click()
    assert wait(lambda: win.ws.layer() == A.first_layer_of(ps.statuses, "fail"), 5)


def _no_dxf_times(data: bytes) -> bytes:
    """What differs between two calls of the same DXF helper (ezdxf writes the clock and a random GUID): the header's
    $TD… times, $FINGERPRINTGUID / $VERSIONGUID and ezdxf's 'version @ timestamp' variables — masked, all else equal."""
    data = re.sub(rb"(\$TD[A-Z]+\r?\n *40\r?\n)[0-9.]+", rb"\1<time>", data)
    data = re.sub(rb"(\$(?:FINGERPRINT|VERSION)GUID\r?\n *2\r?\n)\{[0-9A-Fa-f-]+\}", rb"\1<guid>", data)
    return re.sub(rb"(\d+\.\d+\.\d+ @ )[0-9T:.+-]+", rb"\1<time>", data)


def _members(data: bytes) -> dict:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        return {n: zf.read(n) for n in zf.namelist()}


def test_every_export_writes_the_helper_bytes(win):
    load(win, TILT30)
    slice_and_wait(win)
    ps = win.ps
    win.open_export()
    sh = win._export_sheet
    assert wait(lambda: sh.bundle is not None and sh.bands is not None and sh.sheet_png is not None, 60)
    ref = H.build_exports(ps.plan, ps.summary)
    d = win.dialogs
    b = sh.bundle
    for row, data, mine in ((sh.r_lsp, ref.lsp, b.lsp), (sh.r_plan, ref.plan_json, b.plan_json),
                            (sh.r_dxf, ref.dxf, b.dxf)):
        assert row.btn.isEnabled()
        row.btn.click()
        assert d.saved[-1].read_bytes() == mine                       # the file = the helper's bytes
        assert _no_dxf_times(mine) == _no_dxf_times(data)             # = a fresh H.build_exports
    # summary.json = the CLI's file: H.cli_summary_json with the band set on screen and the slice's estimate
    sh.r_sum.btn.click()
    summ = json.loads(d.saved[-1].read_text())
    from types import SimpleNamespace
    res = [SimpleNamespace(path=Path(r["file"]), predicted_features=r["predicted_features"]) for r in sh.bands.rows]
    files = json.loads(b.summary_json)["files"][:2] + [n for n in summ["files"] if "_B" in n or "_runsheet" in n] + \
        [b.plan_json_name, b.summary_json_name]
    assert d.saved[-1].read_bytes() == H.cli_summary_json(ps.plan, ps.summary, files, sh.band_specs, res, ps.estimate)
    assert summ["bands"] and summ["run_sheet"] and summ["estimate"]["n_layers"] == ps.plan.n_layers
    assert summ["estimate"]["actual_seconds"] is not None
    sh.b_all.click()
    for n, data in ((b.lsp_name, b.lsp), (b.summary_json_name, sh.summary_json()),
                    (b.plan_json_name, b.plan_json), (b.dxf_name, b.dxf)):
        assert (d.folder_path / n).read_bytes() == data
    sh.b_all.click()                                                # a second save never replaces a file
    assert any("not replaced" in t.text.text() for t in win.toasts.toasts())
    n, sp, dr, zr, dxf = sh.band_inputs()
    bref = H.build_bands(ps.plan, ps.summary, n, sp, dr, zr, with_dxf=dxf)
    assert sh.bands.rows == bref.rows
    sh.b_zip.click()
    got, want = _members(d.saved[-1].read_bytes()), _members(bref.zip_bytes)
    assert sorted(got) == sorted(want)
    assert all(_no_dxf_times(got[n]) == _no_dxf_times(want[n]) for n in want)
    sh.b_rs.click()
    assert d.saved[-1].name.endswith("_runsheet.md")
    assert d.saved[-1].read_bytes() == _members(bref.zip_bytes)[d.saved[-1].name]
    from ajslice.preview.frames import LayerSweep
    sh.b_sheet.click()
    assert d.saved[-1].read_bytes() == LayerSweep(ps.plan, layer_status=ps.statuses or None).contact_sheet(12)
    sh.close_sheet()
    assert not sh.isVisible()


def test_layer_frames_are_written_only_where_chosen(win, tmp_path):
    load(win, VERTICAL)
    slice_and_wait(win)
    win.open_export()
    sh = win._export_sheet
    out = tmp_path / "frames"
    sh.frames_dir.setText(str(out))
    sh.step.setValue(50)
    sh._frames_label()
    sh.b_frames.click()
    assert wait(lambda: out.is_dir() and len(list(out.glob("*.png"))) == len(range(0, win.ps.plan.n_layers, 50)), 60)


# --------------------------------------------------------------------------- #
# no dead controls
# --------------------------------------------------------------------------- #
_SIGS = {"clicked()", "clicked(bool)", "toggled(bool)", "pressed()", "released()"}


def _connected(obj) -> bool:
    return any(obj.receivers(SIGNAL(s)) > 0 for s in _SIGS)


def test_no_control_without_a_handler(win):
    load(win, TILT30)
    slice_and_wait(win)
    win.open_export()
    pump(0.1)
    win._export_sheet.close_sheet()
    win.open_shortcuts()
    win.open_about()
    win.set_source("param")
    win.set_source("lib")
    pump(0.05)
    dead = []
    for b in win.findChildren(QAbstractButton):
        if win.ws.isAncestorOf(b) or b is win.ws:
            continue                                              # the workspace is
        p = b.parent()
        if isinstance(p, (QTabBar, QScrollBar)) or isinstance(p, QLineEdit) or b.objectName().startswith("qt_"):
            continue                                              # Qt's own internal buttons
        if isinstance(b, QToolButton) and b.menu() is not None:
            continue                                              # opens its menu
        if _connected(b):
            continue
        if not b.isEnabled() and b.toolTip():
            continue                                              # deliberately disabled, says why
        dead.append(f"{type(b).__name__} {b.text()!r} {b.toolTip()!r} parent={type(p).__name__}")
    assert not dead, "\n".join(dead)
    for a in win.actions() + win.menu.actions():
        if a.isSeparator() or a.menu() is not None:
            continue
        assert a.receivers(SIGNAL("triggered()")) > 0 or a.receivers(SIGNAL("triggered(bool)")) > 0 or \
            (not a.isEnabled() and a.toolTip()), a.text()
