"""
Tartnik v1.8.0 MainWindow architecture tests (N2):
- ajslice/gui/window.py line count <= 1500
- SliceControllerMixin and ParamControllerMixin in MainWindow.__mro__
- Key extracted methods resolve cleanly to SliceControllerMixin / ParamControllerMixin
- Headless smoke instantiation verifying timers, profile loading, estimate computation, and slice trigger parity
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent, QSettings, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication, QMainWindow  # noqa: E402


GUI_DIR = Path(__file__).resolve().parents[1] / "gui"
FIX = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic"
VERTICAL = FIX / "SYNTH_cyl_vertical_d60_h400.stl"


def test_window_py_line_count_under_limit():
    lines = (GUI_DIR / "window.py").read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 1500, f"window.py has {len(lines)} lines (limit 1500)"


def test_mainwindow_mro_and_method_resolution():
    from ajslice.gui.g4_bridge import V11G4Mixin
    from ajslice.gui.menu_actions import V11PMixin
    from ajslice.gui.param_controller import ParamControllerMixin
    from ajslice.gui.project import ProjectMixin
    from ajslice.gui.slice_controller import SliceControllerMixin
    from ajslice.gui.window import MainWindow

    expected = (
        MainWindow,
        SliceControllerMixin,
        ParamControllerMixin,
        V11PMixin,
        V11G4Mixin,
        ProjectMixin,
        QMainWindow,
    )
    mro = MainWindow.__mro__
    indices = [mro.index(cls) for cls in expected]
    assert indices == sorted(indices), f"Unexpected MRO order: {mro}"

    slice_methods = (
        "_settings_changed",
        "_size_changed",
        "_inputs_changed",
        "_estimate",
        "_got_estimate",
        "current_request",
        "slice_gate",
        "_slice_gate",
        "_update_action",
        "primary",
        "begin_slice",
        "start_job",
        "cancel_slice",
        "cancel_or_close",
        "_poll_job",
        "_finish_job",
        "install_result",
        "_stepper_states",
        "_fresh",
        "_update_stale",
    )
    for name in slice_methods:
        assert name not in MainWindow.__dict__, f"{name} should not live directly on MainWindow"
        assert name in SliceControllerMixin.__dict__, f"{name} missing from SliceControllerMixin"
        assert getattr(MainWindow, name) is getattr(SliceControllerMixin, name)

    param_methods = (
        "active_profile",
        "apply_profile",
        "generate",
        "cancel_generate",
        "_generated",
        "_install",
        "_present",
        "_display",
        "_clear_plan",
        "_clear_display",
        "open_calib_images",
        "_show_electrode",
        "_diagnose",
        "_show_verdict",
        "open_optimizer",
        "use_candidate",
        "install_candidate",
        "unsaved_design",
        "confirm_unsaved",
        "rerun_optimizer",
        "slice_optimized_as_is",
        "_build_opt_banner",
        "_update_opt_banner",
        "show_joint",
    )
    # 1.9 (2026-12-13): the inks' mixin (rows C2 / C3) wraps four of these cooperatively — it runs, then calls
    # `super()`, so ParamControllerMixin's method still does the work. Allowed only for these four, only from
    # InkViewMixin, and only if the wrapper calls super().
    from ajslice.gui.ink_controller import InkViewMixin
    import inspect
    ink_wrapped = {"_present", "_display", "_clear_display", "_clear_plan"}
    for name in param_methods:
        assert name not in MainWindow.__dict__, f"{name} should not live directly on MainWindow"
        assert name in ParamControllerMixin.__dict__, f"{name} missing from ParamControllerMixin"
        got = getattr(MainWindow, name)
        if name in ink_wrapped and got is getattr(InkViewMixin, name, None):
            assert f"super().{name}(" in inspect.getsource(got), f"InkViewMixin.{name} must call super().{name}"
            continue
        assert got is getattr(ParamControllerMixin, name)


@pytest.fixture
def arch_win(tmp_path, monkeypatch):
    from .test_gui_app import StubDialogs, _ws_class, pump
    QApplication.instance() or QApplication([])
    monkeypatch.setenv("AJSLICE_LIBRARY", str(tmp_path / "lib"))
    from ajslice.gui.window import MainWindow, Prefs
    prefs = Prefs(QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat))
    w = MainWindow(theme="dark", library=str(tmp_path / "lib"), prefs=prefs, workspace_factory=_ws_class(monkeypatch))
    w.dialogs = StubDialogs(tmp_path)
    w.resize(1600, 960)
    w.show()
    pump(0.05)
    yield w
    w.dialogs.ask = lambda *a, **k: "discard"
    w.close()
    w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    pump(0.05)


def test_headless_smoke_timers_profile_estimate_and_slice(arch_win):
    from .test_gui_app import pump, settle, wait
    w = arch_win

    # Timers wired cleanly
    assert isinstance(w._settings_timer, QTimer) and w._settings_timer.isSingleShot()
    assert isinstance(w._est_timer, QTimer) and w._est_timer.isSingleShot()

    # Active profile load & apply
    nozzle, prof = w.active_profile()
    assert nozzle is not None and prof is not None
    w.apply_profile(nozzle, {"critical_angle_deg": 45.0})
    _, prof2 = w.active_profile()
    assert prof2.critical_angle_deg == pytest.approx(45.0)

    # Load model -> estimate computed -> confirmation gate -> confirm -> slice parity
    w.open_model(str(VERTICAL))
    assert wait(lambda: w.model is not None, 30)
    settle(w)
    assert w.est is not None and not w.est.get("error")
    gate_before = w.slice_gate()
    assert not gate_before["enabled"] and gate_before["review"]

    w.settings.confirm.setChecked(True)
    settle(w)
    req = w.current_request()
    assert req is not None and w.slice_gate()["enabled"]

    w.begin_slice()
    pump(0.05)
    if w.inspector.action.page() == "confirm":
        w._confirm_continue()
    assert wait(lambda: w.job is None, 90)
    settle(w)
    assert w.ps is not None and w.ps.kind == "stl" and w.ps.plan.n_layers > 0
