"""
v1.3 item 5 (Mike 2026-11-06: "on uploading the coasters, the estimate slicer takes quite some time … maybe make it a
proper loading bar animation?"): one ProgressBar (stage, percent, time left) fed from the worker through a
thread-safe ProgressFeed; `pipeline.estimate_slice(progress=…)` reports its stages.
"""
from __future__ import annotations

import os

import pytest
import trimesh

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ajslice import pipeline
from ajslice.model import ProcessProfile


def test_feed_never_goes_backwards_and_clamps():
    from ajslice.gui.widgets import ProgressFeed
    f = ProgressFeed()
    f(0.4, "a"); f(0.2, "b"); f(1.7, "")
    assert f.get() == (1.0, "b")


def test_estimate_reports_its_stages_in_order():
    seen = []
    m = trimesh.creation.box((1.0, 1.0, 0.2))
    pipeline.estimate_slice(m, ProcessProfile.from_nozzle(300), target_height_mm=0.1, sample_layers=5,
                            progress=lambda f, t: seen.append((f, t)))
    fr = [f for f, _ in seen]
    assert fr == sorted(fr) and fr[0] < 0.1 and fr[-1] >= 0.4
    texts = " ".join(t for _, t in seen)
    assert "Preparing the mesh" in texts and "Timing sample layer" in texts


def test_estimate_without_progress_unchanged():
    m = trimesh.creation.box((1.0, 1.0, 0.2))
    a = pipeline.estimate_slice(m, ProcessProfile.from_nozzle(300), target_height_mm=0.1, sample_layers=5)
    assert a.n_layers == 50


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_progress_bar_shows_percent_and_hides_when_done(qapp):
    from ajslice.gui.widgets import ProgressBar, ProgressFeed
    b = ProgressBar()
    feed = ProgressFeed()
    b.follow(feed, "Estimating the slice")
    assert not b.isHidden() and b.stage.text() == "Estimating the slice"
    feed(0.42, "Timing sample layer 3")
    b._poll()
    assert b.pct.text().startswith("42 %") and b.stage.text() == "Timing sample layer 3"
    b.finish()
    assert b.isHidden()


def test_action_bar_has_a_hidden_estimate_bar(qapp):
    from ajslice.gui.inspector import ActionBar
    a = ActionBar()
    assert a.est_bar.isHidden()


def test_busy_mode_then_determinate(qapp):
    from ajslice.gui.widgets import ProgressBar, ProgressFeed
    b = ProgressBar()
    b.busy("Reading the model")
    assert b.bar.maximum() == 0 and not b.isHidden() and b.pct.text() == ""
    b.follow(ProgressFeed(), "Estimating the slice")
    assert b.bar.maximum() == 1000
    b.finish()
    assert b.isHidden()
