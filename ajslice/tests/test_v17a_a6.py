"""1.7a A6 (FOLLOWUPS §2, §3): the `release` marker, the runner's `joints` / `gui` / `release` tiers, the scorecard
runner on two slots, and the lazy joint-coupon estimate.  Fake trees and SYNTHETIC inputs only; no assertion on
seconds."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from ajslice.tests import conftest as CF

REPO = Path(__file__).resolve().parents[2]
SUITE = str(REPO / "kit" / "suite.sh")
_INI = "[pytest]\naddopts = -q\nmarkers =\n    tier0: x\n    tier1: x\n    nightly: x\n    release: x\n"


def _env(**extra):
    env = dict(os.environ, PYTHONPATH=str(REPO), QT_QPA_PLATFORM="offscreen")
    for k in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "AJSLICE_RELEASE", "JOINT_FILES"):
        env.pop(k, None)
    env.update(extra)
    return env


def _results(out: Path) -> dict:
    rows = {}
    for ln in (out / "results.txt").read_text().splitlines():
        f, rest = ln.split(" ", 1)
        rows[f] = dict(kv.split("=", 1) for kv in rest.split(" | ")[0].split() if "=" in kv)
    return rows


def _collect(*args, **env):
    r = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--collect-only", "--verbosity=-1",
                        *args], cwd=REPO, env=_env(**env), capture_output=True, text=True, timeout=600)
    assert r.returncode in (0, 5), r.stdout[-2000:] + r.stderr[-2000:]
    return {ln.strip() for ln in r.stdout.splitlines() if "::" in ln and not ln.startswith(("ERROR", "FAILED"))}


# ------------------------------------------------------------------ the release marker (test_v17_p.py's full sweep)
def test_the_full_sweep_is_release_only_and_no_unit_is_dropped():
    f = "ajslice/tests/test_v17_p.py"
    every = _collect(f, AJSLICE_RELEASE="1")
    plain = _collect(f)
    rel = _collect(f, "-m", "release")
    nightly = _collect(f, "-m", "nightly")
    sweep = {n for n in every if "test_every_synthetic_fixture_pairs_exactly[" in n}
    from ajslice.tests import test_v17_p as TP
    assert len(sweep) == len(TP._keys()) > len(TP.SAMPLE)                 # every unit is still a test
    assert rel and rel <= sweep and plain == every - rel                  # a default run leaves out only `release`
    assert plain | rel == every                                           # nothing dropped
    assert {n for n in nightly if n in sweep} == sweep - rel               # the sample stays nightly
    assert {n.split("[", 1)[1][:-1] for n in sweep - rel} == set(TP.SAMPLE)
    print(f"sweep {len(sweep)}: nightly sample {len(sweep - rel)}, release {len(rel)} (ours)")


@pytest.mark.tier0
def test_release_included_reads_the_marker_expression_and_the_environment(monkeypatch):
    class C:
        def __init__(self, e):
            self.e = e

        def getoption(self, name):
            assert name == "markexpr"
            return self.e
    monkeypatch.delenv("AJSLICE_RELEASE", raising=False)
    assert not CF.release_included(C("")) and not CF.release_included(C("nightly"))
    assert not CF.release_included(C("not releasee"))
    assert CF.release_included(C("release")) and CF.release_included(C("nightly or release"))
    assert CF.release_included(None)                       # the tier test's direct call: nothing deselected
    monkeypatch.setenv("AJSLICE_RELEASE", "1")
    assert CF.release_included(C(""))


# ------------------------------------------------------------------ the runner's joints / gui / release tiers
_FILES = {
    "test_v17_j1.py": """
        import pytest
        @pytest.mark.tier1
        def test_mid():
            assert True
        @pytest.mark.nightly
        def test_night():
            assert True
    """,
    "test_v17_j8.py": """
        import pytest
        @pytest.mark.nightly
        def test_flat_slotted_rings():
            assert 1 == 2
    """,
    "test_not_a_joint.py": """
        import pytest
        @pytest.mark.tier1
        def test_other():
            assert True
        @pytest.mark.nightly
        @pytest.mark.release
        def test_only_at_release():
            assert True
    """,
    "test_window.py": """
        import pytest
        # opens the app: PySide6
        @pytest.mark.tier1
        def test_win():
            assert True
    """,
}


def _tree(root: Path) -> Path:
    t = root / "tree"
    (t / "ajslice" / "tests").mkdir(parents=True)
    (t / "pytest.ini").write_text(_INI)
    for name, src in _FILES.items():
        (t / "ajslice" / "tests" / name).write_text(textwrap.dedent(src))
    return t


def _run(mode, tree, out, **env):
    return subprocess.run(["bash", SUITE, mode, str(tree), str(out)], capture_output=True, text=True, timeout=600,
                          env=_env(PYTHON=sys.executable, LOCKDIR=str(out.parent / "locks"), HEAVY="", WORKERS="2",
                                   **env))


def test_the_joints_tier_runs_every_test_of_the_listed_files_and_names_a_missing_one(tmp_path):
    tree = _tree(tmp_path)
    out = tmp_path / "joints"
    r = _run("joints", tree, out, JOINT_FILES="test_v17_j1 test_v17_j8 test_v17_j9_gone")
    rows = _results(out)
    assert r.returncode == 1, r.stdout + r.stderr
    assert set(rows) == {"ajslice/tests/test_v17_j1.py", "ajslice/tests/test_v17_j8.py",
                         "ajslice/tests/test_v17_j9_gone.py"}             # not test_not_a_joint / test_window
    assert rows["ajslice/tests/test_v17_j1.py"]["state"] == "PASS"
    assert rows["ajslice/tests/test_v17_j1.py"]["passed"] == "2"          # the nightly test too
    assert rows["ajslice/tests/test_v17_j8.py"]["state"] == "FAIL"        # wave 1's regression would be seen
    assert rows["ajslice/tests/test_v17_j9_gone.py"]["state"] == "MISSING"
    _run("joints", tree, out, JOINT_FILES="test_v17_j1 test_v17_j8 test_v17_j9_gone")       # resumable
    assert len((out / "results.txt").read_text().splitlines()) == 3


@pytest.mark.tier0
def test_the_default_joint_list_is_the_one_the_gate_uses():
    sh = Path(SUITE).read_text()
    i = sh.index('JOINT_FILES=${JOINT_FILES:-"')
    names = sh[i:sh.index('"}', i)].split('"', 1)[1].replace("\\\n", " ").split()
    # (2026-11-23: test_v17_j2 and test_v17_j6 added — every test_v17_j*.py, as PLAN_v1.7a's gate rule says; the wave 2
    # gate met a failure in test_v17_j2 that the first list did not run)
    assert names == ["test_v17_j0", "test_v17_j1", "test_v17_j1b", "test_v17_j2", "test_v17_j2c", "test_v17_j3",
                     "test_v17_j5", "test_v17_j6", "test_v17_j7", "test_v17_j8", "test_v13_joints", "test_v14_loop_pins", "test_v15_pins",
                     "test_v17a_pins_rank", "test_v17a_w2_joints", "test_v17a_tangent_planes"]
    present = [n for n in names if (REPO / "ajslice" / "tests" / f"{n}.py").is_file()]
    print(f"joint files in this tree: {len(present)} of {len(names)} (ours)", sorted(set(names) - set(present)))


def test_the_gui_and_release_tiers_pick_their_files(tmp_path):
    tree = _tree(tmp_path)
    r = _run("gui", tree, tmp_path / "gui")
    assert r.returncode == 0, r.stdout + r.stderr
    assert set(_results(tmp_path / "gui")) == {"ajslice/tests/test_window.py"}
    r = _run("release", tree, tmp_path / "rel")
    rows = _results(tmp_path / "rel")
    assert r.returncode == 0, r.stdout + r.stderr
    assert set(rows) == {"ajslice/tests/test_not_a_joint.py"} and rows["ajslice/tests/test_not_a_joint.py"][
        "passed"] == "1"                                                    # only the release test of that file


# ------------------------------------------------------------------ the lazy estimates of the parametric card
def test_a_window_open_computes_no_card_estimate_and_showing_the_card_computes_it_once(tmp_path, monkeypatch):
    """FOLLOWUPS §2 (Mike 2026-11-18, decision 7): the card's estimates run when their page is first shown, not at
    every window open.  What was measured at the base (ours): every window open ran the pad page's shape estimate on
    the pool thread named "joint-estimate" while the card was hidden.  The line shown is the same as the synchronous
    estimate's."""
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QCoreApplication, QEvent, QSettings
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from ajslice.gui import param_panel as PP
    from ajslice.gui import window as W
    from ajslice.gui.demo import pump, wait
    calls = {"shape": 0, "joint": 0}
    s0, j0 = PP.shape_estimate, PP.joint_estimate

    def shape(*a, **k):
        calls["shape"] += 1
        return s0(*a, **k)

    def joint(*a, **k):
        calls["joint"] += 1
        return j0(*a, **k)
    monkeypatch.setattr(PP, "shape_estimate", shape)
    monkeypatch.setattr(PP, "joint_estimate", joint)
    monkeypatch.setenv("AJSLICE_LIBRARY", str(tmp_path / "lib"))
    monkeypatch.setenv("AJSLICE_GUI_DEV_WORKSPACE", "1")
    prefs = W.Prefs(QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat))
    cls = W.workspace_class()
    w = W.MainWindow(theme="dark", prefs=prefs, workspace_factory=lambda: W.make_workspace(cls, persist=False,
                                                                                           theme="dark"))
    try:
        w.resize(1600, 960)
        w.show()
        pump(1.5)                                          # past the card's 400 ms debounce
        card = w.struct_card
        assert not card.isVisible() and card.current_kind() == "pad"
        assert calls == {"shape": 0, "joint": 0} and not card._shape_est
        w.set_source("param")
        assert wait(lambda: bool(card._shape_est) and card._shape_future is None, 120)
        assert calls == {"shape": 1, "joint": 0}
        lazy = card._est_lbl["pad"].text()
        assert card._est_lbl["pad"].isVisible() and "(est.)" in lazy
        card._shape_est.clear()
        card.shape_estimate_now()                          # the synchronous path: the same line
        assert card._est_lbl["pad"].text() == lazy
        card.kind.set_current("joint", emit=True)
        assert wait(lambda: bool(card._jc_est) and card._jc_future is None, 120)
        assert calls["joint"] == 1 and card.jc_time.isVisible() and "(est.)" in card.jc_time.text()
    finally:
        w.close()
        w.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        pump(0.05)


# ------------------------------------------------------------------ the scorecard runner on both slots
_FAKE_RUN = """
import os, sys, time, pathlib
d = pathlib.Path(os.environ["A6_CTL"])
me = f"{os.getpid()}"
(d / f"start_{me}").write_text(" ".join(sys.argv[1:]))
live = len(list(d.glob("start_*"))) - len(list(d.glob("end_*")))
(d / f"live_{me}").write_text(str(live))
time.sleep(1.0)
(d / f"end_{me}").write_text("")
"""


def test_the_scorecard_runner_runs_two_at_a_time_each_run_once(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("a6_joint_scorecard", REPO / "kit" / "joint_scorecard.py")
    JS = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(JS)
    assert JS.WORKERS == 2
    man = JS.manifest()
    js = JS.jobs(man, "first")[:6]
    assert len(js) == 6
    ctl = tmp_path / "ctl"
    ctl.mkdir()
    fake = tmp_path / "fake_run.py"
    fake.write_text(textwrap.dedent(_FAKE_RUN))
    monkeypatch.setenv("A6_CTL", str(ctl))
    out = tmp_path / "sc"
    made = JS.run_all(out, man, js, [sys.executable, str(fake)], timeout=60, workers=2)
    assert sorted(JS.tag(r["model"], r["size"], r["preset"]) for r in made) == sorted(JS.tag(*j) for j in js)
    assert len(list(ctl.glob("start_*"))) == 6                            # each run once
    live = [int(p.read_text()) for p in ctl.glob("live_*")]
    assert max(live) == 2 and min(live) >= 1                               # two at once, never three
    assert all((out / "runs" / JS.tag(*j) / "done.json").is_file() for j in js)
    assert not list((out / "runs").glob("*/claim"))
    assert JS.run_all(out, man, js, [sys.executable, str(fake)], timeout=60, workers=2) == []   # resumable
    assert len(list(ctl.glob("start_*"))) == 6
