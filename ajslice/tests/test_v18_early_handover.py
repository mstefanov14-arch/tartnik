"""The designs scored before a stop are kept: the command line stopped by SIGTERM / Ctrl-C, and the app's *Cancel*
(`gui/optimizer.py` `_show_early`).  Synthetic models only (`SYNTH_v160_tee`, `SYNTH_mushroom`)."""
from __future__ import annotations

import json
import os
import signal
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TEE = REPO / "fixtures" / "synthetic_v160" / "SYNTH_v160_tee.stl"


# --------------------------------------------------------------------------------------------- the command line
# 2026-12-01 (1.8, D1c): writing each design as it is scored (`scored_so_far/`) is now the switch --write-as-scored,
# off by default (it cost 12–28 CPU s per run, +30–41 %, in the gate runs); a stopped run still writes the designs
# scored by then (kept in memory). The signal is sent from the run's own hand-over (`_Handover.scored`), which needs
# no callback, so the default run is tested as it is; the switch is tested beside it.
def _signal_after_first_design(monkeypatch, sig):
    from ajslice.optimize import candidates as C
    real = C._Handover.scored

    def scored(self, cand, out):
        real(self, cand, out)
        if self.n_scored == 1:
            os.kill(os.getpid(), getattr(signal, sig))
    monkeypatch.setattr(C._Handover, "scored", scored)


@pytest.mark.parametrize("write", [False, True])
@pytest.mark.parametrize("sig", ["SIGTERM", "SIGINT"])
@pytest.mark.parametrize("preset", ["300", "300-LFP"])
def test_cli_stopped_by_a_signal_writes_the_designs_scored(write, sig, preset, tmp_path, capsys, monkeypatch):
    """The signal arrives right after the first design is scored: the run stops, that design is written as the ranked
    folder #1, the summary says stopped_early, stdout says so, and no scored_so_far/ is left (with the switch it was
    written while the run went on, then removed)."""
    from ajslice import cli
    _signal_after_first_design(monkeypatch, sig)
    before = (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT))
    out = tmp_path / "o"
    flags = ["--preset", "300", "--crit", "40", "--layer", "2", "--droplet", "30"] if preset == "300" else \
        ["--preset", preset]
    rc = cli.main(["optimize", str(TEE), "--intent", "preserve", "--height", "110", *flags, "--out", str(out)]
                  + (["--write-as-scored"] if write else []))
    cap = capsys.readouterr()
    assert rc == 0, cap.err
    assert "stopping: the designs scored so far are kept" in cap.err
    assert ("scored design 1" in cap.err) == write                     # the as-scored write only with the switch
    assert "stopped early: 1 design scored, the ranking is not final — the folders hold the designs scored" in cap.out
    summ = json.loads((out / "optimize_summary.json").read_text(encoding="utf-8"))
    assert summ.get("stopped_early") is True and len(summ["candidates"]) == 1
    assert summ["notes"][0] == "stopped early: 1 design scored, the ranking is not final"
    folder = out / summ["candidates"][0]["files"]["lsp"]
    assert folder.is_file() and folder.stat().st_size > 0              # the scored design's files are in place
    assert not (out / "scored_so_far").exists()
    assert (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)) == before   # handlers given back


@pytest.mark.parametrize("preset", ["300", "300-LFP"])
def test_cli_default_run_writes_no_scored_folder(preset, tmp_path, capsys, monkeypatch):
    """A default run never writes scored_so_far/ (not even during the run) and says nothing of it."""
    from ajslice import cli
    made = []
    real = cli._EarlyWriter.__call__
    monkeypatch.setattr(cli._EarlyWriter, "__call__", lambda self, c, i: (made.append(1), real(self, c, i)))
    out = tmp_path / "o"
    flags = ["--preset", "300", "--crit", "40", "--layer", "2", "--droplet", "30"] if preset == "300" else \
        ["--preset", preset]
    rc = cli.main(["optimize", str(TEE), "--intent", "preserve", "--height", "110", *flags, "--out", str(out)])
    err = capsys.readouterr().err
    assert rc == 0 and "scored design" not in err and not made
    assert not (out / "scored_so_far").exists()
    summ = json.loads((out / "optimize_summary.json").read_text(encoding="utf-8"))
    assert summ["candidates"] and "stopped_early" not in summ


def test_cli_write_as_scored_run_leaves_no_scored_folder(tmp_path, capsys):
    from ajslice import cli
    out = tmp_path / "o"
    rc = cli.main(["optimize", str(TEE), "--intent", "preserve", "--height", "110", "--preset", "300-LFP",
                   "--write-as-scored", "--out", str(out)])
    err = capsys.readouterr().err
    assert rc == 0 and "scored design 1" in err
    assert not (out / "scored_so_far").exists()
    assert "stopped_early" not in json.loads((out / "optimize_summary.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------------- the app
pytest.importorskip("PySide6")
from .test_v11_g3 import close_win, finish, make_win, pump, run_sheet, sliced_mushroom, wait  # noqa: E402
from .test_gui_app import qapp  # noqa: E402,F401


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    from ajslice.ui import jobs as J
    monkeypatch.setenv("AJSLICE_LIBRARY", str(tmp_path / "lib"))
    J.RESULTS.clear()
    w = make_win(tmp_path, monkeypatch)
    yield w
    close_win(w)


@pytest.mark.slow
def test_app_cancel_after_a_design_was_scored_offers_it_stopped_early(win):
    """A real worker: Cancel once it has sent its first scored design; the sheet shows the design(s) with the plain
    label, not "nothing was saved"."""
    # 2026-12-01 (1.8 E1): the test waited on times and raced the run's own end (the run could
    # finish between the first scored design and the click, or the cancel could miss the 30 s window). Now the worker
    # holds after sending its first design (test hook "hold-after-scored") until the cancel ends it, and the test
    # waits on the job's own done event; the timeouts only bound a hung test. The assertions are unchanged.
    sliced_mushroom(win)
    sh = run_sheet(win, hook="hold-after-scored")
    job = sh.job
    assert wait(lambda: bool(getattr(job, "_scored", None)) or not job.running, 240)
    assert job.running, "the run finished before a design was scored; nothing to cancel"
    sh.cancel.click()
    assert job.wait(120), "the cancelled job did not end"
    finish(sh, 120)
    assert job.status == "cancelled" and job.early is not None
    txt = sh.cmp_note.text()
    assert sh.cmp_note.isVisible() and txt.startswith("Stopped early:") and "the ranking is not final" in txt
    assert sh.error._text.text() == txt                                # (the setup page's banner says the same)
    assert sh.candidates and all(c.mesh is not None for c in sh.candidates)
    assert "nothing was saved" not in txt


@pytest.mark.slow
def test_app_cancel_before_any_design_keeps_the_old_cancelled_state(win):
    # 2026-12-13 (1.9): the last time-bound step of this file. After the click the test gave the sheet 10 s to clear
    # its job, a race with the cancel's own helper thread (terminate, a grace period, kill) on a loaded machine. Now
    # it waits on the job's done event first, as the test above does; the timeouts only bound a hung test, well above
    # the time the steps take. The assertions are unchanged.
    sliced_mushroom(win)
    sh = run_sheet(win, hook="hang")
    assert wait(lambda: sh.job is not None and sh.job.n_events > 0, 120)
    job = sh.job
    sh.cancel.click()
    assert job.wait(120), "the cancelled job did not end"
    finish(sh, 120)
    assert job.status == "cancelled" and job.early is None
    assert "nothing was saved or shown" in sh.error._text.text() and not sh.candidates
    pump(0.1)
