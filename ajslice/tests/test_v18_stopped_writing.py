"""The command line after a stop (1.8 wave 3, package E1b): it says what it does while it writes the designs scored by
then (each checked to reopen first, B-12), and a second Ctrl-C / stop signal during that writing is safe — the design
being written is finished or its folder removed, and `optimize_summary.json` lists exactly the designs fully written.
Every step is triggered on an event of the run (a design scored, a design's STL check begun, a design written), never
on a time.  Synthetic model only (`SYNTH_v160_tee` at 110 µm), presets 300 (Mike's values typed) and 300-LFP."""
from __future__ import annotations

import json
import os
import signal
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TEE = REPO / "fixtures" / "synthetic_v160" / "SYNTH_v160_tee.stl"
PRESETS = ["300", "300-LFP"]


def _flags(preset: str) -> list:
    return ["--preset", "300", "--crit", "40", "--layer", "2", "--droplet", "30"] if preset == "300" else \
        ["--preset", preset]


def _stop_after_first_design(monkeypatch, sig: str = "SIGTERM") -> None:
    """The first stop: right after the first design is scored (the run's own hand-over)."""
    from ajslice.optimize import candidates as C
    real = C._Handover.scored

    def scored(self, cand, out):
        real(self, cand, out)
        if self.n_scored == 1:
            os.kill(os.getpid(), getattr(signal, sig))
    monkeypatch.setattr(C._Handover, "scored", scored)


def _run(tmp_path, preset):
    from ajslice import cli
    out = tmp_path / "o"
    rc = cli.main(["optimize", str(TEE), "--intent", "preserve", "--height", "110", *_flags(preset), "--out", str(out)])
    return rc, out


@pytest.mark.parametrize("preset", PRESETS)
def test_a_stopped_run_says_what_it_writes(preset, tmp_path, capsys, monkeypatch):
    """One stop: the lines say the run stopped, how many designs it scored, that writing and checking them can take a
    few minutes, and each design as its writing starts and ends; the summary and the exit code are as before."""
    _stop_after_first_design(monkeypatch)
    rc, out = _run(tmp_path, preset)
    err = capsys.readouterr().err
    assert rc == 0, err
    assert "[optimize] stopped: 1 design scored by then; writing 1 of them now" in err
    assert "which can take a few minutes" in err
    lines = err.splitlines()
    i0 = next(i for i, ln in enumerate(lines) if ln.startswith("[optimize] writing design 1 of 1: "))
    i1 = next(i for i, ln in enumerate(lines) if ln.startswith("[optimize] design 1 of 1 written: "))
    assert i0 < i1
    summ = json.loads((out / "optimize_summary.json").read_text(encoding="utf-8"))
    assert summ.get("stopped_early") is True and len(summ["candidates"]) == 1 and "writing_interrupted" not in summ


@pytest.mark.parametrize("sig", ["SIGINT", "SIGTERM"])
@pytest.mark.parametrize("preset", PRESETS)
def test_a_second_stop_during_a_designs_write_removes_its_folder(sig, preset, tmp_path, capsys, monkeypatch):
    """The second stop arrives while design 1 is written (its .lsp, plan and summary are on disk; its STL check has
    begun): its folder is removed, the summary lists no design and says the writing was interrupted, exit code 2."""
    from ajslice.optimize import candidates as C
    _stop_after_first_design(monkeypatch)
    real = C.candidate_stl_bytes
    seen = []

    def stl_bytes(c):
        seen.append(sorted(p.name for p in (tmp_path / "o").rglob("*") if p.is_file()))
        os.kill(os.getpid(), getattr(signal, sig))      # the second stop, inside the design's STL check
        return real(c)
    monkeypatch.setattr(C, "candidate_stl_bytes", stl_bytes)
    before = (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT))
    rc, out = _run(tmp_path, preset)
    err = capsys.readouterr().err
    assert seen and any(n.endswith(".lsp") for n in seen[0]), "the second stop did not come during the write"
    assert rc == 2, err
    assert not [p for p in out.iterdir() if p.is_dir()], "a design folder was left"
    summ = json.loads((out / "optimize_summary.json").read_text(encoding="utf-8"))
    assert summ["candidates"] == [] and summ.get("writing_interrupted") is True and summ.get("stopped_early") is True
    assert summ["notes"][-1].startswith("the writing was stopped by a second stop: 0 of 1 designs written")
    assert "was not finished and its folder was removed" in summ["notes"][-1]
    assert "[optimize] the writing was stopped by a second stop" in err
    assert (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)) == before   # handlers given back


@pytest.mark.parametrize("preset", PRESETS)
def test_a_second_stop_after_the_last_design_is_written_changes_nothing(preset, tmp_path, capsys, monkeypatch):
    """The second stop arrives just after the (only) design is written: it stays whole, STL included, and the run
    ends as a single stop does (exit code 0, no interruption noted)."""
    from ajslice import cli
    _stop_after_first_design(monkeypatch)
    real = cli._StoppedWriting.done

    def done(self, i, name, how):
        real(self, i, name, how)
        if i == 1:
            os.kill(os.getpid(), signal.SIGINT)
    monkeypatch.setattr(cli._StoppedWriting, "done", done)
    rc, out = _run(tmp_path, preset)
    err = capsys.readouterr().err
    assert rc == 0, err
    summ = json.loads((out / "optimize_summary.json").read_text(encoding="utf-8"))
    assert len(summ["candidates"]) == 1 and "writing_interrupted" not in summ
    files = summ["candidates"][0]["files"]
    assert {"stl", "lsp", "plan_json", "summary_json"} <= set(files)
    assert all((out / f).is_file() and (out / f).stat().st_size > 0 for f in files.values())
