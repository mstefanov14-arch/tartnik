"""1.8 (package D1): the optimizer's limits on a work meter (`optimize(budget="work")`), the hand-over of each design
as it is scored, a cancelled run that returns what it scored, and the failed routes listed.

Every model here is synthetic (`fixtures/synthetic_v160/SYNTH_v160_tee.stl`, 110 µm: a run is a few CPU seconds).
Every check runs at preset 300 (Mike's values typed) and at preset 300-LFP (rules: nothing tuned to one ink)."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from ajslice import workmeter as W
from ajslice.baseline import _profile
from ajslice.io.stl import load_mesh
from ajslice.optimize import candidates as C
from ajslice.progress import CancelToken, Cancelled

REPO = Path(__file__).resolve().parents[2]
TEE = REPO / "fixtures" / "synthetic_v160" / "SYNTH_v160_tee.stl"
H_MM = 0.11
PRESETS = ("300", "300-LFP")
#: keys of a record that a clock writes as a report (masked, as the equality harness masks them)
CLOCK_KEYS = {"timing_s", "timings", "seconds", "timings_s", "gate_seconds", "pinch_repair_s"}


def _unclock(x):
    if isinstance(x, dict):
        return {k: _unclock(v) for k, v in x.items() if k not in CLOCK_KEYS}
    if isinstance(x, list):
        return [_unclock(v) for v in x]
    return x


def _signature(res, folder: Path) -> dict:
    """What a run offers: per design its name, record (clock reports masked) and the sha256 of its .lsp; the notes,
    the skipped records and the empty result's sentence."""
    designs = []
    for i, c in enumerate(res, 1):
        rec = json.loads(json.dumps(C.candidate_record(c), default=str))
        paths = C.save_candidate(c, folder / f"d{i}", overwrite=True)
        designs.append({"name": c.name, "record": _unclock(rec),
                        "lsp": hashlib.sha256(Path(paths["lsp"]).read_bytes()).hexdigest()})
    return {"designs": designs, "notes": list(res.notes), "why": res.why,
            "skipped": _unclock([dict(s) for s in res.skipped])}


def _run(preset: str, **kw):
    return C.optimize(load_mesh(TEE), _profile(preset), intent="preserve", target_height_mm=H_MM, max_width_mm=8.0,
                      **kw)


class _ScaledClocks:
    """time.process_time / perf_counter / monotonic / time running ``factor`` × as fast as the real ones."""

    NAMES = ("process_time", "perf_counter", "monotonic", "time")

    def __init__(self, monkeypatch, factor: float) -> None:
        for n in self.NAMES:
            real = getattr(time, n)
            t0 = real()
            monkeypatch.setattr(time, n, (lambda r=real, a=t0: a + (r() - a) * factor))


# --------------------------------------------------------------------------------------------- the meter
def test_meter_counts_only_inside_a_run_and_only_on_its_thread():
    W.count("contours_classified", 5)                  # outside a run: nothing
    assert W.units() == 0.0 and W.budget() == "time"
    with W.metering("work") as r:
        W.count("contours_classified", 3)
        seen = []
        t = threading.Thread(target=lambda: (W.count("contours_classified", 100), seen.append(W.units())))
        t.start()
        t.join()
        assert seen == [0.0]                           # another thread counts into no run
        with W.paused():
            W.count("contours_classified", 50)         # a paused block does not count
        assert r.parts["contours_classified"] == 3
        assert W.units() == pytest.approx(3 * W.WORK_WEIGHTS["contours_classified"])
        assert W.clock(time.process_time) is W.work_seconds and W.by_work()
    with W.metering("time"):
        assert W.clock(time.process_time) is time.process_time and not W.by_work()
    with pytest.raises(ValueError):
        with W.metering("cpu"):
            pass


def test_the_constants_are_registered():
    from ajslice.assumptions import find
    for name in ("WORK_UNITS_PER_S", "WORK_WEIGHTS"):
        a = find(name)
        assert a is not None and a.module == "ajslice.workmeter" and "[ASSUMED" in a.source


# --------------------------------------------------------------------------------------------- the switch
@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_work_budget_gives_the_same_designs_whatever_the_clock(preset, monkeypatch, tmp_path):
    """budget="work": with a chain budget that binds (a quarter of the largest chain's work, its STL gate included),
    the clocks made 10 × faster and 10 × slower give byte-identical designs, notes and skipped records."""
    free = _run(preset, budget="work")
    steps = [e for e in free.work["steps"] if e["step"].startswith("chain")]
    biggest = max(e["units"] for e in steps)
    assert biggest > 0
    cap_s = 0.25 * biggest / W.WORK_UNITS_PER_S
    base = _signature(_run(preset, budget="work", chain_budget_s=cap_s), tmp_path / "a")
    assert any(s.get("reason") == "time" and s.get("budget") == "work" for s in base["skipped"]), \
        "the work budget should bind in this run"
    for k, f in enumerate((10.0, 0.1)):
        with monkeypatch.context() as m:
            _ScaledClocks(m, f)
            got = _signature(_run(preset, budget="work", chain_budget_s=cap_s), tmp_path / f"b{k}")
        assert got == base, f"clock × {f} changed the designs under budget='work'"


@pytest.mark.slow
def test_work_budget_gives_the_same_designs_under_load(tmp_path):
    """budget="work": the same run while a second process keeps a CPU busy gives byte-identical designs."""
    free = _run("300", budget="work")
    cap_s = 0.25 * max(e["units"] for e in free.work["steps"] if e["step"].startswith("chain")) / W.WORK_UNITS_PER_S
    base = _signature(_run("300", budget="work", chain_budget_s=cap_s), tmp_path / "a")
    hog = subprocess.Popen([sys.executable, "-c", "import time\nt=time.time()\nwhile time.time()-t<120: pass"])
    try:
        got = _signature(_run("300", budget="work", chain_budget_s=cap_s), tmp_path / "b")
    finally:
        hog.kill()
        hog.wait()
    assert got == base


@pytest.mark.slow
def test_time_budget_does_follow_the_clock(monkeypatch, tmp_path):
    """The control: under the default budget="time" the same cap with a clock 1000 × faster stops every chain — the
    patched clocks do reach the budgets (so the work test above is no empty check)."""
    free = _run("300", budget="work")
    cap_s = 0.25 * max(e["units"] for e in free.work["steps"] if e["step"].startswith("chain")) / W.WORK_UNITS_PER_S
    with monkeypatch.context() as m:
        _ScaledClocks(m, 1000.0)
        fast = _run("300", chain_budget_s=min(cap_s, 1.0))
    assert any(s.get("reason") == "time" and "budget" not in s for s in fast.skipped)


# --------------------------------------------------------------------------------------------- E3: exact counts
# 2026-12-02 (1.8 E3): the recalibrated meter (docs/v1.8/WORK_BUDGET_CALIBRATION.md) — its counts are exact: the same
# run gives the same counts twice, and a metered slice counts the same whatever `workers` it is handed.
def _counts(work: dict) -> dict:
    return {"units": work["units"], "parts": work["parts"],
            "steps": [{k: v for k, v in e.items() if k != "cpu_s"} for e in work["steps"]]}


@pytest.mark.parametrize("preset", PRESETS)
def test_work_counts_are_the_same_run_to_run(preset):
    """Two runs, each as a fresh process starts it (the CLI and the app's worker run one optimize per process): the
    caches a process keeps for the other intent (`_DIAG_CACHE`, `_KEEP_CACHE`) are emptied first."""
    def fresh():
        for c in (C._DIAG_CACHE, C._KEEP_CACHE, C._OUTCOMES, C._VIEWS0):
            c.clear()
        return _run(preset, budget="work")
    a = fresh()
    b = fresh()
    assert a.work["units"] > 0
    assert _counts(a.work) == _counts(b.work)
    for k in ("slice_input_vertices", "op_vertices", "contours_classified", "layers_sliced"):
        assert a.work["parts"].get(k, 0) > 0, k        # the weighted counts are reached in a run


@pytest.mark.parametrize("preset", PRESETS)
def test_a_metered_slice_counts_the_same_whatever_workers(preset):
    from ajslice.optimize.stack import stack_from_mesh
    from ajslice.pipeline import slice_sections
    prof = _profile(preset)
    st = stack_from_mesh(load_mesh(TEE), prof, target_height_mm=H_MM, max_width_mm=8.0)
    got = []
    for w in (1, 2):
        with W.metering("work"):
            slice_sections(st, prof, workers=w)
            got.append((W.units(), W.parts()))
    assert got[0][0] > 0 and got[0] == got[1]


def test_budget_must_be_time_or_work():
    with pytest.raises(ValueError):
        C.optimize(None, _profile("300"), intent="preserve", budget="cpu")


# --------------------------------------------------------------------------------------------- the hand-over
@pytest.mark.parametrize("preset", PRESETS)
def test_each_design_is_handed_over_as_it_is_scored_and_a_finished_run_is_unchanged(preset, tmp_path):
    got = []
    res = _run(preset, on_design=lambda c, info: got.append((c.name, dict(info))))
    plain = _run(preset)
    assert _signature(res, tmp_path / "a") == _signature(plain, tmp_path / "b")
    assert got and [i["scored"] for _, i in got] == list(range(1, len(got) + 1))
    assert {c.name for c in res} <= {n for n, _ in got}            # every offered design was handed over first
    assert all(i["pass"] in (1, 2) and i["n_keep"] >= 1 for _, i in got)
    assert not res.stopped_early and res.failed_routes == []


@pytest.mark.parametrize("preset", PRESETS)
def test_a_cancelled_run_returns_the_designs_scored(preset):
    # 2026-11-30 (1.8, D1): new — before 1.8 a cancelled run raised Cancelled and returned nothing
    tok = CancelToken()
    res = _run(preset, cancel=tok, on_design=lambda c, i: tok.cancel())
    assert res.stopped_early and len(res) == 1
    assert res.notes == ["stopped early: 1 design scored, the ranking is not final"]
    assert res[0].metrics.fail_layers == 0 and res[0].result.plan.name.endswith("_opt1")


def test_a_run_cancelled_before_any_design_still_raises():
    tok = CancelToken()
    tok.cancel()
    with pytest.raises(Cancelled):
        _run("300", cancel=tok)


def test_stopped_early_from_the_designs_a_caller_received():
    """The app's worker sends each design pickled; `stopped_early_from` builds the same result from them."""
    from ajslice.optimize.worker import dumps_result, early_result
    blobs = []
    tok = CancelToken()

    def cb(c, info):
        blobs.append(dumps_result({"cand": c, "info": dict(info)}))
        if len(blobs) == 2:
            tok.cancel()
    res = _run("300", cancel=tok, on_design=cb)
    out = early_result(C.__name__, blobs, _profile("300"))
    assert [c.name for c in out["raw"]] == [c.name for c in res]
    assert out["raw"].stopped_early and out["fail_layers"] == [0] * len(res)
    assert all(c.mesh is not None for c in out["raw"])
    assert early_result(C.__name__, [], _profile("300")) is None


# --------------------------------------------------------------------------------------------- failed routes
@pytest.mark.parametrize("preset", PRESETS)
def test_a_route_that_raises_is_listed_and_counted(preset, monkeypatch, tmp_path):
    from ajslice.optimize import elements as EL
    plain = _run(preset)

    def boom(*a, **k):
        raise RuntimeError("SYNTH test: on purpose")
    monkeypatch.setattr(EL, "find_elements", boom)
    C._DIAG_CACHE.clear()
    res = _run(preset)
    C._DIAG_CACHE.clear()
    assert [r["route"] for r in res.failed_routes] == ["finding the design elements (holes, bores, rooms)"]
    assert res.failed_routes[0]["why"] == "RuntimeError: SYNTH test: on purpose"
    assert C.failed_routes_text(res.failed_routes).startswith("1 design route failed: finding the design elements")
    # 2026-12-02 (1.8 wave 3, E5 / E5b): D1 pinned "which designs are offered does not change" when finding the
    # elements raises — the run then went on with no element gate at all. E5 (be2278c) changed that on purpose: no
    # design is offered as keeping the model's holes, bores and rooms when the program could not find them (a defect
    # must not look like a pass). E5 listed each design as one more failed route and one more note, each repeating the
    # same long sentence (5 routes here); E5b says it once for the run, then names the designs. Now asserted: nothing
    # is offered (the plain run offers designs), the one failed route above, the run's sentence (`why`, the first
    # note, `elements_unchecked`) with the error quoted and the designs listed, one `defect` record per design.
    assert len(plain) > 0 and len(res) == 0
    head = ("The element check (holes, bores, rooms kept) could not be completed: finding the model's holes, bores and "
            "rooms failed with an error (RuntimeError: SYNTH test: on purpose). This is a defect of the program, not a "
            "finding about the model: no design could be checked for keeping them, so none is offered.")
    defects = [s["chain"] for s in res.skipped if s["reason"] == "defect"]
    listed = list(dict.fromkeys(defects))
    assert set(c.name for c in plain) <= set(listed), (listed, [c.name for c in plain])
    assert res.why == res.elements_unchecked == res.notes[0] == head + " Not offered for that reason: " \
        + ", ".join(listed) + "."
    assert res.suggestions == [] and "budget" not in res.why          # the reason is the defect, nothing else
    assert sum("could not be completed" in n for n in res.notes) == 1    # said once
    assert all(s["text"] == f"{s['chain']}: not offered — {C.ELEMENTS_UNCHECKED_DESIGN}"
               for s in res.skipped if s["reason"] == "defect")
    assert plain.elements_unchecked == "" and plain.failed_routes == []


# --------------------------------------------------------------------------------------------- the command line
def test_cli_budget_flag_and_scored_designs_written_then_replaced(tmp_path, capsys):
    from ajslice import cli
    out = tmp_path / "o"
    # 2026-12-01 (1.8, D1c): the as-scored write is now the switch --write-as-scored (off by default), given here
    rc = cli.main(["optimize", str(TEE), "--intent", "preserve", "--height", "110", "--preset", "300", "--crit", "40",
                   "--layer", "2", "--droplet", "30", "--budget", "work", "--write-as-scored", "--out", str(out)])
    err = capsys.readouterr().err
    assert rc == 0 and "scored design 1" in err and "scored_so_far" in err
    assert not (out / "scored_so_far").exists()                     # replaced by the ranked folders
    summ = json.loads((out / "optimize_summary.json").read_text(encoding="utf-8"))
    assert summ["candidates"] and "stopped_early" not in summ and "failed_routes" not in summ


def test_cli_early_writer_leaves_the_run_design_untouched(tmp_path):
    from ajslice import cli
    res = _run("300")
    c = res[0]
    name, header, meta = c.result.plan.name, list(c.result.plan.extra_header), dict(c.stack.meta)
    w = cli._EarlyWriter(tmp_path, overwrite=False)
    w(c, {"base": "SYNTH_tee"})
    assert (tmp_path / "scored_so_far").is_dir() and any((tmp_path / "scored_so_far").rglob("*.lsp"))
    assert c.result.plan.name == name and c.result.plan.extra_header == header and c.stack.meta == meta
    w.clear()
    assert not (tmp_path / "scored_so_far").exists()
