"""Test tiers, the tier runner and the opt-in result cache (`tiers.py`, `conftest.py`, `kit/suite.sh`, `cachekit.py`).

The three tiers are disjoint and hold every collected test; a cached slice equals a fresh one (the 1.6.0 baselines'
fingerprint: per-layer areas and entity counts, statuses, flags) on the synthetic fixtures; changing one line of
`slicer/support.py` gives every slice and optimizer run a new key and leaves results that do not depend on it valid.
SYNTHETIC fixtures only (fixtures/synthetic*, fixtures/optimizer/synthetic)."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import trimesh

from ajslice.model import ProcessProfile
from ajslice.tests import cachekit as K
from ajslice.tests import conftest as CF
from ajslice.tests import tiers

REPO = Path(__file__).resolve().parents[2]
BASELINE = REPO / "docs" / "qa" / "baselines" / "1.6.0" / "synthetic.json"


def _env(**extra):
    env = dict(os.environ, PYTHONPATH=str(REPO), QT_QPA_PLATFORM="offscreen")
    for k in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS"):              # the caller's options and plugins stay with the caller
        env.pop(k, None)
    env.update(extra)
    return env


# ------------------------------------------------------------------ the tiers
def _collect(*args, dump=None):
    env = _env(**({"AJSLICE_TIER_DUMP": str(dump)} if dump else {}))
    r = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--collect-only", *args],
                       cwd=REPO, env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode in (0, 5), r.stdout[-2000:] + r.stderr[-2000:]
    return {ln.strip() for ln in r.stdout.splitlines() if "::" in ln and not ln.startswith(("ERROR", "FAILED"))}


def test_the_three_tiers_are_disjoint_and_hold_every_collected_test(tmp_path):
    dump = tmp_path / "tiers.json"
    every = _collect(dump=dump)
    marks = json.loads(dump.read_text())
    assert set(marks) == every and len(every) > 0
    assert all(len(m) == 1 for m in marks.values()), [n for n, m in marks.items() if len(m) != 1][:5]
    sets = {t: _collect("-m", t) for t in tiers.TIERS}
    for a in tiers.TIERS:
        for b in tiers.TIERS:
            if a < b:
                assert not sets[a] & sets[b], (a, b, sorted(sets[a] & sets[b])[:5])
    assert set().union(*sets.values()) == every
    assert sum(len(s) for s in sets.values()) == len(every)
    for t, s in sets.items():                                   # the marker each test got is the one -m selects by
        assert all(marks[n] == [t] for n in s)
    print({t: len(s) for t, s in sets.items()}, "of", len(every), "(ours)")


@pytest.mark.tier0
def test_tier_of_reads_the_lists_then_the_patterns_and_defaults_to_tier1(monkeypatch):
    assert tiers.DEFAULT == "tier1" and set(tiers.TIERS) == {"tier0", "tier1", "nightly"}
    assert tiers.tier_of(tiers.TIER0[0]) == "tier0" and tiers.tier_of(tiers.NIGHTLY[0]) == "nightly"
    assert tiers.tier_of("ajslice/tests/test_nowhere.py::test_new") == "tier1"
    assert not set(tiers.TIER0) & set(tiers.NIGHTLY)
    monkeypatch.setattr(tiers, "PATTERNS", (("ajslice/tests/test_nowhere.py::*", "nightly"),))
    assert tiers.tier_of("ajslice/tests/test_nowhere.py::test_new[a-b]") == "nightly"
    assert tiers.tier_of(tiers.TIER0[0]) == "tier0"                # an exact entry before a pattern


class _Mark:
    def __init__(self, name):
        self.name = name


class _Item:
    def __init__(self, path, nodeid, marks=()):
        self.path, self.nodeid, self.marks = path, nodeid, [_Mark(m) for m in marks]

    def iter_markers(self):
        return iter(self.marks)

    def add_marker(self, m):
        self.marks.append(_Mark(m.name))


@pytest.mark.tier0
def test_an_explicit_marker_wins_and_every_item_gets_exactly_one_tier(tmp_path, monkeypatch):
    here = Path(CF.__file__).resolve().parent
    fast_id = tiers.TIER0[0]
    f, name = fast_id.split("::", 1)
    p = here / f.split("ajslice/tests/", 1)[1]
    items = [_Item(p, f"{f}::{name}"),                                      # listed: tier0
             _Item(p, f"{f}::{name}", marks=("nightly",)),                  # explicit marker wins
             _Item(here / "test_v17_t1.py", "ajslice/tests/test_v17_t1.py::test_unlisted"),   # unlisted: tier1
             _Item(p, f"some/other/root/{f}::{name}")]                       # another rootdir: same key
    dump = tmp_path / "d.json"
    monkeypatch.setenv("AJSLICE_TIER_DUMP", str(dump))
    CF.pytest_collection_modifyitems(None, items)
    got = [[m.name for m in it.marks if m.name in tiers.TIERS] for it in items]
    assert got == [["tier0"], ["nightly"], ["tier1"], ["tier0"]]
    assert CF.tier_key(items[3]) == fast_id
    assert json.loads(dump.read_text())


# ------------------------------------------------------------------ the runner
_FAKE = {
    "test_pass.py": """
        import pytest
        @pytest.mark.tier1
        def test_ok():
            assert True
        @pytest.mark.tier0
        def test_fast():
            assert True
    """,
    "test_fail.py": """
        import pytest
        @pytest.mark.tier1
        def test_no():
            assert 1 == 2
    """,
    "test_only_fast.py": """
        import pytest
        @pytest.mark.tier0
        def test_fast_only():
            assert True
    """,
    "test_crash_at_exit.py": """
        import atexit, os, sys, pytest
        def _die():
            sys.stdout.flush()
            os.abort()
        atexit.register(_die)
        @pytest.mark.tier1
        def test_ok_then_the_process_dies():
            assert True
    """,
}


def _fake_tree(root: Path) -> Path:
    t = root / "tree"
    (t / "ajslice" / "tests").mkdir(parents=True)
    (t / "pytest.ini").write_text("[pytest]\naddopts = -q\nmarkers =\n    tier0: x\n    tier1: x\n    nightly: x\n")
    for name, src in _FAKE.items():
        (t / "ajslice" / "tests" / name).write_text(textwrap.dedent(src))
    return t


def _results(out: Path) -> dict:
    rows = {}
    for ln in (out / "results.txt").read_text().splitlines():
        f, rest = ln.split(" ", 1)
        rows[f] = dict(kv.split("=", 1) for kv in rest.split(" | ")[0].split() if "=" in kv)
    return rows


def test_the_runner_reads_the_summary_line_and_names_each_state(tmp_path):
    tree = _fake_tree(tmp_path)
    env = _env(PYTHON=sys.executable, LOCKDIR=str(tmp_path / "locks"), HEAVY="", WORKERS="2")
    suite = str(REPO / "kit" / "suite.sh")
    r = subprocess.run(["bash", suite, "middle", str(tree), str(tmp_path / "mid")], env=env, capture_output=True,
                       text=True, timeout=600)
    rows = _results(tmp_path / "mid")
    assert r.returncode == 1, r.stdout + r.stderr                       # a FAIL is in it
    assert set(rows) == {"ajslice/tests/test_pass.py", "ajslice/tests/test_fail.py",
                         "ajslice/tests/test_crash_at_exit.py"}          # the file with no tier1 test is not run
    assert rows["ajslice/tests/test_pass.py"]["state"] == "PASS"
    assert rows["ajslice/tests/test_pass.py"]["passed"] == "1"
    assert rows["ajslice/tests/test_fail.py"]["state"] == "FAIL" and rows["ajslice/tests/test_fail.py"]["failed"] == "1"
    crash = rows["ajslice/tests/test_crash_at_exit.py"]
    assert crash["state"] == "CRASH_AT_EXIT" and crash["passed"] == "1" and crash["failed"] == "0"
    assert int(crash["rc"]) > 128
    # resumable: a second run records nothing twice
    subprocess.run(["bash", suite, "middle", str(tree), str(tmp_path / "mid")], env=env, capture_output=True,
                   timeout=600)
    assert len((tmp_path / "mid" / "results.txt").read_text().splitlines()) == 3
    # fast: one process, -m tier0
    r = subprocess.run(["bash", suite, "fast", str(tree), str(tmp_path / "fast")], env=env, capture_output=True,
                       text=True, timeout=600)
    row = _results(tmp_path / "fast")["ALL_tier0"]
    assert row["passed"] == "2" and row["failed"] == "0"
    assert row["state"] == "CRASH_AT_EXIT" and r.returncode == 3       # the crash file is imported in that process
    # a file whose tests are all deselected exits 5: EMPTY, not a failure (1.6.0's form with MARK)
    r = subprocess.run(["bash", suite, str(tree), str(tmp_path / "legacy"), "/dev/null"],
                       env=dict(env, MARK="-m nightly"), capture_output=True, text=True, timeout=600)
    rows = _results(tmp_path / "legacy")
    assert len(rows) == 4 and r.returncode == 3, r.stdout + r.stderr
    assert {f: v["state"] for f, v in rows.items() if "crash" not in f} == {
        "ajslice/tests/test_pass.py": "EMPTY", "ajslice/tests/test_fail.py": "EMPTY",
        "ajslice/tests/test_only_fast.py": "EMPTY"}
    assert rows["ajslice/tests/test_crash_at_exit.py"]["state"] == "CRASH_AT_EXIT"   # dies after "deselected"


# ------------------------------------------------------------------ the runner: blind QA's findings (R-1 … R-6, O-1)
SUITE = str(REPO / "kit" / "suite.sh")
_INI = "[pytest]\naddopts = -q\nmarkers =\n    tier0: x\n    tier1: x\n    nightly: x\n"
_SLOW = """
    import os, pathlib, time, pytest
    @pytest.mark.tier1
    def test_slow():
        d = pathlib.Path(os.environ["T1B_CTL"])
        (d / f"started_{os.getpid()}").write_text("")
        time.sleep(float((d / "sleep").read_text()))
"""
_OK = """
    import pytest
    @pytest.mark.tier1
    def test_ok():
        assert True
"""
_MIXED = """
    import pytest
    @pytest.mark.tier1
    def test_ok():
        assert True
    @pytest.mark.tier1
    def test_no():
        assert 1 == 2
    @pytest.mark.tier1
    @pytest.mark.xfail(reason="known")
    def test_xfails():
        assert 1 == 2
    @pytest.mark.tier1
    @pytest.mark.xfail(reason="known")
    def test_xpasses():
        assert True
    @pytest.mark.tier1
    def test_skips():
        pytest.skip("not here")
    class TestK:
        @pytest.mark.tier1
        @pytest.mark.parametrize("v", [0.5, 2])
        def test_in_a_class(self, v):
            assert v
"""
_PLUG = """
    import os, pathlib
    def pytest_configure(config):
        pathlib.Path(os.environ["T1B_CTL"], f"plugin_{os.getpid()}").write_text("")
"""
_LOCKS = """#!/bin/bash
# a stand-in for the machine's lock helper: two slots, fd 9 held on the lock, the command run as a child
L=%s
while true; do
  for k in heavy.lock heavy2.lock; do
    exec 9>>"$L/$k"
    if flock -n 9; then nice -n 10 "$@"; exit $?; fi
    exec 9>&-
  done
  sleep 0.2
done
"""


def _tree(root: Path, files: dict) -> Path:
    t = root / "tree"
    (t / "ajslice" / "tests").mkdir(parents=True)
    (t / "pytest.ini").write_text(_INI)
    for name, src in files.items():
        (t / "ajslice" / "tests" / name).write_text(textwrap.dedent(src))
    return t


def _heavy_script(root: Path) -> str:
    (root / "slots").mkdir(exist_ok=True)
    h = root / "heavy"
    h.write_text(_LOCKS % (root / "slots"))
    h.chmod(0o755)
    return str(h)


def _ours(ctl: Path) -> list:
    """Live (not zombie) processes started for this test: they carry T1B_CTL=<ctl> in their environment."""
    tag, pids = f"T1B_CTL={ctl}".encode(), []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if tag in (p / "environ").read_bytes().split(b"\0") and (p / "stat").read_text().split(") ")[1][0] != "Z":
                pids.append(int(p.name))
        except OSError:
            continue
    return pids


def _slots_free(root: Path) -> bool:
    import fcntl
    for k in ("heavy.lock", "heavy2.lock"):
        with open(root / "slots" / k, "a") as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return False
            fcntl.flock(fh, fcntl.LOCK_UN)
    return True


def _wait_for(cond, seconds):
    import time
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.3)
    return cond()


@pytest.mark.parametrize("sig, own_heavy", [("SIGKILL", True), ("SIGINT", False)])
def test_r2_a_killed_runner_leaves_nothing_running_and_a_resume_runs_the_file_once(tmp_path, sig, own_heavy):
    import signal
    ctl = tmp_path / "ctl"
    ctl.mkdir()
    (ctl / "sleep").write_text("300")
    tree = _tree(tmp_path, {"test_slow.py": _SLOW, "test_ok.py": _OK})
    env = _env(PYTHON=sys.executable, LOCKDIR=str(tmp_path / "slots"), WORKERS="1", T1B_CTL=str(ctl),
               TIMINGS=str(tmp_path / "none.json"),
               HEAVY=_heavy_script(tmp_path) if own_heavy else "")
    (tmp_path / "slots").mkdir(exist_ok=True)
    out = tmp_path / "out"
    cmd = ["bash", SUITE, "middle", str(tree), str(out)]
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        assert _wait_for(lambda: any(ctl.glob("started_*")), 120), "the slow test never started"
        os.killpg(p.pid, getattr(signal, sig))
        p.wait(timeout=60)
        gone = _wait_for(lambda: not _ours(ctl), 30)
        assert gone, f"still running after the runner was killed ({sig}): {_ours(ctl)}"
        assert _slots_free(tmp_path), "a slot is still held"
        assert not (out / "results.txt").read_text().count("test_slow.py")      # a killed run is not recorded
        # resume: the cut file is run again, once, and its log holds one run
        (ctl / "sleep").write_text("0")
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        rows = _results(out)
        assert r.returncode == 0, r.stdout + r.stderr
        assert rows["ajslice/tests/test_slow.py"]["state"] == "PASS" and len(rows) == 2
        assert len(list(ctl.glob("started_*"))) == 2                            # the killed run and the resumed one
        log = (out / "logs" / "ajslice_tests_test_slow.py.txt").read_text()
        assert log.count("1 passed in ") == 1
    finally:
        for pid in _ours(ctl):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


def test_r2_a_resume_stops_a_run_of_the_same_file_still_alive_from_an_earlier_runner(tmp_path):
    import signal
    ctl = tmp_path / "ctl"
    ctl.mkdir()
    (ctl / "sleep").write_text("300")
    tree = _tree(tmp_path, {"test_slow.py": _SLOW, "test_ok.py": _OK})
    env = _env(PYTHON=sys.executable, LOCKDIR=str(tmp_path / "slots"), HEAVY="", WORKERS="2", T1B_CTL=str(ctl),
               TIMINGS=str(tmp_path / "none.json"))
    out = tmp_path / "out"
    (out / "running").mkdir(parents=True)
    # an earlier run of test_slow.py whose runner is gone (its watchdog too): alive, in its own process group
    orphan = subprocess.Popen([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-m", "tier1",
                               "ajslice/tests/test_slow.py"], cwd=tree, env=env, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        assert _wait_for(lambda: any(ctl.glob("started_*")), 120)
        dead = subprocess.Popen(["true"])
        dead.wait()
        (out / "running" / "ajslice_tests_test_slow.py").write_text(
            f"{orphan.pid} {orphan.pid} {dead.pid} {dead.pid} 0\n")
        (ctl / "sleep").write_text("0")
        r = subprocess.run(["bash", SUITE, "middle", str(tree), str(out)], env=env, capture_output=True, text=True,
                           timeout=600)
        assert orphan.poll() is not None, "the earlier run was left running beside the new one"
        rows = _results(out)
        assert r.returncode == 0, r.stdout + r.stderr
        assert rows["ajslice/tests/test_slow.py"]["state"] == "PASS"
        assert len(list(ctl.glob("started_*"))) == 2
        assert "STOPPED" in (out / "progress.txt").read_text()
    finally:
        if orphan.poll() is None:
            os.killpg(orphan.pid, signal.SIGKILL)
            orphan.wait()


@pytest.fixture(scope="module")
def mixed_run(tmp_path_factory):
    """`middle` on three stand-in files with a plugin outside the tree, given only through PYTEST_ARGS."""
    root = tmp_path_factory.mktemp("mixed")
    ctl = root / "ctl"
    ctl.mkdir()
    plug = root / "plug"
    plug.mkdir()
    (plug / "t1b_plug.py").write_text(textwrap.dedent(_PLUG))
    tree = _tree(root, {"test_ok.py": _OK, "test_mixed.py": _MIXED})
    env = _env(PYTHON=sys.executable, LOCKDIR=str(root / "slots"), HEAVY="", WORKERS="2", T1B_CTL=str(ctl),
               PYTHONPATH=str(plug), PYTEST_ARGS="-p t1b_plug", TIMINGS=str(root / "none.json"))
    r = subprocess.run(["bash", SUITE, "middle", str(tree), str(root / "out")], env=env, capture_output=True,
                       text=True, timeout=600)
    return r, root / "out", ctl


def _tsv(path: Path) -> dict:
    return {a: (b, float(c)) for a, b, c in (ln.split("\t") for ln in path.read_text().splitlines())}


def test_r1_each_tests_outcome_and_seconds_per_file_and_pytest_args_pass_through(mixed_run):
    r, out, ctl = mixed_run
    assert r.returncode == 1, r.stdout + r.stderr                               # test_no fails
    assert len(list(ctl.glob("plugin_*"))) == 3                                 # collect + two files: -p reached each
    ok = _tsv(out / "outcomes" / "ajslice_tests_test_ok.py.tsv")
    assert {k: v[0] for k, v in ok.items()} == {"ajslice/tests/test_ok.py::test_ok": "passed"}
    got = _tsv(out / "outcomes" / "ajslice_tests_test_mixed.py.tsv")
    m = "ajslice/tests/test_mixed.py::"
    assert {k: v[0] for k, v in got.items()} == {
        m + "test_ok": "passed", m + "test_no": "failed", m + "test_xfails": "xfailed", m + "test_xpasses": "xpassed",
        m + "test_skips": "skipped", m + "TestK::test_in_a_class[0.5]": "passed", m + "TestK::test_in_a_class[2]": "passed"}
    assert all(s >= 0 for _, s in got.values())
    assert (out / "outcomes" / "ajslice_tests_test_mixed.py.xml").is_file()


def test_r1_outcomes_off_by_one_switch(tmp_path):
    tree = _tree(tmp_path, {"test_ok.py": _OK.replace("tier1", "tier0")})
    env = _env(PYTHON=sys.executable, LOCKDIR=str(tmp_path / "slots"), HEAVY="", OUTCOMES="0")
    r = subprocess.run(["bash", SUITE, "fast", str(tree), str(tmp_path / "f0")], env=env, capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0 and _results(tmp_path / "f0")["ALL_tier0"]["passed"] == "1", r.stdout + r.stderr
    assert not list((tmp_path / "f0").glob("outcomes/*"))
    r = subprocess.run(["bash", SUITE, "fast", str(tree), str(tmp_path / "f1")], env=dict(env, OUTCOMES="1"),
                       capture_output=True, text=True, timeout=600)
    assert _tsv(tmp_path / "f1" / "outcomes" / "ALL_tier0.tsv").keys() == {"ajslice/tests/test_ok.py::test_ok"}


def test_r3_xfailed_and_xpassed_are_counted_and_the_summary_adds_up(mixed_run):
    r, out, _ = mixed_run
    row = _results(out)["ajslice/tests/test_mixed.py"]
    assert (row["passed"], row["failed"], row["skipped"], row["xfailed"], row["xpassed"]) == ("3", "1", "1", "1", "1")
    s = (out / "summary.txt").read_text()
    for k, v in dict(passed=4, failed=1, errors=0, skipped=1, xfailed=1, xpassed=1, total=8).items():
        assert f" {k}={v}" in s, s
    n = sum(len(f.read_text().splitlines()) for f in (out / "outcomes").glob("*.tsv"))
    assert n == 8                                                               # every test run is in one column


def test_r4_a_file_skipped_at_module_level_is_skipped_not_empty(tmp_path):
    tree = _tree(tmp_path, {"test_ok.py": _OK, "test_modskip.py": """
        import pytest
        pytest.skip("needs something not here", allow_module_level=True)
        def test_never():
            assert False
    """})
    env = _env(PYTHON=sys.executable, LOCKDIR=str(tmp_path / "slots"), HEAVY="", TIMINGS=str(tmp_path / "none.json"))
    r = subprocess.run(["bash", SUITE, "nightly", str(tree), str(tmp_path / "n")], env=env, capture_output=True,
                       text=True, timeout=600)
    rows = _results(tmp_path / "n")
    assert rows["ajslice/tests/test_modskip.py"]["state"] == "SKIPPED" and r.returncode == 0, r.stdout + r.stderr
    assert rows["ajslice/tests/test_ok.py"]["state"] == "PASS"
    r = subprocess.run(["bash", SUITE, str(tree), str(tmp_path / "legacy"), "/dev/null"],
                       env=dict(env, MARK="-m nightly"), capture_output=True, text=True, timeout=600)
    assert _results(tmp_path / "legacy")["ajslice/tests/test_ok.py"]["state"] == "EMPTY"   # deselected: still EMPTY
    assert r.returncode == 0


def test_r5_a_files_seconds_are_pytests_own_and_the_wait_for_a_slot_is_recorded_apart(tmp_path):
    import fcntl
    import time
    tree = _tree(tmp_path, {"test_ok.py": _OK})
    env = _env(PYTHON=sys.executable, HEAVY=_heavy_script(tmp_path), WORKERS="1",
               TIMINGS=str(tmp_path / "none.json"))
    held = [open(tmp_path / "slots" / k, "a") for k in ("heavy.lock", "heavy2.lock")]
    for fh in held:
        fcntl.flock(fh, fcntl.LOCK_EX)
    p = subprocess.Popen(["bash", SUITE, "nightly", str(tree), str(tmp_path / "n")], env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(4)                                                               # both slots busy for 4 s
    for fh in held:
        fh.close()
    assert p.wait(timeout=600) == 0
    line = (tmp_path / "n" / "results.txt").read_text().splitlines()[0]
    row = _results(tmp_path / "n")["ajslice/tests/test_ok.py"]
    own = line.split(" | ")[1].split(" in ")[1].split("s")[0]                  # pytest's own "in X s"
    assert f" {own}s wait=" in line, line
    assert int(row["wait"].rstrip("s")) >= 3, line                             # the 4 s queue is the wait, not Ns
    assert "slot wait" in (tmp_path / "n" / "summary.txt").read_text()


def test_r6_middle_and_nightly_run_the_longest_file_first_and_an_untimed_file_counts_as_long(tmp_path):
    tree = _tree(tmp_path, {f"test_{c}.py": _OK for c in "abcn"})
    tim = tmp_path / "t.json"
    tim.write_text(json.dumps({"files": [{"file": "ajslice/tests/test_a.py", "wall_s": 1},
                                         {"file": "ajslice/tests/test_b.py", "wall_s": 50},
                                         {"file": "ajslice/tests/test_c.py", "wall_s": 10}]}))
    env = _env(PYTHON=sys.executable, LOCKDIR=str(tmp_path / "slots"), HEAVY="", TIMINGS=str(tim))
    pri = tmp_path / "pri.txt"
    pri.write_text("ajslice/tests/test_a.py\n")
    t = "ajslice/tests/test_"
    for mode, args, want in (("nightly", [], ["n", "b", "c", "a"]), ("middle", [], ["n", "b", "c", "a"]),
                             ("nightly", [str(pri)], ["a", "n", "b", "c"])):
        o = tmp_path / f"{mode}{len(args)}"
        r = subprocess.run(["bash", SUITE, mode, str(tree), str(o), *args], env=env, capture_output=True, text=True,
                           timeout=600)
        assert r.returncode == 0, r.stdout + r.stderr
        assert (o / "files.txt").read_text().split() == [f"{t}{c}.py" for c in want], mode
    r = subprocess.run(["bash", SUITE, str(tree), str(tmp_path / "legacy")], env=env, capture_output=True, text=True,
                       timeout=600)                                             # 1.6.0's form: its own order
    assert (tmp_path / "legacy" / "files_legacy.txt").read_text().split() == [f"{t}{c}.py" for c in "abcn"]


# (2026-11-15): the collect step of `middle` is judged by what it collected
_DIES_AFTER_COLLECT = """
    import atexit, os, signal, sys
    if "--collect-only" in sys.argv:          # the collect step only: the process dies after pytest has finished
        atexit.register(lambda: os.kill(os.getpid(), signal.SIGSEGV))
"""


@pytest.mark.parametrize("addopts", ["", "-v", "-q"])
def test_r7_a_crash_at_exit_after_the_collect_step_is_not_a_failed_collection(tmp_path, addopts):
    tree = _tree(tmp_path, {"test_ok.py": _OK, "conftest.py": _DIES_AFTER_COLLECT})
    (tree / "pytest.ini").write_text(_INI.replace("addopts = -q\n", f"addopts = {addopts}\n" if addopts else ""))
    env = _env(PYTHON=sys.executable, LOCKDIR=str(tmp_path / "slots"), HEAVY="", TIMINGS=str(tmp_path / "none.json"))
    r = subprocess.run(["bash", SUITE, "middle", str(tree), str(tmp_path / "m")], env=env, capture_output=True,
                       text=True, timeout=600)
    assert "collection failed" not in r.stdout + r.stderr and r.returncode == 0, r.stdout + r.stderr
    assert _results(tmp_path / "m")["ajslice/tests/test_ok.py"]["state"] == "PASS"
    assert "rc=139 after it collected" in (tmp_path / "m" / "progress.txt").read_text()
    assert "cannot access" not in r.stderr, r.stderr                         # R-a: a tree with no blind/ is quiet


def test_r7_a_collect_step_that_collected_nothing_still_stops_middle(tmp_path):
    tree = _tree(tmp_path, {"test_ok.py": _OK, "conftest.py": "raise RuntimeError('a broken conftest')\n"})
    (tree / "pytest.ini").write_text(_INI.replace("addopts = -q\n", ""))
    env = _env(PYTHON=sys.executable, LOCKDIR=str(tmp_path / "slots"), HEAVY="", TIMINGS=str(tmp_path / "none.json"))
    r = subprocess.run(["bash", SUITE, "middle", str(tree), str(tmp_path / "m")], env=env, capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 1 and "collection failed" in r.stdout, r.stdout + r.stderr
    assert not (tmp_path / "m" / "results.txt").read_text().strip()


def test_o1_the_child_pytest_does_not_take_the_callers_addopts_or_plugins(monkeypatch):
    monkeypatch.setenv("PYTEST_ADDOPTS", "-p not_on_the_childs_path")
    monkeypatch.setenv("PYTEST_PLUGINS", "not_on_the_childs_path")
    env = _env(X="1")
    assert "PYTEST_ADDOPTS" not in env and "PYTEST_PLUGINS" not in env and env["X"] == "1"


def test_o1_qa_command_the_two_tests_pass_under_a_callers_plugin(tmp_path):
    plug = tmp_path / "plug"
    plug.mkdir()
    (plug / "t1b_o1plug.py").write_text("def pytest_configure(config):\n    pass\n")
    env = dict(os.environ, PYTHONPATH=f"{REPO}:{plug}", PYTEST_ADDOPTS="-p t1b_o1plug", QT_QPA_PLATFORM="offscreen")
    r = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "ajslice/tests/test_v17_t1.py",
                        "-k", "disjoint or names_each_state"], cwd=REPO, env=env, capture_output=True, text=True,
                       timeout=1800)
    assert r.returncode == 0 and "2 passed" in r.stdout.splitlines()[-1], r.stdout[-3000:] + r.stderr[-2000:]


# ------------------------------------------------------------------ the cache
P300 = dict(arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


def _profile(preset: str) -> ProcessProfile:
    return ProcessProfile.from_nozzle(300, **P300) if preset == "300" else ProcessProfile.from_nozzle(preset)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    d = tmp_path / "cache"
    monkeypatch.setenv("AJSLICE_TEST_CACHE", str(d))
    K.STATS.clear()
    return d


@pytest.mark.tier0
def test_off_computes_fresh_and_stores_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("AJSLICE_TEST_CACHE", "off")
    K.STATS.clear()
    m = trimesh.creation.box(extents=[0.2, 0.2, 0.02])
    a = K.cached_slice(m, _profile("300"), workers=1)
    b = K.cached_slice(m, _profile("300"), workers=1)
    assert K.STATS == {"slice:fresh": 2} and a is not b
    assert K.fingerprint(a) == K.fingerprint(b)
    assert K.cache_dir() is None


@pytest.mark.tier0
def test_a_cache_inside_the_repository_is_refused(monkeypatch):
    monkeypatch.setenv("AJSLICE_TEST_CACHE", str(REPO / "cache_here"))
    with pytest.raises(ValueError, match="inside the repository"):
        K.cache_dir()


@pytest.mark.tier0
def test_progress_and_cancel_are_not_cached(cache):
    m = trimesh.creation.box(extents=[0.2, 0.2, 0.02])
    for kw in ({"progress": print}, {"cancel": None}):
        with pytest.raises(TypeError, match="cannot be cached"):
            K.cached_slice(m, _profile("300"), **kw)
    assert not cache.exists()


@pytest.mark.tier0
def test_the_pipeline_is_never_patched(cache):
    from ajslice import pipeline
    from ajslice.optimize import candidates
    before = {n: getattr(pipeline, n) for n in ("slice_stl", "slice_mesh_obj", "slice_sections")}
    K.cached_slice(trimesh.creation.box(extents=[0.2, 0.2, 0.02]), _profile("300"), workers=1)
    for n, f in before.items():
        assert getattr(pipeline, n) is f and f.__module__ == "ajslice.pipeline" and not hasattr(f, "__wrapped__")
    assert candidates.optimize.__module__ == "ajslice.optimize.candidates"


@pytest.mark.tier0
def test_a_hit_is_read_from_disk_and_the_key_follows_every_argument(cache, tmp_path):
    m = trimesh.creation.box(extents=[0.2, 0.2, 0.02])
    a = K.cached_slice(m, _profile("300"), workers=1)
    b = K.cached_slice(m, _profile("300"), workers=1)
    assert K.STATS == {"slice:miss": 1, "slice:hit": 1} and a is not b
    assert K.fingerprint(a) == K.fingerprint(b)
    K.cached_slice(m, _profile("300-LFP"), workers=1)                      # another profile
    K.cached_slice(m, _profile("300"), workers=1, thin="drop")             # another option
    m2 = m.copy()
    m2.apply_scale([1.0, 1.0, 1.5])
    K.cached_slice(m2, _profile("300"), workers=1)                         # another mesh
    stl = tmp_path / "box.stl"
    m.export(str(stl))
    K.cached_slice(stl, _profile("300"), workers=1)                        # a path: slice_stl
    K.cached_slice(str(stl), _profile("300"), workers=1)
    assert K.STATS == {"slice:miss": 5, "slice:hit": 2}
    assert len(list(cache.rglob("*.pkl"))) == 5 and len(list(cache.rglob("*.json"))) == 5


def _copy_sources(dst: Path) -> Path:
    for rel in set(K.source_files("optimize")) | {"gui/__init__.py"}:
        q = dst / rel
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(K.PKG / rel, q)
    return dst


def test_one_changed_line_of_support_py_gives_slices_and_runs_new_keys_and_nothing_else(tmp_path):
    root = _copy_sources(tmp_path / "ajslice")
    m = trimesh.creation.box(extents=[0.2, 0.2, 0.02])
    prof = _profile("300")

    def keys():
        return (K.key("slice", "slice_mesh_obj", m, prof, {"workers": 1}, root=root)[0],
                K.key("optimize", "optimize", m, prof, {"intent": "preserve"}, root=root)[0])
    s0, o0 = keys()
    assert (s0, o0) == keys()                                              # stable
    assert "slicer/support.py" in K.source_files("slice", root)
    assert set(K.source_files("slice", root)) <= set(K.source_files("optimize", root))
    for rel in ("pipeline.py", "model.py", "config/nozzles.json"):
        assert rel in K.source_files("slice", root)
    assert any(r.startswith("rules/") for r in K.source_files("slice", root))
    assert not any(r.startswith("optimize/") and r != "optimize/stack.py" for r in K.source_files("slice", root))

    sup = root / "slicer" / "support.py"
    sup.write_text(sup.read_text() + "\n# one changed line\n")
    s1, o1 = keys()
    assert s1 != s0 and o1 != o0                       # every slice and every optimizer run is computed again
    met = root / "optimize" / "metrics.py"
    met.write_text(met.read_text() + "\n# one changed line\n")
    s2, o2 = keys()
    assert s2 == s1 and o2 != o1                       # a slice does not depend on the optimizer's scoring
    gui = root / "gui" / "__init__.py"
    gui.write_text(gui.read_text() + "\n# one changed line\n")
    assert keys() == (s2, o2)                          # nothing depends on the app


def test_an_optimizer_run_comes_back_whole(cache):
    mesh = trimesh.load(str(REPO / "fixtures" / "optimizer" / "synthetic" / "SYNTH_mushroom.stl"))
    kw = dict(intent="preserve", target_height_mm=0.1, operators=("widen_below",), max_candidates=1)
    a = K.cached_optimize(mesh, _profile("300"), **kw)
    b = K.cached_optimize(mesh, _profile("300"), **kw)
    assert K.STATS == {"optimize:miss": 1, "optimize:hit": 1} and a is not b
    assert type(b) is type(a) and len(b) == len(a)
    for k in ("notes", "why", "outcome", "suggestions", "original"):
        assert getattr(b, k) == getattr(a, k), k
    for ca, cb in zip(a, b):
        assert cb.name == ca.name and cb.intent == ca.intent
        assert K.fingerprint(cb.result) == K.fingerprint(ca.result)


# ------------------------------------------------------------------ cached = fresh on the synthetic fixtures
def _records():
    out = []
    for key, v in json.loads(BASELINE.read_text())["models"].items():
        h = v["height_um"]
        stem = key.split("/", 1)[1][: -len("_" + str(h))]
        for preset in v["slice"]:
            out.append(pytest.param(v["folder"] + "/" + stem + ".stl", h, preset, id=f"{key}@{preset}"))
    return out


RECORDS = _records()
#: a few cheap fixtures, one or more per folder and preset, for the middle tier; the nightly test runs them all
SUBSET = ("prim/SYNTH_strut_cross_lean75_h100_native@300-NMC", "prim/SYNTH_tiny_cyl_d6_h40_native@300",
          "v160/SYNTH_v160_nail30_60_native@300-LFP", "v160/SYNTH_v160_tee_native@300",
          "opt/SYNTH_twin_holes_native@300", "opt/SYNTH_block_hole_native@300-NMC")


def _cached_equals_fresh(tmp_path, monkeypatch, model, height, preset):
    monkeypatch.setenv("AJSLICE_TEST_CACHE", str(tmp_path / "cache"))
    K.STATS.clear()
    kw = {"workers": 1}
    if height != "native":
        kw["target_height_mm"] = float(height) / 1000.0
    path = REPO / model
    try:
        fresh = K.cached_slice(path, _profile(preset), **kw)              # a miss: computed now, then stored
    except (ValueError, SystemExit) as e:                                 # the slicer's own refusal: nothing stored
        with pytest.raises(type(e)):
            K.cached_slice(path, _profile(preset), **kw)
        assert not list((tmp_path / "cache").rglob("*.pkl"))
        return
    hit = K.cached_slice(path, _profile(preset), **kw)
    assert K.STATS == {"slice:miss": 1, "slice:hit": 1}
    a, b = K.fingerprint(fresh), K.fingerprint(hit)
    assert a == b
    assert hit.summary() == fresh.summary()


@pytest.mark.parametrize("model,height,preset", [p for p in RECORDS if p.id in SUBSET])
def test_a_cached_slice_has_the_fresh_fingerprint(tmp_path, monkeypatch, model, height, preset):
    assert len([p for p in RECORDS if p.id in SUBSET]) == len(SUBSET)
    _cached_equals_fresh(tmp_path, monkeypatch, model, height, preset)


@pytest.mark.nightly
@pytest.mark.parametrize("model,height,preset", RECORDS)
def test_a_cached_slice_has_the_fresh_fingerprint_on_every_synthetic_fixture(tmp_path, monkeypatch, model, height,
                                                                             preset):
    _cached_equals_fresh(tmp_path, monkeypatch, model, height, preset)
