"""work-package probe (scratch only, measurement): per test, seconds, outcome, processes started, and whether it tried to
build a QApplication (which this probe forbids: a test that needs one fails here and so cannot be tier0).
Usage: PYTHONPATH=<tree>:<this dir> T1PROBE=<out.jsonl> python -m pytest -p t1probe ..."""
import json, os, time

OUT = open(os.environ["T1PROBE"], "a", buffering=1)
_cur = {"node": None}
_rec = {}


def _bump(key):
    n = _cur["node"]
    if n is not None:
        r = _rec.setdefault(n, {})
        r[key] = r.get(key, 0) + 1


def pytest_configure(config):
    import subprocess, multiprocessing.process as mpp
    real_exec = subprocess.Popen._execute_child

    def _execute_child(self, *a, **kw):
        _bump("popen")
        return real_exec(self, *a, **kw)
    subprocess.Popen._execute_child = _execute_child
    real_start = mpp.BaseProcess.start

    def start(self, *a, **kw):
        _bump("mp")
        return real_start(self, *a, **kw)
    mpp.BaseProcess.start = start
    if os.environ.get("T1PROBE_QT", "fail") == "fail":
        try:
            from PySide6 import QtWidgets
        except Exception:
            return
        Real = QtWidgets.QApplication

        class NoApp(Real):
            def __init__(self, *a, **kw):
                _bump("qapp")
                raise RuntimeError("T1PROBE: this test builds a QApplication")
        NoApp.__name__ = "QApplication"
        QtWidgets.QApplication = NoApp


def pytest_runtest_logstart(nodeid, location):
    _cur["node"] = nodeid
    _rec.setdefault(nodeid, {})


def pytest_runtest_logreport(report):
    r = _rec.setdefault(report.nodeid, {})
    r[report.when] = round(report.duration, 4)
    if report.outcome != "passed" or report.when == "call":
        if r.get("outcome") in (None, "passed"):
            r["outcome"] = report.outcome if report.when == "call" else report.when + "_" + report.outcome


def pytest_runtest_logfinish(nodeid, location):
    r = _rec.get(nodeid, {})
    r["node"] = nodeid
    r["s"] = round(r.get("setup", 0) + r.get("call", 0) + r.get("teardown", 0), 4)
    r["t"] = round(time.time(), 2)
    OUT.write(json.dumps(r) + "\n")
    _cur["node"] = None
