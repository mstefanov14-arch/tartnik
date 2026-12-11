"""Measurement-only pytest plugin (release kit; never loaded by the package or by a plain test run).
Usage: PYTHONPATH=<tree>:<tree>/kit TLOG=<file.jsonl> python -m pytest -p tlog ...   Logs JSON lines to $TLOG:
per-test phase seconds as they finish, and every call of the slicer / optimizer entry points with a key
(input hash, profile, options), seconds, nesting, and the slicer's own stage timings."""
import functools, hashlib, json, os, resource, subprocess, threading, time

LOG = os.environ.get("TLOG")
_f = open(LOG, "a", buffering=1) if LOG else None
_cur = {"test": None, "phase": None}
_tl = threading.local()
_sleep = {"s": 0.0, "n": 0}


def _w(rec):
    if _f:
        rec["test"] = _cur["test"]; rec["phase"] = _cur["phase"]
        _f.write(json.dumps(rec, default=str) + "\n")


def _src_key(src):
    try:
        if isinstance(src, (str, os.PathLike)):
            p = os.fspath(src)
            return "file:%s:%d" % (os.path.basename(p), os.path.getsize(p) if os.path.exists(p) else -1)
        if hasattr(src, "faces") and hasattr(src, "vertices"):
            import numpy as np
            v = np.ascontiguousarray(np.round(np.asarray(src.vertices, dtype=float), 7))
            h = hashlib.md5(v.tobytes() + np.ascontiguousarray(src.faces).tobytes()).hexdigest()[:10]
            fn = (getattr(src, "metadata", None) or {}).get("file_name")
            return "mesh:%s:f%d:z%.4f:%s" % (h, len(src.faces), float(src.extents[2]), fn)
        if hasattr(src, "sections") and hasattr(src, "n_layers"):
            a = tuple(round(float(s.area) * 1e8) if s is not None else 0 for s in src.sections)
            h = hashlib.md5(repr((a, len(getattr(src, "pillars", None) or []))).encode()).hexdigest()[:10]
            return "stack:%s:n%d" % (h, src.n_layers)
        if hasattr(src, "mesh"):
            return "wrap:" + _src_key(src.mesh)
        return "other:" + type(src).__name__
    except Exception as e:
        return "err:" + type(e).__name__


def _prof_key(p):
    try:
        return "|".join(str(getattr(p, k, None)) for k in ("preset_label", "critical_angle_deg", "layer_height_um",
                                                           "droplet_um", "min_trace_um", "clearance_um"))
    except Exception:
        return "?"


_SKIP = {"progress", "cancel", "_reporter", "name", "mesh", "source_stl", "other_outcome"}


def _wrap(mod, fname, kind):
    real = getattr(mod, fname)

    @functools.wraps(real)
    def inner(*a, **kw):
        stack = getattr(_tl, "stack", None)
        if stack is None:
            stack = _tl.stack = []
        parent = stack[-1] if stack else None
        key = None
        try:
            opts = {k: v for k, v in kw.items() if k not in _SKIP and not callable(v)}
            key = [_src_key(a[0]) if a else "?", _prof_key(a[1]) if len(a) > 1 else _prof_key(kw.get("profile")),
                   json.dumps(opts, sort_keys=True, default=str)]
        except Exception:
            pass
        stack.append(kind)
        t0 = time.perf_counter(); c0 = time.process_time(); ok = True; res = None
        try:
            res = real(*a, **kw)
            return res
        except BaseException:
            ok = False
            raise
        finally:
            stack.pop()
            rec = {"ev": "call", "kind": kind, "parent": parent, "depth": len(stack), "key": key,
                   "s": round(time.perf_counter() - t0, 3), "cpu": round(time.process_time() - c0, 3), "ok": ok,
                   "thread": threading.current_thread().name}
            try:
                if res is not None and hasattr(res, "timings"):
                    rec["timings"] = {k: round(float(v), 3) for k, v in res.timings.items()}
                    rec["n_layers"] = getattr(getattr(res, "plan", None), "n_layers", None)
                elif isinstance(res, list):
                    rec["n_out"] = len(res)
            except Exception:
                pass
            _w(rec)
    setattr(mod, fname, inner)


def pytest_configure(config):
    if not _f:
        return
    import ajslice.pipeline as P
    for fn in ("slice_mesh_obj", "slice_sections", "slice_stl", "estimate_slice", "suggest_scale"):
        _wrap(P, fn, fn)
    import ajslice.optimize.candidates as C
    _wrap(C, "optimize", "optimize")
    try:
        import ajslice.optimize.find_size as FS
        _wrap(FS, "optimize", "fs_optimize")
    except Exception:
        pass
    real_run = subprocess.run

    @functools.wraps(real_run)
    def run(*a, **kw):
        t0 = time.perf_counter()
        try:
            return real_run(*a, **kw)
        finally:
            cmd = a[0] if a else kw.get("args")
            cmd = " ".join(map(str, cmd)) if isinstance(cmd, (list, tuple)) else str(cmd)
            _w({"ev": "subprocess", "s": round(time.perf_counter() - t0, 3), "cmd": cmd[-300:]})
    subprocess.run = run
    real_sleep = time.sleep

    def sleep(s):
        _sleep["s"] += float(s); _sleep["n"] += 1
        return real_sleep(s)
    time.sleep = sleep


def pytest_runtest_logstart(nodeid, location):
    _cur["test"] = nodeid; _cur["phase"] = "start"
    _w({"ev": "start", "t": round(time.time(), 2)})


def pytest_runtest_setup(item):
    _cur["phase"] = "setup"


def pytest_runtest_call(item):
    _cur["phase"] = "call"


def pytest_runtest_teardown(item):
    _cur["phase"] = "teardown"


def pytest_runtest_logreport(report):
    _w({"ev": "phase", "when": report.when, "s": round(report.duration, 3), "outcome": report.outcome,
        "node": report.nodeid, "sleep_s": round(_sleep["s"], 2), "sleep_n": _sleep["n"]})
    _sleep["s"] = 0.0; _sleep["n"] = 0


def pytest_sessionfinish(session, exitstatus):
    _cur["test"] = None; _cur["phase"] = None
    t = os.times(); ru = resource.getrusage(resource.RUSAGE_SELF); rc = resource.getrusage(resource.RUSAGE_CHILDREN)
    _w({"ev": "session", "user": t.user, "sys": t.system, "cuser": t.children_user, "csys": t.children_system,
        "maxrss_mb": round(ru.ru_maxrss / 1024, 1), "child_maxrss_mb": round(rc.ru_maxrss / 1024, 1),
        "exit": int(exitstatus)})
