#!/usr/bin/env python3
"""
kit/ruler.py — the timing ruler (Tartnik 1.8 line, package C0): where the seconds of a slice or an optimizer run go.

Nothing under `ajslice/` changes.  `Ruler` installs timing wrappers at run time, from outside, around a fixed list of
the package's functions (the stages below), and takes them out again when it closes; with no ruler active a wrapper
only calls the function.  Seconds come from `time.perf_counter` here in `kit/` only (never inside `ajslice/`).

What it records (ours; every number is the software's own time on this machine, not a print result):
* one event per wrapped call as the call ends (`events.jsonl`, line-buffered: a killed run keeps its events), with
  the call's inclusive seconds, its own seconds (less the wrapped calls inside it), the candidate it ran for, and per
  stage extras: layers and pieces per layer of a slice, layers re-sliced against layers the repair changed, pair
  counts of the pairwise loops, the caller of `metrics.compare`;
* one row per stage (and per candidate, for optimizer runs) per run (`rows.csv`), rebuilt from the events every
  ~15 s while the run goes and at its end (`ruler.py rows RUN_DIR` rebuilds it after a kill);
* for `metrics.compare`, which fields of each returned `Metrics` were read, and by which module (`compare_reads.json`);
* optionally (`--cprofile`) a cProfile top-functions listing of the run (`cprofile.txt`; a separate run: the profiler
  slows every call, so its seconds are not the ruler's).

A stage that is already open on the stack is not opened again (e.g. `slice_mesh_obj` calls itself once with its
reporter): no time is counted twice.  On SIGTERM (a time limit) the open calls are written as events with
``"open": true`` and the seconds they had run, then the run exits.

Usage (PYTHONPATH=<tree>; heavy runs under the machine's lock, rule E-10):
  python kit/ruler.py one --spec SPEC.json                 one run (a slice or an optimizer run), in this process
  python kit/ruler.py campaign --plan PLAN.json --out DIR [--wrap CMD] [--workers N]   every run of a plan not done
  python kit/ruler.py rows RUN_DIR                         rebuild rows.csv of a run from its events
  python kit/ruler.py table DIR... --out FILE.md           the cost tables over finished runs
A spec: {"run_id", "kind": "slice" | "optimize", "model": STL, "height_um" | "scale", "preset": "300" | "300-LFP" | …,
"out": DIR, "limit_s": seconds (the campaign's time limit), "save": "benchy" (keep the per-layer polygons and every
design), "cprofile": false}.  Preset "300" runs with user/process values typed (droplet 30 µm, layer 2 µm, critical 40°);
other presets with their own values.
"""
from __future__ import annotations

import argparse
import csv
import functools
import importlib
import json
import os
import re
import shlex
import signal
import statistics
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Callable, Optional

REPO = Path(__file__).resolve().parents[1]
#: rows.csv is rewritten at most this often while a run goes (ours)
FLUSH_EVERY_S = 15.0
#: user/process values for preset 300 (the 1.6.0 baselines' runs; joint_scorecard.PRESET_FLAGS)
USER_300 = dict(critical_angle_deg=40.0, layer_height_um=2.0, droplet_um=30.0)

# --------------------------------------------------------------------------------------------- the stages
# (module, attribute, stage name, group).  Group: slice · layer rules · checks · compare · optimizer · pairwise ·
# lisp · pipeline (the pipeline rows are parents: their own seconds are what the listed stages leave).
STAGES: list[tuple[str, str, str, str]] = [
    # pipeline (parents)
    ("ajslice.pipeline", "slice_mesh_obj", "pipeline: slice_mesh_obj", "pipeline"),
    ("ajslice.pipeline", "slice_sections", "pipeline: slice_sections", "pipeline"),
    ("ajslice.pipeline", "_classify_stage", "pipeline: classify stage (parent)", "pipeline"),
    ("ajslice.pipeline", "_finish_result", "pipeline: finish result (parent)", "pipeline"),
    ("ajslice.pipeline", "_calibrate_eta", "pipeline: ETA sample", "pipeline"),
    ("ajslice.pipeline", "estimate_slice", "pipeline: slice estimate (before slicing)", "pipeline"),
    ("ajslice.pipeline", "_sample_costs", "pipeline: sampled layer costs (estimate)", "pipeline"),
    ("ajslice.io.stl", "repair_if_needed", "mesh repair", "pipeline"),
    ("ajslice.io.stl", "prepare_mesh", "mesh scale / centre", "pipeline"),
    ("ajslice.io.stl", "load_mesh", "mesh load", "pipeline"),
    # slice (the plane sections)
    ("ajslice.slicer.slice", "slice_mesh", "slice: mesh planes", "slice"),
    ("ajslice.pipeline", "_sections_to_layers", "slice: design sections", "slice"),
    # layer rules
    ("ajslice.slicer.classify", "classify", "classify", "layer rules"),
    ("ajslice.slicer.fillets", "find_edge_fillets", "fillets: find", "layer rules"),
    ("ajslice.slicer.fillets", "square_off", "fillets: square off", "layer rules"),
    ("ajslice.slicer.widen", "apply_widen", "widen: apply", "layer rules"),
    ("ajslice.slicer.widen", "find_thin_walls", "widen: thin walls", "layer rules"),
    ("ajslice.slicer.widen", "check_gaps", "widen: gap check", "layer rules"),
    ("ajslice.slicer.widen", "widened_flags", "widen: widened flags", "layer rules"),
    ("ajslice.slicer.widen", "thin_wall_flags", "widen: thin-wall flags", "layer rules"),
    ("ajslice.slicer.widen", "thin_wall_clearance_flags", "widen: thin-wall clearance", "layer rules"),
    ("ajslice.slicer.support", "check_support", "support (SUPPORT check)", "layer rules"),
    ("ajslice.slicer.overhang", "mesh_overhang", "overhang: mesh", "layer rules"),
    ("ajslice.slicer.overhang", "column_lean_report", "overhang: column lean report", "layer rules"),
    ("ajslice.slicer.growth", "apply_growth", "growth matching", "layer rules"),
    # the checks of rules/constraints.py
    ("ajslice.rules.constraints", "run_all_checks", "checks: run_all_checks (parent)", "checks"),
    ("ajslice.rules.constraints", "check_shutter_gap", "check: shutter gap", "checks"),
    ("ajslice.rules.constraints", "check_columns", "check: columns", "checks"),
    ("ajslice.rules.constraints", "check_clearance", "check: clearance (parent)", "checks"),
    ("ajslice.rules.constraints", "check_column_clearance", "check: column clearance", "checks"),
    ("ajslice.rules.constraints", "check_path_clearance", "check: path clearance", "checks"),
    ("ajslice.rules.constraints", "check_convergence", "check: convergence", "checks"),
    ("ajslice.rules.constraints", "check_designed_junctions", "check: designed junctions", "checks"),
    ("ajslice.rules.constraints", "check_subtrace", "check: subtrace", "checks"),
    ("ajslice.rules.constraints", "settle_clearance", "check: settle clearance", "checks"),
    ("ajslice.rules.constraints", "check_band_overlap", "check: band overlap", "checks"),
    # metrics.compare, split
    ("ajslice.optimize.metrics", "compare", "compare (parent)", "compare"),
    ("ajslice.optimize.metrics", "exact_overlap", "compare: exact overlap", "compare"),
    ("ajslice.optimize.metrics", "exact_volumes", "compare: exact volumes", "compare"),
    ("ajslice.optimize.metrics", "voxel_frame", "compare: voxel frame", "compare"),
    ("ajslice.optimize.metrics", "voxelize", "compare: voxelize", "compare"),
    ("ajslice.optimize.metrics", "top_raster", "compare: top silhouette raster", "compare"),
    ("ajslice.optimize.metrics", "raster_px", "compare: raster size", "compare"),
    ("ajslice.optimize.metrics", "_surface_distance", "compare: surface distance", "compare"),
    ("ajslice.optimize.metrics", "elements", "compare: elements", "compare"),
    ("ajslice.optimize.metrics", "_from_result", "compare: result scores (coverage, time)", "compare"),
    ("ajslice.optimize.metrics", "deviation", "compare: deviation (as printed)", "compare"),
    # the optimizer
    ("ajslice.optimize.worker", "run_task", "optimizer: run_task (parent)", "optimizer"),
    ("ajslice.optimize.worker", "envelope_reasons", "optimizer: envelope diagnosis", "optimizer"),
    ("ajslice.optimize.candidates", "optimize", "optimizer: optimize (parent)", "optimizer"),
    ("ajslice.optimize.candidates", "diagnose", "optimizer: diagnose", "optimizer"),
    ("ajslice.optimize.candidates", "_run_chain", "optimizer: run chain (parent)", "optimizer"),
    ("ajslice.optimize.candidates", "_repaired", "optimizer: repaired (parent)", "optimizer"),
    ("ajslice.optimize.candidates", "stl_gate", "optimizer: STL gate", "optimizer"),
    ("ajslice.optimize.candidates", "heatmap", "optimizer: heat map", "optimizer"),
    ("ajslice.optimize.stack", "stack_from_mesh", "optimizer: stack from mesh", "optimizer"),
    ("ajslice.optimize.stack", "stack_to_mesh", "optimizer: stack to mesh", "optimizer"),
    ("ajslice.optimize.repair", "repair_until_printable", "repair (parent)", "optimizer"),
    ("ajslice.optimize.repair", "_round", "repair: round (find additions)", "optimizer"),
    ("ajslice.optimize.repair", "_apply", "repair: apply additions", "optimizer"),
    ("ajslice.optimize.repair", "KeepOut", "repair: keep-out", "optimizer"),
    ("ajslice.optimize.infill", "infill_candidate", "optimizer: infill candidate", "optimizer"),
    ("ajslice.optimize.candidates", "save_candidate", "save design (files)", "optimizer"),
    # pairwise loops (the function that holds the loop; pair counts in the extras)
    ("ajslice.optimize.candidates", "body_info", "pairwise: body_info (bodies)", "pairwise"),
    ("ajslice.optimize.candidates", "static_pattern", "pairwise: static_pattern (bodies)", "pairwise"),
    ("ajslice.optimize.candidates", "_body_gap_size_um", "pairwise: body gap size (bodies per layer)", "pairwise"),
    ("ajslice.optimize.pins", "articulate_pins", "pairwise: articulate_pins (bodies)", "pairwise"),
    ("ajslice.optimize.pins", "_loop_pins", "pairwise: loop pins (bodies)", "pairwise"),
    ("ajslice.optimize.joints", "_articulate", "pairwise: articulate (bodies)", "pairwise"),
    ("ajslice.optimize.joints", "_find_links", "pairwise: find links (bodies)", "pairwise"),
    ("ajslice.rules.constraints", "_candidate_pairs", "pairwise: convergence pairs (column tracks)", "pairwise"),
    # helpers the pair counts read (not stages of their own in the tables)
    ("ajslice.optimize.envelope", "label_bodies", "helper: label bodies", "helper"),
    ("ajslice.optimize.joints", "_body_sections", "helper: body sections", "helper"),
    # the LISP writer
    ("ajslice.lisp.emit", "emit_lisp", "LISP writer (emit_lisp)", "lisp"),
]
GROUP = {s: g for _, _, s, g in STAGES}
GROUP["ruler: keep the scored design (Benchy)"] = "ruler"
GROUP["ruler: keep the repair attempt (Benchy)"] = "ruler"
PAIRWISE = {s for _, _, s, g in STAGES if g == "pairwise"}
#: the modules imported before the wrappers go in (so every `from .x import f` already bound is found and wrapped)
PRELOAD = ("ajslice.pipeline", "ajslice.cli", "ajslice.optimize.candidates", "ajslice.optimize.worker",
           "ajslice.optimize.metrics", "ajslice.optimize.repair", "ajslice.optimize.infill", "ajslice.optimize.pins",
           "ajslice.optimize.joints", "ajslice.optimize.envelope", "ajslice.optimize.find_size",
           "ajslice.slicer.fillets", "ajslice.slicer.growth", "ajslice.lisp.emit")
_REPAIR = "repair (parent)"
_RESLICE = "repair: re-slice (slice_sections)"
_COMPARE = "compare (parent)"

ACTIVE: Optional["Ruler"] = None


def _reuse_counts() -> dict:
    """{stage: (hits, misses)} of `ajslice.slicer.reuse.stats`; {} in a tree without it."""
    M = sys.modules.get("ajslice.slicer.reuse")
    if M is None:
        return {}
    return {k: (int(v["hits"]), int(v["misses"])) for k, v in dict(M.stats).items()}


def _pieces(layers) -> tuple[int, Optional[float], Optional[int]]:
    """(layers, median, max pieces per layer over the layers with any polygon) of a list of SliceLayer."""
    try:
        n = [len(L.polygons) for L in layers]
    except Exception:
        return 0, None, None
    nz = [x for x in n if x]
    return len(n), (float(statistics.median(nz)) if nz else None), (max(nz) if nz else None)


class _Frame:
    __slots__ = ("stage", "raw", "t0", "child", "x", "d0", "dt0")

    def __init__(self, stage: str, t0: float, raw: Optional[str] = None):
        self.stage, self.raw, self.t0, self.child, self.x = stage, raw or stage, t0, 0.0, {}
        self.d0 = self.dt0 = 0


class Ruler:
    """Install the wrappers (`with Ruler(out, meta):`), record, take them out on exit."""

    def __init__(self, out: Optional[Path], meta: Optional[dict] = None, *, track_reads: bool = True,
                 on_compare: Optional[Callable] = None, on_repair: Optional[Callable] = None):
        self.out = Path(out) if out is not None else None
        self.meta = dict(meta or {})
        self.track_reads = track_reads
        self.on_compare = on_compare              # (orig, cand, result, metrics, cand_label, i) — Benchy keeps designs
        self.on_repair = on_repair                # (stack in, result in, (stack, reports, result) out, cand_label, i)
        self.n_repair = 0
        self.events: list[dict] = []
        self.stack: list[_Frame] = []
        self.cand = "-"
        self.t_start = time.perf_counter()
        self._last_flush = self.t_start
        self._restore: list[tuple[Any, str, Any]] = []
        self._dict_restore: list[tuple[dict, Any, Any]] = []
        self._wrapped: dict[int, Callable] = {}   # id(original) → wrapper
        self._origs: dict[int, Callable] = {}     # id(wrapper) → original
        self._ev = None
        self._main = threading.get_ident()
        self.changed: dict[int, tuple[Any, int]] = {}          # id(stack from _apply) → (weakref, layers changed)
        self.reads: list[dict] = []               # one per compare call: {"i", "cand", "caller", "fields": {f: [who]}}
        self._track: dict[int, tuple[Any, dict]] = {}
        self._keep: list = []                     # the Metrics objects tracked (no id is reused while we run)
        self.dist_n = 0
        self.dist_s = 0.0
        self.pair_depth = 0
        self.captured: dict[str, Any] = {}        # last results some savers need (the plain slice's SliceResult)

    # ------------------------------------------------------------------ install / remove
    def __enter__(self) -> "Ruler":
        global ACTIVE
        if ACTIVE is not None:
            raise RuntimeError("a ruler is already active")
        for m in PRELOAD:
            importlib.import_module(m)
        from ajslice.optimize import registry
        registry.load_all()
        for mod, attr, stage, _g in STAGES:
            M = importlib.import_module(mod)
            f = getattr(M, attr, None)
            if f is None or not callable(f):
                continue
            self._wrap(f, stage)
        for name, f in list(registry.OPERATORS.items()):      # each operator as its own stage
            w = self._mk(f, f"operator: {name}", group="optimizer")
            registry.OPERATORS[name] = w
            self._dict_restore.append((registry.OPERATORS, name, f))
        self._install_geometry_counter()
        if self.track_reads:
            self._install_read_tracker()
        if self.out is not None:
            self.out.mkdir(parents=True, exist_ok=True)
            self._ev = open(self.out / "events.jsonl", "a", buffering=1, encoding="utf-8")
        ACTIVE = self
        self.t_start = time.perf_counter()
        return self

    def _wrap(self, f: Callable, stage: str, group: Optional[str] = None) -> Callable:
        if id(f) in self._wrapped:
            return self._wrapped[id(f)]
        if group is not None:
            GROUP.setdefault(stage, group)
        is_class = isinstance(f, type)
        if is_class:                                      # (KeepOut: time its construction only)
            orig_init = f.__init__

            @functools.wraps(orig_init)
            def init(self_, *a, **k):
                R = ACTIVE
                if R is None or threading.get_ident() != R._main:
                    return orig_init(self_, *a, **k)
                return R._call(stage, orig_init, (self_,) + a, k)
            f.__init__ = init
            self._restore.append((f, "__init__", orig_init))
            self._wrapped[id(f)] = f
            return f

        w = self._mk(f, stage)
        self._wrapped[id(f)] = w
        self._origs[id(w)] = f
        # every module of the package that holds the function by name (its own and every `from … import f`)
        for name, M in list(sys.modules.items()):
            if M is None or not (name == "ajslice" or name.startswith("ajslice.")):
                continue
            d = getattr(M, "__dict__", None)
            if not d:
                continue
            for k_, v in list(d.items()):
                if v is f:
                    setattr(M, k_, w)
                    self._restore.append((M, k_, f))
        return w

    def _mk(self, f: Callable, stage: str, group: Optional[str] = None) -> Callable:
        if group is not None:
            GROUP.setdefault(stage, group)

        @functools.wraps(f)
        def w(*a, **k):
            R = ACTIVE
            if R is None or threading.get_ident() != R._main:
                return f(*a, **k)
            return R._call(stage, f, a, k)
        return w

    def _install_geometry_counter(self) -> None:
        """Count the exact pair tests (`BaseGeometry.distance`) made inside a pairwise stage, and their seconds."""
        from shapely.geometry.base import BaseGeometry
        orig = BaseGeometry.distance
        R = self

        def distance(g, other):
            if R.pair_depth <= 0 or ACTIVE is not R:
                return orig(g, other)
            t = time.perf_counter()
            try:
                return orig(g, other)
            finally:
                R.dist_s += time.perf_counter() - t
                R.dist_n += 1
        distance.__doc__ = orig.__doc__
        BaseGeometry.distance = distance
        self._restore.append((BaseGeometry, "distance", orig))

    def _install_read_tracker(self) -> None:
        """Which fields of each `Metrics` that `compare` returned are read, and by which module (not metrics.py)."""
        from ajslice.optimize.contracts import Metrics
        R = self
        had = "__getattribute__" in Metrics.__dict__
        prev = Metrics.__dict__.get("__getattribute__")
        base = object.__getattribute__

        def ga(obj, name):
            t = R._track.get(id(obj))
            if t is not None and not name.startswith("__") and not any(fr_.raw == _COMPARE for fr_ in R.stack):
                # (reads while a compare is open are its own construction; a read inside metrics.py — e.g.
                #  silhouette_mean, deviation_rank — is the caller's that asked for it)
                fr = sys._getframe(1)
                while fr is not None and fr.f_globals.get("__name__") == "ajslice.optimize.metrics":
                    fr = fr.f_back
                mod = fr.f_globals.get("__name__", "?") if fr is not None else "?"
                if not mod.startswith("kit") and mod not in (__name__, "__main__", "kit_ruler_v18"):
                    t[1].setdefault(name, set()).add(f"{mod}.{fr.f_code.co_name}")
            return base(obj, name)
        Metrics.__getattribute__ = ga
        if had:
            self._restore.append((Metrics, "__getattribute__", prev))
        else:
            self._restore.append((Metrics, "__getattribute__", None))

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        global ACTIVE
        if ACTIVE is not self:
            return
        ACTIVE = None
        for obj, k, v in reversed(self._restore):
            if v is None:
                try:
                    delattr(obj, k)
                except AttributeError:
                    pass
            else:
                setattr(obj, k, v)
        # a module imported while the ruler ran may have bound a wrapper: put the original back there too
        for name, M in list(sys.modules.items()):
            if M is None or not (name == "ajslice" or name.startswith("ajslice.")):
                continue
            d = getattr(M, "__dict__", None)
            if not d:
                continue
            for k_, v in list(d.items()):
                o = self._origs.get(id(v))
                if o is not None and getattr(v, "__wrapped__", None) is o:
                    setattr(M, k_, o)
        for dct, k, v in self._dict_restore:
            dct[k] = v
        self._restore.clear()
        self._dict_restore.clear()
        self.flush(final=True)
        if self._ev is not None:
            self._ev.close()
            self._ev = None

    # ------------------------------------------------------------------ recording
    def _call(self, stage: str, f: Callable, a: tuple, k: dict):
        if any(fr.raw == stage for fr in self.stack):        # (a stage already open: no double count)
            return f(*a, **k)
        raw, stage = stage, self._stage_of(stage)
        fr = _Frame(stage, time.perf_counter(), raw)
        if stage in ("pipeline: slice_sections", _RESLICE):
            fr.x["_reuse0"] = _reuse_counts()             # what the slice reuses (`slicer.reuse.stats`)
        if stage in PAIRWISE:
            self.pair_depth += 1
            fr.d0, fr.dt0 = self.dist_n, self.dist_s
        self.stack.append(fr)
        ok = False
        try:
            out = f(*a, **k)
            ok = True
            return out
        finally:
            self.stack.pop()
            dt = time.perf_counter() - fr.t0
            if stage in PAIRWISE:
                self.pair_depth -= 1
                fr.x["exact_pair_tests"] = self.dist_n - fr.d0
                fr.x["exact_pair_s"] = round(self.dist_s - fr.dt0, 6)
            if self.stack:
                self.stack[-1].child += dt
            try:
                self._extras(stage, fr, a, k, out if ok else None)
            except Exception as exc:                          # a ruler extra never breaks the run
                fr.x["extra_error"] = f"{exc.__class__.__name__}: {exc}"
            self._event(fr, dt, ok)

    def _stage_of(self, stage: str) -> str:
        if stage == "pipeline: slice_sections" and any(fr.stage == _REPAIR for fr in self.stack):
            return _RESLICE
        return stage

    def _extras(self, stage: str, fr: _Frame, a: tuple, k: dict, out) -> None:
        x = fr.x
        if stage in ("slice: mesh planes", "slice: design sections") and out is not None:
            n, med, mx = _pieces(out)
            x.update(layers=n, pieces_med=med, pieces_max=mx)
            if stage == "slice: mesh planes":
                x["engine"] = k.get("engine", "fast")
        elif stage in ("pipeline: slice_mesh_obj", "pipeline: slice_sections", _RESLICE) and out is not None:
            plan = getattr(out, "plan", None)
            if plan is not None:
                n, med, mx = _pieces(plan.layers)
                x.update(layers=n, pieces_med=med, pieces_max=mx)
            if stage == "pipeline: slice_mesh_obj":
                self.captured["slice_result"] = out
            r0 = x.pop("_reuse0", None)
            if r0 is not None:                            # layers computed / reused in this slice
                r1 = _reuse_counts()
                x["layers_recomputed"] = r1.get("classify: layer pass", (0, 0))[1] - r0.get("classify: layer pass",
                                                                                            (0, 0))[1]
                x["layers_reused"] = r1.get("classify: layer pass", (0, 0))[0] - r0.get("classify: layer pass",
                                                                                       (0, 0))[0]
                x["thin_wall_layers_reused"] = r1.get("thin walls: layer", (0, 0))[0] - r0.get("thin walls: layer",
                                                                                              (0, 0))[0]
            if stage == _RESLICE and a:
                st = a[0]
                x["layers_resliced"] = int(getattr(st, "n_layers", 0))
                ch = self.changed.get(id(st))
                x["layers_changed"] = ch[1] if ch is not None and ch[0]() is st else None
        elif stage == "repair: apply additions" and out is not None and a:
            st0 = a[0]
            n_ch = 0 if out is st0 else sum(1 for p, q in zip(st0.sections, out.sections) if p is not q)
            x["layers_changed"] = n_ch
            x["layers"] = int(getattr(out, "n_layers", 0))
            try:
                self.changed[id(out)] = (weakref.ref(out), n_ch)
            except TypeError:
                pass
        elif stage == _COMPARE:
            caller = sys._getframe(3)
            x["caller"] = f"{caller.f_globals.get('__name__', '?')}:{caller.f_lineno}"
            if out is not None:
                i = len(self.reads)
                x["i"] = i
                rec = {"i": i, "cand": self.cand, "caller": x["caller"], "fields": {}}
                self.reads.append(rec)
                if self.track_reads:
                    self._keep.append(out)
                    self._track[id(out)] = (out, rec["fields"])
                if self.on_compare is not None:          # (its seconds are the ruler's own, said as a stage)
                    st = a[1] if len(a) > 1 else k.get("candidate")
                    sv = _Frame("ruler: keep the scored design (Benchy)", time.perf_counter())
                    self.on_compare(a[0] if a else k.get("original"), st, k.get("result"), out, self.cand, i)
                    dts = time.perf_counter() - sv.t0
                    if self.stack:
                        self.stack[-1].child += dts
                    self._event(sv, dts, True)
        elif stage == "optimizer: repaired (parent)" and out is not None:
            try:
                x["skip"] = None if out[3] is None else str(out[3])[:300]
            except (TypeError, IndexError):
                pass
        elif stage == _REPAIR and out is not None and self.on_repair is not None:
            i = self.n_repair
            self.n_repair += 1
            x["i"] = i
            sv = _Frame("ruler: keep the repair attempt (Benchy)", time.perf_counter())
            self.on_repair(a[0] if a else None, a[2] if len(a) > 2 else k.get("result"), out, self.cand, i)
            dts = time.perf_counter() - sv.t0
            if self.stack:
                self.stack[-1].child += dts
            self._event(sv, dts, True)
        elif stage == "pairwise: find links (bodies)" and a:
            nb = len(a[0])
            x.update(bodies=nb, pairs_all=nb * (nb - 1) // 2)
        elif stage == "pairwise: convergence pairs (column tracks)" and a and out is not None:
            nt = len(a[0])
            x.update(tracks=nt, pairs_all=nt * (nt - 1) // 2, pairs_kept=len(out))
        elif stage == "helper: label bodies" and out is not None:
            self._to_pairwise("pairwise: body_info (bodies)", int(out[2]))
        elif stage == "helper: body sections" and out is not None:
            self._to_pairwise("pairwise: static_pattern (bodies)", len(out))
        elif stage == "LISP writer (emit_lisp)" and a:
            plan = a[0]
            x.update(layers=int(getattr(plan, "n_layers", 0)), paths=len(getattr(plan, "paths", []) or []),
                     columns=len(getattr(plan, "columns", []) or []))

    def _to_pairwise(self, stage: str, nb: int) -> None:
        for fr in reversed(self.stack):
            if fr.stage == stage and "bodies" not in fr.x:
                fr.x.update(bodies=nb, pairs_all=nb * (nb - 1) // 2)
                return

    def _event(self, fr: _Frame, dt: float, ok: bool, open_: bool = False) -> None:
        ev = {"stage": fr.stage, "cand": self.cand, "t": round(fr.t0 - self.t_start, 4), "s": round(dt, 6),
              "self_s": round(max(0.0, dt - fr.child), 6), "depth": len(self.stack),
              "parent": self.stack[-1].stage if self.stack else None, **fr.x}
        if not ok:
            ev["error"] = True
        if open_:
            ev["open"] = True
        self.events.append(ev)
        if self._ev is not None:
            self._ev.write(json.dumps(ev, default=str) + "\n")
        now = time.perf_counter()
        if now - self._last_flush > FLUSH_EVERY_S:
            self._last_flush = now
            self.flush()

    def set_candidate(self, ev) -> None:
        """The optimizer's progress events name the candidate being made (``candidate 3/9 (Hollow support): …``)."""
        msg, stage = str(getattr(ev, "message", "") or ""), str(getattr(ev, "stage", "") or "")
        m = re.match(r"candidate (\d+)/(\d+) \((.*)\): (redesigning|scoring)", msg)
        if m:
            self.cand = f"{int(m.group(1)):02d}/{m.group(2)} {m.group(3)}"
        elif "its plan read back" in msg:
            self.cand = "final: plans read back"
        elif "3D view and heat map" in msg:
            self.cand = "final: 3D view and heat map"
        elif stage == "load":
            self.cand = "load"
        elif stage == "diagnose":
            self.cand = "element redesign" if msg.startswith("redesigning the design elements") else "diagnose"

    def close_open(self) -> None:
        """At a time limit: every call still open becomes an event with the seconds it had run (``open``)."""
        now = time.perf_counter()
        while self.stack:
            fr = self.stack.pop()
            dt = now - fr.t0
            if self.stack:
                self.stack[-1].child += dt
            self._event(fr, dt, True, open_=True)

    # ------------------------------------------------------------------ rows
    def summary_reads(self) -> dict:
        return reads_summary(self.reads)

    def flush(self, final: bool = False) -> None:
        if self.out is None:
            return
        write_rows(self.out, self.events, self.meta, time.perf_counter() - self.t_start)
        tmp = self.out / "compare_reads.json.tmp"
        tmp.write_text(json.dumps({"calls": [dict(r, fields={f: sorted(v) for f, v in r["fields"].items()})
                                             for r in self.reads], "summary": self.summary_reads()},
                                  indent=1, default=str), encoding="utf-8")
        os.replace(tmp, self.out / "compare_reads.json")


#: Metrics fields by what computes them (the split of `compare`)
FIELD_PART = {"volume_iou": "exact overlap", "volume_ratio": "exact overlap", "added_mm3": "exact overlap",
              "removed_mm3": "exact overlap", "silhouette_iou": "top raster + exact front/side",
              "mean_dist_um": "surface distance", "max_dist_um": "surface distance", "elements": "elements",
              "fail_layers": "result", "warn_layers": "result", "features": "result", "print_time_s": "result",
              "coverage": "result", "deviation": "deviation"}


def reads_summary(reads: list) -> dict:
    """How many compare results had a field of each part read (by any code outside metrics.py)."""
    out = {"calls": len(reads), "read_part": {}, "read_field": {}, "readers": {}}
    for r in reads:
        parts = set()
        for f, who in r["fields"].items():
            out["read_field"][f] = out["read_field"].get(f, 0) + 1
            parts.add(FIELD_PART.get(f, "other"))
            for w in who:
                out["readers"].setdefault(f, set()).add(w)
        for p in parts:
            out["read_part"][p] = out["read_part"].get(p, 0) + 1
    out["readers"] = {f: sorted(v) for f, v in out["readers"].items()}
    return out


ROW_FIELDS = ["run_id", "model", "preset", "size", "kind", "stage", "group", "candidate", "calls", "seconds",
              "self_seconds", "open_calls", "real_layers", "pieces_med", "pieces_max", "stage_layers", "extra"]


#: the stages whose inner calls are the time estimate, not the slice (the CLI's estimate before slicing, the ETA
#: sample): their inner stages get the prefix "estimate › " (found from the events' times, so old events too)
ESTIMATE_PARENTS = ("pipeline: slice estimate (before slicing)", "pipeline: ETA sample")


def relabel_estimates(events: list) -> list:
    iv = [(float(e["t"]), float(e["t"]) + float(e["s"]), int(e.get("depth", 0))) for e in events
          if e.get("stage") in ESTIMATE_PARENTS]
    if not iv:
        return events
    out = []
    for e in events:
        if e.get("stage") not in ESTIMATE_PARENTS and not str(e.get("stage", "")).startswith("estimate › "):
            t = float(e["t"])
            if any(a <= t <= b and int(e.get("depth", 0)) > d for a, b, d in iv):
                e = dict(e, stage="estimate › " + str(e["stage"]))
        out.append(e)
    return out


def aggregate(events: list, meta: dict, wall_s: Optional[float] = None) -> list[dict]:
    """One row per (stage, candidate): calls, inclusive and own seconds, layers, the summed extras."""
    events = relabel_estimates(events)
    first = next((e for e in events if e.get("stage") in ("slice: mesh planes", "slice: design sections")), None)
    rows: dict = {}
    per_cand = meta.get("kind") == "optimize"
    for e in events:
        key = (e["stage"], e.get("cand", "-") if per_cand else "-")
        r = rows.get(key)
        if r is None:
            r = rows[key] = {"calls": 0, "seconds": 0.0, "self_seconds": 0.0, "open_calls": 0, "stage_layers": 0,
                             "extra": {}}
        r["calls"] += 1
        r["seconds"] += float(e.get("s", 0.0))
        r["self_seconds"] += float(e.get("self_s", 0.0))
        r["open_calls"] += 1 if e.get("open") else 0
        r["stage_layers"] += int(e.get("layers") or 0)
        for k in ("exact_pair_tests", "exact_pair_s", "pairs_all", "pairs_kept", "layers_resliced", "layers_changed",
                  "layers_recomputed", "layers_reused", "bodies", "tracks", "paths", "columns"):
            v = e.get(k)
            if isinstance(v, (int, float)):
                r["extra"][k] = round(r["extra"].get(k, 0) + v, 6)
        if e.get("stage") == _RESLICE and e.get("layers_changed") is None:
            r["extra"]["reslices_unmatched"] = r["extra"].get("reslices_unmatched", 0) + 1
        if e.get("stage") == _COMPARE and e.get("caller"):
            c = r["extra"].setdefault("callers", {})
            c[e["caller"]] = c.get(e["caller"], 0) + 1
        if e.get("bodies") is not None:
            r["extra"]["bodies_max"] = max(r["extra"].get("bodies_max", 0), int(e["bodies"]))
    out = []
    for (stage, cand), r in sorted(rows.items(), key=lambda kv: -kv[1]["seconds"]):
        out.append({"run_id": meta.get("run_id"), "model": meta.get("model"), "preset": meta.get("preset"),
                    "size": meta.get("size"), "kind": meta.get("kind"), "stage": stage,
                    "group": ("estimate" if stage.startswith("estimate › ") else
                              GROUP.get(stage, "optimizer" if stage.startswith("operator:") else
                                        ("optimizer" if stage == _RESLICE else "?"))),
                    "candidate": cand, "calls": r["calls"], "seconds": round(r["seconds"], 4),
                    "self_seconds": round(r["self_seconds"], 4), "open_calls": r["open_calls"],
                    "real_layers": first.get("layers") if first else None,
                    "pieces_med": first.get("pieces_med") if first else None,
                    "pieces_max": first.get("pieces_max") if first else None,
                    "stage_layers": r["stage_layers"], "extra": json.dumps(r["extra"], sort_keys=True)})
    if wall_s is not None:
        out.append({"run_id": meta.get("run_id"), "model": meta.get("model"), "preset": meta.get("preset"),
                    "size": meta.get("size"), "kind": meta.get("kind"), "stage": "run: wall (ruler open)",
                    "group": "run", "candidate": "-", "calls": 1, "seconds": round(wall_s, 4),
                    "self_seconds": round(wall_s - sum(float(e.get("s", 0)) for e in events if e.get("depth") == 0),
                                          4),
                    "open_calls": 0, "real_layers": first.get("layers") if first else None,
                    "pieces_med": first.get("pieces_med") if first else None,
                    "pieces_max": first.get("pieces_max") if first else None, "stage_layers": 0, "extra": "{}"})
    return out


def write_rows(out: Path, events: list, meta: dict, wall_s: Optional[float] = None) -> Path:
    rows = aggregate(events, meta, wall_s)
    tmp = out / "rows.csv.tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=ROW_FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out / "rows.csv")
    return out / "rows.csv"


def _wall_of_events(events: list) -> Optional[float]:
    """The run's length from its events (the last end), for a run whose rows lost their wall row."""
    return max((float(e["t"]) + float(e["s"]) for e in events), default=None)


def read_events(run_dir: Path) -> list[dict]:
    p = Path(run_dir) / "events.jsonl"
    out = []
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass                                  # (a line cut by a kill)
    return out


# --------------------------------------------------------------------------------------------- one run
def profile_for(preset: str):
    from ajslice.model import ProcessProfile
    if preset == "300":
        return ProcessProfile.from_nozzle(300, user_supplied=tuple(USER_300), **USER_300)
    return ProcessProfile.from_nozzle(preset)


def slice_argv(spec: dict, out_dir: Path) -> list[str]:
    """The command line of the plain slice (the CLI's `slice`, run in this process)."""
    argv = ["slice", str(spec["model"])]
    if spec.get("height_um") is not None:
        argv += ["--height", f"{float(spec['height_um']):g}"]
    elif spec.get("scale") is not None:
        argv += ["--scale", f"{float(spec['scale']):g}"]
    if spec["preset"] == "300":
        argv += ["--nozzle", "300", "--crit", "40", "--layer", "2", "--droplet", "30"]
    else:
        argv += ["--nozzle", spec["preset"]]
    argv += ["--out", str(out_dir), "--overwrite"]
    return argv


def _wkb_layers(layers) -> list[dict]:
    import shapely
    return [{"k": int(L.k), "z_mm": float(L.z_mm), "polygons_wkb": [shapely.to_wkb(p) for p in L.polygons]}
            for L in layers]


def _stack_wkb(stack) -> list[dict]:
    import shapely
    out = []
    for k, (g, z) in enumerate(zip(stack.sections, stack.z_mm)):
        out.append({"k": k, "z_mm": float(z), "section_wkb": None if g is None else shapely.to_wkb(g)})
    return out


def _pillars(stack) -> list:
    out = []
    for p in getattr(stack, "pillars", None) or []:
        try:
            out.append({k: v for k, v in vars(p).items() if isinstance(v, (int, float, str, list, tuple))})
        except TypeError:
            out.append(repr(p))
    return out


class _BenchySaver:
    """Keeps every design the optimizer scores (its stack and its slice, per layer) as it is scored — so a run
    stopped at its limit still leaves them; and at the end every design offered with its record and files."""

    def __init__(self, out: Path):
        self.out = out / "scored"
        self.out.mkdir(parents=True, exist_ok=True)

    def __call__(self, orig, st, result, m, cand: str, i: int) -> None:
        import pickle
        from ajslice.optimize.metrics import metrics_dict
        rec = {"i": i, "candidate_label": cand, "design_name": (st.meta or {}).get("candidate"),
               "n_layers": int(st.n_layers), "metrics": metrics_dict(m),
               "fail_layers": getattr(m, "fail_layers", None), "pillars": _pillars(st),
               "design_sections": _stack_wkb(st),
               "slice_layers": _wkb_layers(result.plan.layers) if result is not None else None,
               "note": "per-layer polygons as WKB (mm); design_sections = the scored stack, slice_layers = its own "
                       "slice (plan.layers). Derived from a third-party model: scratch only, never committed."}
        slug = re.sub(r"[^A-Za-z0-9]+", "_", str(rec["design_name"] or cand))[:60]
        with open(self.out / f"{i:03d}_{slug}.pkl", "wb") as fh:
            pickle.dump(rec, fh, protocol=pickle.HIGHEST_PROTOCOL)

    def repair(self, st_in, res_in, out, cand: str, i: int) -> None:
        """Every repair attempt (`repair_until_printable`): the design before and after, both slices' FAIL layers,
        and the repaired design's own slice per layer — offered or not."""
        import pickle
        from ajslice.optimize.repair import fail_layers
        d = self.out.parent / "repairs"
        d.mkdir(parents=True, exist_ok=True)
        st2, reps, res2 = out
        rec = {"i": i, "candidate_label": cand, "changed": st2 is not st_in,
               "fail_layers_before": fail_layers(res_in) if res_in is not None else None,
               "fail_layers_after": fail_layers(res2) if res2 is not None else None,
               "reports": [{"op": r.op, "summary": r.summary, "params": r.params, "details": r.details}
                           for r in reps or []],
               "design_in": _stack_wkb(st_in) if st_in is not None else None,
               "design_out": _stack_wkb(st2) if st2 is not st_in else "same as design_in",
               "slice_out": _wkb_layers(res2.plan.layers) if res2 is not None else None,
               "note": "a repair attempt of the optimizer (WKB, mm). Derived from a third-party model: scratch only."}
        slug = re.sub(r"[^A-Za-z0-9]+", "_", cand)[:50]
        with open(d / f"{i:03d}_{slug}.pkl", "wb") as fh:
            pickle.dump(rec, fh, protocol=pickle.HIGHEST_PROTOCOL)


def meta_of(spec: dict) -> dict:
    return dict(run_id=spec["run_id"], model=Path(spec["model"]).name, preset=spec["preset"],
                size=(f"{float(spec['height_um']):g} um" if spec.get("height_um") is not None else
                      f"x{float(spec.get('scale', 1.0)):g}"), kind=spec["kind"])


def run_one(spec: dict) -> int:
    out = Path(spec["out"])
    out.mkdir(parents=True, exist_ok=True)
    meta = meta_of(spec)
    (out / "spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    saver = _BenchySaver(out) if spec.get("save") == "benchy" and spec["kind"] == "optimize" else None
    prof_ = None
    if spec.get("cprofile"):
        import cProfile
        prof_ = cProfile.Profile()
    R = Ruler(out, meta, on_compare=saver, on_repair=saver.repair if saver is not None else None)

    def on_term(signum, _frame):
        R.close_open()
        R.close()
        (out / "stopped.txt").write_text(f"stopped by signal {signum} at {time.perf_counter() - R.t_start:.1f} s "
                                         "of the ruler's run (the time limit)\n", encoding="utf-8")
        os._exit(124)
    signal.signal(signal.SIGTERM, on_term)
    rc = 0
    result_info: dict = {}
    with R:
        if prof_ is not None:
            prof_.enable()
        t0 = time.perf_counter()
        if spec["kind"] == "slice":
            from ajslice import cli
            rc = int(cli.main(slice_argv(spec, out / "slice_out")) or 0)
            res = R.captured.get("slice_result")
            if res is not None:
                n, med, mx = _pieces(res.plan.layers)
                c = res.layer_status_counts()
                result_info = dict(layers=n, pieces_med=med, pieces_max=mx, status=dict(c),
                                   columns=len(res.plan.columns), paths=len(res.plan.paths))
                if spec.get("save") == "benchy":
                    import pickle
                    with open(out / "slice_layers.pkl", "wb") as fh:
                        pickle.dump({"layers": _wkb_layers(res.plan.layers), "status": dict(c),
                                     "flags": [(f.severity.value, f.code, f.k, f.message) for f in res.plan.flags],
                                     "note": "per-layer polygons as WKB (mm), plan.layers of the plain slice. "
                                             "Derived from a third-party model: scratch only."}, fh,
                                    protocol=pickle.HIGHEST_PROTOCOL)
        else:
            from ajslice.io.stl import load_mesh
            from ajslice.optimize import candidates as C
            from ajslice.optimize.worker import run_task
            prof = profile_for(spec["preset"])
            mesh = load_mesh(Path(spec["model"]))
            prm = dict(intent=spec.get("intent", "preserve"), target_height_mm=float(spec["height_um"]) / 1000.0,
                       max_width_mm=float(spec.get("max_width_um", 8000.0)) / 1000.0,
                       allow_removal=bool(spec.get("allow_removal", False)))

            def progress(ev):
                R.set_candidate(ev)
                if spec.get("console"):
                    pct = "" if ev.fraction is None else f"{100 * ev.fraction:3.0f} % "
                    print(f"[optimize] {pct}{ev.message}", file=sys.stderr, flush=True)
            task = run_task(C, mesh, prof, prm, Path(spec["model"]).stem, progress=progress)
            raw = task["raw"]
            R.cand = "after the run"
            result_info = dict(candidates=[c.name for c in raw], fail_layers=task["fail_layers"],
                               notes=list(getattr(raw, "notes", []) or []),
                               skipped=[{k: v for k, v in s.items() if isinstance(v, (str, int, float, bool, list))}
                                        for s in (getattr(raw, "skipped", None) or []) if isinstance(s, dict)],
                               original=getattr(raw, "original", None))
            if saver is not None:
                _save_designs(out, raw, task)
        result_info["seconds"] = round(time.perf_counter() - t0, 3)
        if prof_ is not None:
            prof_.disable()
    if prof_ is not None:
        import io
        import pstats
        s = io.StringIO()
        st_ = pstats.Stats(prof_, stream=s)
        st_.sort_stats("cumulative").print_stats(60)
        st_.sort_stats("tottime").print_stats(40)
        (out / "cprofile.txt").write_text(s.getvalue(), encoding="utf-8")
    result_info["rc"] = rc
    result_info["compare_reads"] = R.summary_reads()
    (out / "result.json").write_text(json.dumps(result_info, indent=1, default=str), encoding="utf-8")
    (out / "done").write_text("ok\n", encoding="utf-8")
    return rc


def _save_designs(out: Path, raw, task: dict) -> None:
    """Every design offered (record + files + per-layer polygons) and the whole result as the app receives it."""
    import pickle
    from ajslice.optimize.candidates import _slug, candidate_record, save_candidate
    from ajslice.optimize.worker import dumps_result
    d = out / "designs"
    d.mkdir(parents=True, exist_ok=True)
    recs = []
    for i, c in enumerate(list(raw), 1):
        folder = d / f"{i}_{_slug(c.name)}"
        rec = candidate_record(c)
        rec["rank"] = i
        try:
            rec["files"] = {k: str(v) for k, v in save_candidate(c, folder, overwrite=True).items()}
        except Exception as exc:                       # (a refused design: its record still kept)
            rec["files"] = {}
            rec["refused"] = f"{exc.__class__.__name__}: {exc}"
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "layers.pkl", "wb") as fh:
            pickle.dump({"design_sections": _stack_wkb(c.stack), "pillars": _pillars(c.stack),
                         "slice_layers": _wkb_layers(c.result.plan.layers) if c.result is not None else None},
                        fh, protocol=pickle.HIGHEST_PROTOCOL)
        recs.append(rec)
    cl = getattr(raw, "closest", None)
    if cl is not None:
        with open(d / "closest_attempt_layers.pkl", "wb") as fh:
            pickle.dump({"name": cl.name, "meta": {k: v for k, v in (cl.stack.meta or {}).items()
                                                   if isinstance(v, (str, int, float, bool, list, dict))},
                         "design_sections": _stack_wkb(cl.stack),
                         "slice_layers": _wkb_layers(cl.result.plan.layers) if cl.result is not None else None},
                        fh, protocol=pickle.HIGHEST_PROTOCOL)
    (d / "records.json").write_text(json.dumps(recs, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    try:
        (out / "result_as_app.pkl").write_bytes(dumps_result(task))
    except Exception as exc:
        (out / "result_as_app.err").write_text(f"{exc.__class__.__name__}: {exc}\n", encoding="utf-8")


# --------------------------------------------------------------------------------------------- campaign
def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        # Avoid os.kill(pid, 0) on Windows (sends CTRL_C_EVENT to console group)
        handle = kernel32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return ctypes.get_last_error() == 5
        try:
            code = wintypes.DWORD()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return code.value == 259
            return True
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _claim(rd: Path) -> bool:
    rd.mkdir(parents=True, exist_ok=True)
    cp = rd / "claim"
    for _ in range(2):
        try:
            fd = os.open(cp, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                pid = int(json.loads(cp.read_text() or "{}").get("pid", 0))
            except (OSError, ValueError):
                pid = 0
            if pid and not _alive(pid):
                cp.unlink(missing_ok=True)
                continue
            return False
        with os.fdopen(fd, "w") as fh:
            json.dump({"pid": os.getpid()}, fh)
        return True
    return False


def campaign(plan: list, out: Path, wrap: list, workers: int = 1) -> None:
    """Every run of the plan whose folder has no `done` (resumable; a killed run is started again from scratch:
    its folder is cleared first)."""
    import shutil

    def one(spec: dict) -> None:
        rd = out / spec["run_id"]
        if (rd / "done").is_file() or not _claim(rd):
            return
        for p in rd.iterdir():                          # a run left half-done is run again whole
            if p.name != "claim":
                shutil.rmtree(p) if p.is_dir() else p.unlink()
        spec = dict(spec, out=str(rd))
        sp = rd / "spec.json"
        sp.write_text(json.dumps(spec, indent=1), encoding="utf-8")
        lim = int(spec.get("limit_s", 900))
        cmd = wrap + ["timeout", "-s", "TERM", "-k", "30", str(lim), sys.executable, str(Path(__file__).resolve()),
                      "one", "--spec", str(sp)]
        env = dict(os.environ, PYTHONPATH=str(REPO), QT_QPA_PLATFORM="offscreen")
        t0 = time.time()
        with open(rd / "console.log", "w", encoding="utf-8") as fh:
            fh.write(" ".join(shlex.quote(c) for c in cmd) + "\n")
            fh.flush()
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(REPO))
        info = {"rc": rc, "wall_s_incl_lock_wait": round(time.time() - t0, 1), "limit_s": lim,
                "stopped_at_limit": rc == 124}
        (rd / "campaign.json").write_text(json.dumps(info) + "\n", encoding="utf-8")
        if not (rd / "done").is_file():
            if not (rd / "rows.csv").is_file():          # (a run killed hard: its rows from its events)
                write_rows(rd, read_events(rd), meta_of(spec), _wall_of_events(read_events(rd)))
            (rd / "done").write_text(f"ended rc={rc}\n", encoding="utf-8")
        (rd / "claim").unlink(missing_ok=True)

    if workers <= 1:
        for s in plan:
            one(s)
        return
    import queue
    q: "queue.Queue" = queue.Queue()
    for s in plan:
        q.put(s)

    def worker():
        while True:
            try:
                s = q.get_nowait()
            except queue.Empty:
                return
            one(s)
    ts = [threading.Thread(target=worker) for _ in range(workers)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


# --------------------------------------------------------------------------------------------- the wave-1 plans
TEST_INPUTS = Path("/mnt/user-data/uploads/Claude-PhD-Agentic-Workflow/tools/ajslice/test_inputs")
PRESETS_2 = ("300", "300-LFP")
#: run list item 1: 20 synthetic models over fixtures/synthetic* (folder, file stem, height µm or None = native)
SYNTH_20 = [("synthetic", "SYNTH_cyl_tilt30_d60_h400", None), ("synthetic", "SYNTH_cyl_oblique60_d60_h400", None),
            ("synthetic", "SYNTH_strut_drop_lean45_h100", None), ("synthetic", "SYNTH_bowl30_w50_h100", None),
            ("synthetic", "SYNTH_wall_w100_l1000_h100", None), ("synthetic", "SYNTH_minscale_two_prisms", None),
            ("synthetic_mm", "SYNTH_mm_hooks", None), ("synthetic_mm", "SYNTH_mm_bar_posts", None),
            ("synthetic_qa4", "SYNTH_qa4_chain4", None), ("synthetic_qa4", "SYNTH_qa4_eye_pin", None),
            ("synthetic_qa4", "SYNTH_qa4_held_hooked", None), ("synthetic_qa4", "SYNTH_qa4_pattern", None),
            ("synthetic_v160", "SYNTH_v160_arch", 300), ("synthetic_v160", "SYNTH_v160_table", 300),
            ("synthetic_v160", "SYNTH_v160_mug", 400), ("synthetic_v160", "SYNTH_v160_gear", 200),
            ("synthetic_v160", "SYNTH_v160_frustum_out41", None), ("synthetic_v160", "SYNTH_v160_tee", None),
            ("synthetic_v170", "SYNTH_v170_ball_socket", None), ("synthetic_v170", "SYNTH_v170_tilted_bore", None)]
#: run list item 2: 8 linked models with the optimizer at ×1 (7 of kit/joint_scorecard.py's 24, and "chain3_flat":
#: not one of the 24 by that name — taken as SYNTH_v160_chain3 at 300 µm, the three rings that lie flat [VERIFY])
LINKED_8 = [("synthetic_v170", "SYNTH_v170_kr_base", 300), ("synthetic_v170", "SYNTH_v170_kr_vwidth300", 300),
            ("synthetic_v170", "SYNTH_v170_kr_wire55", 300), ("synthetic_v170", "SYNTH_v170_two_wires_one_loop", 300),
            ("synthetic_v170", "SYNTH_v170_tilt90", 260), ("synthetic_v170", "SYNTH_v170_hooked", 300),
            ("synthetic_v170", "SYNTH_v170_neighbours40", 300), ("synthetic_v160", "SYNTH_v160_chain3", 300)]


def wave1_plans() -> dict[str, list]:
    """The run lists of the brief (C0.md, items 1–6) as campaign plans."""
    fx = REPO / "fixtures"

    def sp(rid, kind, model, h, preset, lim, **kw):
        d = {"run_id": rid, "kind": kind, "model": str(model), "preset": preset, "limit_s": lim, **kw}
        if h is None:
            d["scale"] = 1.0
        else:
            d["height_um"] = h
        return d
    plans: dict[str, list] = {}
    plans["synth"] = [sp(f"{stem}__{p}", "slice", fx / d / f"{stem}.stl", h, p, 600)
                      for d, stem, h in SYNTH_20 for p in PRESETS_2]
    plans["linked"] = [sp(f"{stem}__x1__{p}", "optimize", fx / d / f"{stem}.stl", h, p, 480, console=True)
                       for d, stem, h in LINKED_8 for p in PRESETS_2]
    plans["eiffel"] = [sp(f"eiffel_750__{p}", "slice", fx / "optimizer" / "synthetic" / "SYNTH_truss_tower.stl", 750, p, 900) for p in PRESETS_2]
    plans["m"] = [sp("SYNTH_v170_chain3_tilt20__x1.5__300-LFP", "optimize", fx / "synthetic_v170" /
                     "SYNTH_v170_chain3_tilt20.stl", 450, "300-LFP", 600, console=True)]
    plans["mike"] = [sp(f"{stem}_{h}__{p}", "slice", TEST_INPUTS / f"{stem}.stl", h, p, 300)
                     for stem, h in (("UniversalCableHolder_3_slots", 300), ("trashbin", 500)) for p in PRESETS_2]
    plans["benchy"] = [sp(f"benchy_slice_{p}", "slice", TEST_INPUTS / "3DBenchy.stl", 500, p, 900, save="benchy")
                       for p in PRESETS_2] + \
        [sp("benchy_opt_300", "optimize", TEST_INPUTS / "3DBenchy.stl", 500, "300", 2400, save="benchy", console=True,
            intent="preserve", max_width_um=8000, allow_removal=False)]
    plans["cprofile"] = [sp("cprofile_benchy_slice_300", "slice", TEST_INPUTS / "3DBenchy.stl", 500, "300", 900,
                            cprofile=True),
                         sp("cprofile_kr_base_x1_300", "optimize", fx / "synthetic_v170" / "SYNTH_v170_kr_base.stl",
                            300, "300", 600, cprofile=True),
                         # (added after the first tables: the LISP writer took 11 s on this 500-path slice)
                         sp("cprofile_frustum_out41_300", "slice", fx / "synthetic_v160" /
                            "SYNTH_v160_frustum_out41.stl", None, "300", 600, cprofile=True)]
    return plans


# --------------------------------------------------------------------------------------------- tables
def load_run(rd: Path) -> Optional[dict]:
    rd = Path(rd)
    if not (rd / "rows.csv").is_file():
        return None
    rows0 = list(csv.DictReader(open(rd / "rows.csv", encoding="utf-8")))
    spec = json.loads((rd / "spec.json").read_text(encoding="utf-8"))
    w0 = next((float(r["seconds"]) for r in rows0 if r["stage"] == "run: wall (ruler open)"), None)
    if w0 is None:
        st = rd / "stopped.txt"
        m = re.search(r"at ([0-9.]+) s", st.read_text()) if st.is_file() else None
        w0 = float(m.group(1)) if m else _wall_of_events(read_events(rd))
    rows = [{k: ("" if v is None else str(v)) for k, v in r.items()}
            for r in aggregate(read_events(rd), meta_of(spec), w0)]
    res = json.loads((rd / "result.json").read_text(encoding="utf-8")) if (rd / "result.json").is_file() else {}
    camp = json.loads((rd / "campaign.json").read_text(encoding="utf-8")) if (rd / "campaign.json").is_file() else {}
    reads = json.loads((rd / "compare_reads.json").read_text(encoding="utf-8")) \
        if (rd / "compare_reads.json").is_file() else {}
    wall = next((float(r["seconds"]) for r in rows if r["stage"] == "run: wall (ruler open)"), None)
    return {"dir": rd, "rows": rows, "spec": spec, "result": res, "campaign": camp, "reads": reads, "wall": wall,
            "stopped": (rd / "stopped.txt").is_file(), "events": read_events(rd)}


def _by_stage(run: dict) -> dict:
    out: dict = {}
    for r in run["rows"]:
        if r["stage"] == "run: wall (ruler open)":
            continue
        d = out.setdefault(r["stage"], {"calls": 0, "s": 0.0, "self": 0.0, "group": r["group"], "extra": {}})
        d["calls"] += int(r["calls"])
        d["s"] += float(r["seconds"])
        d["self"] += float(r["self_seconds"])
        for k, v in json.loads(r["extra"] or "{}").items():
            if isinstance(v, (int, float)):
                d["extra"][k] = d["extra"].get(k, 0) + v
    return out


def _q(vals: list) -> str:
    if not vals:
        return "—"
    v = sorted(vals)
    med = statistics.median(v)
    return f"{med:.3g} [{v[0]:.3g}–{v[-1]:.3g}]"


def tables(runs: list) -> dict:
    """The numbers of RULER_WAVE1.md from finished runs (ours): per kind, each stage's own seconds, calls and share
    of the run (median [min–max] over the runs), the top five by own seconds, compare's split and reads, the repair's
    re-slices, the pairwise loops."""
    out: dict = {}
    for kind in ("slice", "optimize"):
        rs = [r for r in runs if r["spec"]["kind"] == kind and r["wall"]]
        if not rs:
            continue
        stages: dict = {}
        for r in rs:
            for st, d in _by_stage(r).items():
                e = stages.setdefault(st, {"group": d["group"], "runs": 0, "calls": 0, "s": 0.0, "self": 0.0,
                                           "share": [], "self_s": []})
                e["runs"] += 1
                e["calls"] += d["calls"]
                e["s"] += d["s"]
                e["self"] += d["self"]
                e["share"].append(d["self"] / r["wall"])
                e["self_s"].append(d["self"])
        tot = sum(r["wall"] for r in rs)
        outside = sum(next((float(x["self_seconds"]) for x in r["rows"] if x["stage"] == "run: wall (ruler open)"),
                           0.0) for r in rs)
        table = []
        for st, e in sorted(stages.items(), key=lambda kv: -kv[1]["self"]):
            table.append({"stage": st, "group": e["group"], "runs": e["runs"], "calls": e["calls"],
                          "seconds": round(e["s"], 2), "self_seconds": round(e["self"], 2),
                          "share_of_all": round(e["self"] / tot, 4) if tot else None,
                          "self_s_per_run": _q(e["self_s"]), "share_per_run": _q([100 * x for x in e["share"]])})
        excl = ("pipeline", "run", "helper", "ruler", "estimate")
        top = [t for t in table if t["group"] not in excl and not t["stage"].endswith("(parent)")][:5]
        out[kind] = {"runs": len(rs), "wall_s": round(tot, 1), "outside_any_stage_s": round(outside, 1),
                     "table": table, "top5": top}
    # compare
    comp = {"runs": 0, "calls": 0, "s": 0.0, "parts": {}, "reads": {}, "readers": {}, "callers": {}}
    parts = {"exact overlap": ("compare: exact overlap", "compare: exact volumes"),
             "voxel frame": ("compare: voxel frame", "compare: voxelize"),
             "top silhouette": ("compare: top silhouette raster", "compare: raster size"),
             "surface distance": ("compare: surface distance",), "elements": ("compare: elements",),
             "deviation (as printed)": ("compare: deviation (as printed)",),
             "result scores": ("compare: result scores (coverage, time)",)}
    for r in runs:
        bs = _by_stage(r)
        c = bs.get(_COMPARE)
        if not c:
            continue
        comp["runs"] += 1
        comp["calls"] += c["calls"]
        comp["s"] += c["s"]
        for p_, sts in parts.items():                  # (only the calls made inside a compare)
            comp["parts"][p_] = comp["parts"].get(p_, 0.0) + sum(
                float(e["s"]) for e in r["events"] if e.get("parent") == _COMPARE and e["stage"] in sts)
        for k, v in (r["reads"].get("summary") or {}).get("read_part", {}).items():
            comp["reads"][k] = comp["reads"].get(k, 0) + v
        for k, v in (r["reads"].get("summary") or {}).get("readers", {}).items():
            comp["readers"].setdefault(k, set()).update(v)
        for row in r["rows"]:
            if row["stage"] == _COMPARE:
                for k, v in json.loads(row["extra"]).get("callers", {}).items():
                    comp["callers"][k] = comp["callers"].get(k, 0) + v
    comp["readers"] = {k: sorted(v) for k, v in comp["readers"].items()}
    comp["own_s"] = comp["s"] - sum(comp["parts"].values())
    out["compare"] = comp
    # repair
    rep = []
    for r in runs:
        bs = _by_stage(r)
        if _REPAIR not in bs and _RESLICE not in bs:
            continue
        rs_ = bs.get(_RESLICE, {"calls": 0, "s": 0.0, "extra": {}})
        rep.append({"run": r["spec"]["run_id"], "wall_s": r["wall"], "repair_s": round(bs.get(_REPAIR, {}).get("s", 0.0), 2),
                    "repair_calls": bs.get(_REPAIR, {}).get("calls", 0),
                    "rounds": bs.get("repair: round (find additions)", {}).get("calls", 0),
                    "round_s": round(bs.get("repair: round (find additions)", {}).get("s", 0.0), 2),
                    "reslices": rs_["calls"], "reslice_s": round(rs_["s"], 2),
                    "layers_resliced": rs_["extra"].get("layers_resliced", 0),
                    "layers_changed": rs_["extra"].get("layers_changed", 0),
                    "layers_recomputed": rs_["extra"].get("layers_recomputed", 0),
                    "reslices_unmatched": rs_["extra"].get("reslices_unmatched", 0),
                    "open": bool(r["stopped"])})
    out["repair"] = rep
    # pairwise
    pw: dict = {}
    for r in runs:
        for st, d in _by_stage(r).items():
            if d["group"] != "pairwise":
                continue
            e = pw.setdefault(st, {"runs": 0, "calls": 0, "s": 0.0, "exact_pair_tests": 0, "exact_pair_s": 0.0,
                                   "pairs_all": 0, "bodies_max": 0})
            e["runs"] += 1
            e["calls"] += d["calls"]
            e["s"] += d["s"]
            for k in ("exact_pair_tests", "exact_pair_s", "pairs_all"):
                e[k] += d["extra"].get(k, 0)
            e["bodies_max"] = max(e["bodies_max"], int(d["extra"].get("bodies_max", 0) or 0))
    out["pairwise"] = pw
    return out


#: the optimizer's top stages: open for the whole run, their own seconds are said apart (not under a candidate)
RUN_PARENTS = ("optimizer: run_task (parent)", "optimizer: optimize (parent)")


def pass_labels(events: list) -> list:
    """The candidate labels with the optimizer's pass ("p2 · 01/9 …", "p2 · load"): `candidates.optimize` runs
    `_optimize` a second time (the rooms as they are, the 1.5 route) when the first gives no design; a new pass starts
    where "load" comes again after numbered candidates, or where the candidate number goes down.  Events are in the
    order they ended."""
    out, last, p, numbered = [], None, 1, False
    for e in events:
        c = str(e.get("cand", "-"))
        m = re.match(r"(\d+)/\d+ ", c)
        if c == "load" and numbered:
            p, last, numbered = p + 1, None, False
        if m:
            i = int(m.group(1))
            if last is not None and i < last:
                p += 1
            last, numbered = i, True
        if c not in ("-", "after the run"):
            c = f"p{p} · {c}"
        out.append(dict(e, cand=c))
    return out


def per_candidate(run: dict) -> list:
    """An optimizer run by candidate (the progress' "candidate i/N (name)", with its pass): own seconds of every
    listed stage in it, repair rounds, re-slices, layers re-sliced / changed, compare calls.  The run's top stages
    (`RUN_PARENTS`) are one entry of their own."""
    acc: dict = {}
    for e in pass_labels(run["events"]):
        c = e.get("cand", "-")
        if e["stage"] in RUN_PARENTS:
            c = "(the optimizer's own code outside the listed stages)"
        d = acc.setdefault(c, {"cand": c, "self_s": 0.0, "first_t": e.get("t", 0.0), "rounds": 0, "reslices": 0,
                               "reslice_s": 0.0, "layers_resliced": 0, "layers_changed": 0, "compares": 0,
                               "compare_s": 0.0, "slices": 0, "slice_s": 0.0, "operators": {}})
        d["self_s"] += float(e.get("self_s", 0.0))
        d["first_t"] = min(d["first_t"], e.get("t", 0.0))
        st = e["stage"]
        if st == "repair: round (find additions)":
            d["rounds"] += 1
        elif st == _RESLICE:
            d["reslices"] += 1
            d["reslice_s"] += float(e["s"])
            d["layers_resliced"] += int(e.get("layers_resliced") or 0)
            d["layers_changed"] += int(e.get("layers_changed") or 0)
        elif st == _COMPARE:
            d["compares"] += 1
            d["compare_s"] += float(e["s"])
        elif st == "pipeline: slice_sections":
            d["slices"] += 1
            d["slice_s"] += float(e["s"])
        elif st.startswith("operator: "):
            d["operators"][st[10:]] = round(d["operators"].get(st[10:], 0.0) + float(e["s"]), 2)
    return sorted(acc.values(), key=lambda d: d["first_t"])


# --------------------------------------------------------------------------------------------- main
def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(prog="ruler.py", description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("one")
    p.add_argument("--spec", required=True)
    p = sub.add_parser("campaign")
    p.add_argument("--plan", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--wrap", default="")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--only", nargs="*", default=None, help="run ids (glob) to run")
    p = sub.add_parser("rows")
    p.add_argument("run_dir")
    p = sub.add_parser("table", help="the wave-1 numbers (JSON) over finished run folders")
    p.add_argument("dirs", nargs="+", help="campaign folders (each holds run folders) or run folders")
    p.add_argument("--out", required=True)
    p = sub.add_parser("plans", help="write the wave-1 plans (one JSON file per run list) into a folder")
    p.add_argument("out")
    a = ap.parse_args(argv)
    if a.cmd == "table":
        runs = []
        for d in a.dirs:
            d = Path(d)
            cands = [d] if (d / "spec.json").is_file() else sorted(x for x in d.iterdir() if x.is_dir())
            for rd in cands:
                r = load_run(rd)
                if r is not None:
                    runs.append(r)
        t = tables(runs)
        t["per_run"] = [{"run": r["spec"]["run_id"], "kind": r["spec"]["kind"], "wall_s": r["wall"],
                         "stopped": r["stopped"], "result": {k: v for k, v in r["result"].items()
                                                             if k in ("layers", "pieces_med", "pieces_max", "status",
                                                                      "candidates", "fail_layers", "rc", "seconds")},
                         "candidates": per_candidate(r) if r["spec"]["kind"] == "optimize" else None}
                        for r in runs]
        Path(a.out).write_text(json.dumps(t, indent=1, default=str), encoding="utf-8")
        print(a.out, len(runs), "runs")
        return 0
    if a.cmd == "plans":
        o = Path(a.out)
        o.mkdir(parents=True, exist_ok=True)
        for k, v in wave1_plans().items():
            (o / f"{k}.json").write_text(json.dumps(v, indent=1) + "\n", encoding="utf-8")
            print(o / f"{k}.json", len(v))
        return 0
    if a.cmd == "one":
        return run_one(json.loads(Path(a.spec).read_text(encoding="utf-8")))
    if a.cmd == "campaign":
        import fnmatch
        plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
        if a.only:
            plan = [s for s in plan if any(fnmatch.fnmatch(s["run_id"], g) for g in a.only)]
        campaign(plan, Path(a.out), shlex.split(a.wrap), a.workers)
        return 0
    if a.cmd == "rows":
        rd = Path(a.run_dir)
        spec = json.loads((rd / "spec.json").read_text(encoding="utf-8"))
        print(write_rows(rd, read_events(rd), meta_of(spec)))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
