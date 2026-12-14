"""
ajslice.batch — batch runs (v1.1 F): `ajslice batch` and the app's *Batch…*.

A folder or a list of STLs runs through `slice` or `optimize --intent …` with ONE active process profile and one
envelope.  Each file is its own job in its own process (a plain subprocess of the ajslice CLI), so a crash, a timeout
or an out-of-memory kill fails that file, not the batch.  One job at a time by default (2 CPUs).

Output folder (never an input folder):
  batch_state.json     what ran with which settings, each file's result; a re-run skips the finished files
                       (unless --force) and re-runs the rest (a cancelled / timed-out / crashed job, a changed file)
  batch_summary.csv    one row per file: verdict, FAIL / WARN / OK layers, features, print time (ours), the best
  batch_summary.html   candidate and its scores (optimize) or the plain reason when there is none, time taken
  <file>/              only with --export: that file's usual outputs (+ its pending print record)

Without --export each job writes into a private temporary folder that is deleted when the job ends; nothing per file
is kept.  The input files and their folders are never written to.  Qt-free.
"""
from __future__ import annotations

import csv
import datetime as dt
import functools
import hashlib
import html
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

#: what trimesh reads as a mesh (the CLI's `slice` loads any of them).  v1.6: 3MF is not picked up from a
#: folder — no reader is shipped for it; the folder's notes say so with the app's own sentence
MESH_SUFFIXES = (".stl", ".obj", ".ply", ".off", ".glb", ".gltf")
NO_3MF_TEXT = "3MF is not supported yet: export an STL"
PROJECT_SUFFIX = ".ajslice"
STATE_NAME = "batch_state.json"
SUMMARY_CSV = "batch_summary.csv"
SUMMARY_HTML = "batch_summary.html"
STATE_SCHEMA = "ajslice.batch_state/1"
#: per-job timeout, s [ASSUMED]: a slice of a sized model takes seconds to minutes, the optimizer's own watchdog is
#: 180 s per chain (v1.0); 30 min leaves room for both on a slow laptop.  --timeout 0 = none.
DEFAULT_TIMEOUT_S = 1800.0
#: a job in one of these states is finished: a re-run skips it unless --force (an error is deterministic — the file
#: does not load, or is above the confirmation limit — so it is not retried either)
FINISHED = ("done", "error")
POLL_S = 0.2

#: batch / slice profile flag (argparse dest) → ProcessProfile field
PROFILE_FIELDS = {"droplet": "arc_diameter_um", "layer": "layer_height_um", "crit": "critical_angle_deg",
                  "min_trace": "min_trace_um", "clearance": "clearance_um",
                  "leaning_clearance": "leaning_clearance_um", "pillar_max": "pillar_max_diam_um",
                  "speed": "scan_speed_mm_s", "focus": "focus_ratio", "sweep": "arc_sweep_deg",
                  "pillar_drop": "pillar_drop_um", "wall_layer": "path_layer_um", "fill_layer": "fill_layer_um",
                  "lean_step": "max_lean_step_um", "rapid": "rapid_speed_mm_s", "shutter_s": "shutter_cycle_s"}
#: dest → the flag `slice` takes
PROFILE_FLAGS = {"nozzle": "--nozzle", "droplet": "--droplet", "layer": "--layer", "crit": "--crit",
                 "min_trace": "--min-trace", "clearance": "--clearance", "leaning_clearance": "--leaning-clearance",
                 "pillar_max": "--pillar-max", "speed": "--speed", "focus": "--focus", "sweep": "--sweep",
                 "pillar_drop": "--pillar-drop", "wall_layer": "--wall-layer", "fill_layer": "--fill-layer",
                 "lean_step": "--lean-step", "rapid": "--rapid", "shutter_s": "--shutter-s"}
SIZE_FLAGS = {"max_width": "--max-width", "max_height": "--max-height", "max_depth": "--max-depth",
              "height": "--height", "scale": "--scale"}

CSV_COLUMNS = ("file", "mode", "status", "verdict", "fail_layers", "warn_layers", "ok_layers", "layers", "features",
               "print_time_ours_s", "print_time_ours", "best_candidate", "volume_match_pct", "material_ratio",
               "outline_top_front_side_pct", "candidates", "all_candidates", "original", "reason", "suggestions",
               "profile", "seconds", "output_folder")


class BatchError(ValueError):
    """Bad batch input (one sentence; nothing was run)."""


# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #
@dataclass
class BatchInput:
    path: Path                       # resolved
    key: str                         # the file's id in the state and its output sub-folder name (unique)
    kind: str = "mesh"               # mesh | project
    skip: Optional[str] = None       # why this input cannot run in this build (reported, not fatal)

    @property
    def name(self) -> str:
        return self.path.name


def _project_support() -> Optional[Callable]:
    """G3's `.ajslice` project format, when it is in this build: a function (project path, scratch folder) → the
    model file to run.  None when projects are not supported here (feature detection)."""
    try:
        import importlib
        mod = importlib.import_module("ajslice.gui.project")
    except Exception:
        return None
    for name in ("model_for_batch", "extract_model"):
        fn = getattr(mod, name, None)
        if callable(fn):
            return fn
    return None


def collect_inputs(items: Sequence[Any]) -> tuple[list[BatchInput], list[str]]:
    """Files and folders → the inputs, in order (a folder: its mesh files and projects, sorted by name; not its
    sub-folders).  Returns (inputs, notes).  Unknown suffixes given as files are still run (the CLI says whether it
    reads them); a missing path is a BatchError."""
    from .pipeline import safe_command_name
    out: list[BatchInput] = []
    notes: list[str] = []
    seen: set[Path] = set()
    keys: set[str] = set()
    projects = _project_support()
    for it in items:
        p = Path(it).expanduser()
        if p.is_dir():
            kids = sorted((q for q in p.iterdir() if q.is_file()
                           and q.suffix.lower() in MESH_SUFFIXES + (PROJECT_SUFFIX,)), key=lambda q: q.name.lower())
            notes.extend(f"{q.name}: {NO_3MF_TEXT}" for q in sorted(p.iterdir(), key=lambda q: q.name.lower())
                         if q.is_file() and q.suffix.lower() == ".3mf")              # v1.6
            if not kids:
                notes.append(f"{p}: no mesh files ({', '.join(MESH_SUFFIXES)}) in this folder")
            files = kids
        elif p.is_file():
            files = [p]
        else:
            raise BatchError(f"{p}: no such file or folder")
        for f in files:
            r = f.resolve()
            if r in seen:
                continue
            seen.add(r)
            base = safe_command_name(f.stem)
            key, i = base, 2
            while key.lower() in keys:
                key, i = f"{base}_{i}", i + 1
            keys.add(key.lower())
            kind = "project" if f.suffix.lower() == PROJECT_SUFFIX else "mesh"
            skip = None
            if kind == "project" and projects is None:
                skip = ("an .ajslice project — projects run in a batch once the v1.1 project format is in this "
                        "build; export its model as an STL meanwhile")
            out.append(BatchInput(r, key, kind, skip))
    if not out:
        raise BatchError("no input files (give STL files or folders that contain them)")
    return out, notes


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# the settings
# --------------------------------------------------------------------------- #
@dataclass
class BatchSpec:
    mode: str = "slice"                              # slice | optimize
    intent: Optional[str] = None                     # optimize: an intent `optimize --intent` takes
    profile: dict = field(default_factory=dict)      # typed profile flags (dest → value); "nozzle" always set
    size: dict = field(default_factory=dict)         # max_width / max_height / max_depth / height / scale (µm, ×),
                                                     # separate_height, auto_scale
    export: bool = False
    timeout_s: Optional[float] = DEFAULT_TIMEOUT_S
    jobs: int = 1

    def fingerprint(self) -> dict:
        """What must match for a re-run to reuse earlier results (not --export / timeout / jobs)."""
        return {"mode": self.mode, "intent": self.intent,
                "profile": {k: self.profile[k] for k in sorted(self.profile)},
                "size": {k: self.size[k] for k in sorted(self.size) if self.size[k] not in (None, False)}}

    def describe(self) -> str:
        prof = ", ".join(f"{PROFILE_FLAGS.get(k, k)} {v}" for k, v in self.profile.items())
        size = ", ".join(f"{SIZE_FLAGS.get(k, '--' + k.replace('_', '-'))}"
                         + ("" if v is True else f" {v:g}" if isinstance(v, float) else f" {v}")
                         for k, v in self.size.items() if v not in (None, False)) or "the model's own size"
        what = "slice" if self.mode == "slice" else f"optimize --intent {self.intent}"
        return f"{what}; profile {prof}; size {size}"


@functools.lru_cache(maxsize=8)
def _parser_options(sub: str) -> tuple[frozenset, dict]:
    """(option strings, {dest: choices}) of one `ajslice` subcommand — what this build's CLI accepts (feature
    detection: may extend `optimize`)."""
    from .cli import build_parser
    ap = build_parser("ajslice")
    for act in ap._actions:                                 # noqa: SLF001 — argparse has no public walk
        if getattr(act, "choices", None) and isinstance(act.choices, dict) and sub in act.choices:
            sp = act.choices[sub]
            opts, choices = set(), {}
            for a in sp._actions:
                opts.update(a.option_strings)
                if a.choices:
                    choices[a.dest] = list(a.choices)
            return frozenset(opts), choices
    raise BatchError(f"this build's CLI has no '{sub}' command")


def intents() -> list[str]:
    """The intents `ajslice optimize --intent` takes in this build."""
    return list(_parser_options("optimize")[1].get("intent") or [])


def effective_profile(spec: BatchSpec):
    """The ProcessProfile the batch's flags make (the same rules as `slice`)."""
    import argparse
    from .cli import profile_from_args
    ns = argparse.Namespace(nozzle=spec.profile.get("nozzle"),
                            **{k: spec.profile.get(k) for k in PROFILE_FIELDS})
    return profile_from_args(ns, announce=False)


def check_spec(spec: BatchSpec) -> list[str]:
    """Validate the settings before anything runs (BatchError); returns notes (e.g. what optimize does with the
    size)."""
    from .cli import default_nozzle
    notes: list[str] = []
    if spec.mode not in ("slice", "optimize"):
        raise BatchError(f"mode must be slice or optimize (got {spec.mode!r})")
    if spec.jobs < 1:
        raise BatchError(f"--jobs must be ≥ 1 (got {spec.jobs})")
    if spec.timeout_s is not None and spec.timeout_s < 0:
        raise BatchError(f"--timeout must be ≥ 0 s (got {spec.timeout_s:g})")
    if spec.profile.get("nozzle") is None:
        spec.profile["nozzle"] = default_nozzle()           # ONE active profile: the same preset for both modes
    for k, v in spec.size.items():
        if k in SIZE_FLAGS and v is not None and not (isinstance(v, (int, float)) and v > 0):
            raise BatchError(f"{SIZE_FLAGS[k]} must be > 0 (got {v})")
    try:
        prof = effective_profile(spec)                      # the same checks as `slice` (crit range, > 0, preset)
    except Exception as e:
        raise BatchError(str(e).strip("'\"")) from e
    if spec.mode == "optimize":
        opts, choices = _parser_options("optimize")
        ok = choices.get("intent") or []
        if spec.intent not in ok:
            raise BatchError(f"optimize needs --intent ({' | '.join(ok)})" if spec.intent is None
                             else f"--intent {spec.intent!r}: this build's optimize takes {' | '.join(ok)}")
        from .model import ProcessProfile
        base = ProcessProfile.from_nozzle(spec.profile["nozzle"])
        for dest, f in PROFILE_FIELDS.items():
            v = spec.profile.get(dest)
            if v is None or PROFILE_FLAGS[dest] in opts:
                continue
            if getattr(base, f) is not None and math.isclose(float(getattr(base, f)), float(v), rel_tol=0, abs_tol=1e-9):
                continue                                    # the preset's own value: the same profile either way
            raise BatchError(f"{PROFILE_FLAGS[dest]} {v:g}: this build's optimize takes its profile from --preset / "
                             "--crit / --layer only, so the optimizer would not use this value (preset "
                             f"{spec.profile['nozzle']} has {getattr(base, f)}). Drop it, or make a preset with it")
        s = spec.size
        if s.get("scale") is not None or s.get("auto_scale") or s.get("separate_height"):
            notes.append("optimize sizes each design by its target height and max width; --scale / --auto-scale / "
                         "--separate-height apply to slice only")
        if s.get("max_height") is None and s.get("height") is None:
            notes.append("no --max-height: the optimizer's default target height is used")
    else:
        if spec.intent is not None:
            notes.append("--intent applies to optimize only")
        s = spec.size
        if not any(s.get(k) for k in ("max_width", "max_height", "max_depth", "height", "scale", "auto_scale")):
            notes.append("no size given: each model is sliced at its own size in mm (a model above the confirmation "
                         "limit is reported, not sliced) — give --max-width / --max-height or --auto-scale")
    spec._profile_obj = prof                                # noqa: the effective profile, for the print records
    return notes


def job_argv(spec: BatchSpec, model: Path, job_out: Path) -> list[str]:
    """The `ajslice` arguments of one job (never --yes: a slice above the confirmation limit is reported)."""
    s = spec.size
    if spec.mode == "slice":
        argv = ["slice", str(model)]
        for dest, flag in PROFILE_FLAGS.items():
            v = spec.profile.get(dest)
            if v is not None:
                argv += [flag, str(v)]
        for dest, flag in SIZE_FLAGS.items():
            if s.get(dest) is not None:
                argv += [flag, repr(float(s[dest]))]
        if s.get("separate_height"):
            argv.append("--separate-height")
        if s.get("auto_scale"):
            argv.append("--auto-scale")
        return argv + ["--summary-json", "--out", str(job_out)]
    opts, _ = _parser_options("optimize")
    argv = ["optimize", str(model), "--intent", str(spec.intent)]
    nflag = "--nozzle" if "--nozzle" in opts else "--preset"
    argv += [nflag, str(spec.profile["nozzle"])]
    for dest, flag in PROFILE_FLAGS.items():
        v = spec.profile.get(dest)
        if dest != "nozzle" and v is not None and flag in opts:
            argv += [flag, str(v)]
    h = s.get("max_height") if s.get("max_height") is not None else s.get("height")
    if h is not None:
        argv += ["--height", repr(float(h))]
    ws = [s[k] for k in ("max_width", "max_depth") if s.get(k) is not None]
    if ws:
        argv += ["--max-width", repr(float(min(ws)))]
    return argv + ["--out", str(job_out)]


# --------------------------------------------------------------------------- #
# results
# --------------------------------------------------------------------------- #
def _fmt_s(sec: Optional[float]) -> str:
    if sec is None:
        return ""
    if sec < 90:
        return f"{sec:.0f} s"
    if sec < 5400:
        return f"{sec / 60:.0f} min"
    return f"{sec / 3600:.1f} h"


def _verdict(fail: int, warn: int) -> str:
    return "FAIL" if fail else "WARN" if warn else "OK"


def slice_result(job_out: Path, rc: int) -> dict:
    """The summary row fields from a `slice --summary-json` folder."""
    js = sorted(job_out.glob("*_summary.json"))
    if not js:
        return {}
    d = json.loads(js[0].read_text(encoding="utf-8"))
    lsc = d.get("layer_status_counts") or {}
    fc = d.get("flag_counts") or {}
    plan_fails = sum(v for k, v in fc.items() if str(k).startswith("fail"))
    fail = int(lsc.get("fail", 0))
    pt = d.get("print_time") or {}
    sec = pt.get("total_seconds") if pt.get("total_seconds") is not None else pt.get("seconds")
    verdict = "FAIL" if (fail or (rc == 1 and plan_fails)) else _verdict(0, int(lsc.get("warn", 0)))
    reason = ""
    if not fail and rc == 1 and plan_fails:
        reason = "plan-wide FAIL flag(s): " + ", ".join(k for k, v in fc.items() if str(k).startswith("fail") and v)
    return {"name": d.get("name"), "verdict": verdict, "fail_layers": fail, "warn_layers": int(lsc.get("warn", 0)),
            "ok_layers": int(lsc.get("ok", 0)) + int(lsc.get("info", 0)), "layers": d.get("layers"),
            "features": d.get("predicted_features"), "print_time_s": sec,
            "print_time_text": pt.get("total_text") or pt.get("text") or "", "reason": reason,
            "summary_json": js[0].name, "plan": {"name": d.get("name"), "n_layers": d.get("layers"),
                                                  "passes": pt.get("passes") or 1}}


def _cand_line(c: dict) -> str:
    """'Jointed (1 of 1 link move): OK, 0 FAIL / 2 WARN layers, volume match 100 %, material ×1.00, ~54 h (ours)'."""
    m = c.get("metrics") or {}
    if not m:
        return str(c.get("name"))
    fail, warn = int(m.get("fail_layers") or 0), int(m.get("warn_layers") or 0)
    bits = [_verdict(fail, warn), f"{fail} FAIL / {warn} WARN layers"]
    if m.get("volume_iou") is not None:
        bits.append(f"volume match {100 * float(m['volume_iou']):.0f} %")
    if m.get("volume_ratio") is not None:
        bits.append(f"material ×{float(m['volume_ratio']):.2f}")
    if m.get("print_time_s"):
        bits.append(f"~{_fmt_s(m['print_time_s'])} (ours)")
    return f"{c.get('name')}: " + ", ".join(bits)


def _profile_check(d: dict, expect: Optional[dict]) -> str:
    """'' when the run's own profile (optimize_summary.json "profile", v1.1 A2) is the batch's active profile, else
    a [VERIFY] sentence naming the difference."""
    got = d.get("profile")
    if not isinstance(got, dict) or not expect:
        return ""
    from .model import read_record_value, record_key     # the summary's keys: the record's (an earlier name kept)
    diff = [f"{record_key(k)} {read_record_value(got, k)} (batch: {v})" for k, v in expect.items()
            if read_record_value(got, k) is not None and v is not None
            and abs(float(read_record_value(got, k)) - float(v)) > 1e-9]
    return ("[VERIFY] the optimizer ran with another profile: " + ", ".join(diff)) if diff else ""


def optimize_result(job_out: Path, rc: int, expect_profile: Optional[dict] = None) -> dict:
    """The summary row fields from an `optimize` folder: the best (rank 1) candidate and its scores, EVERY candidate
    (an articulated model has two: Jointed and Solid body), the run's own profile, or — with none — the optimizer's
    one-sentence `why` and its `suggestions` (v1.1: only 0-FAIL candidates are returned)."""
    p = job_out / "optimize_summary.json"
    if not p.is_file():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    orig = d.get("original") or {}
    o_txt = f"{orig.get('fail_layers', 0)} FAIL / {orig.get('warn_layers', 0)} WARN layers" if orig else ""
    prof = d.get("profile") if isinstance(d.get("profile"), dict) else None
    pcheck = _profile_check(d, expect_profile)
    sugg = [str(x) for x in (d.get("suggestions") or []) if x]
    cands = sorted(list(d.get("candidates") or []), key=lambda c: c.get("rank", 99))
    if not cands:
        why = str(d.get("why") or "").strip()
        if not why:                                         # a v1.0-format summary (no `why`)
            plain = [r.get("plain") for r in d.get("reasons") or [] if r.get("plain")]
            if orig and not orig.get("fail_layers"):
                why = "no redesign needed: the design prints at this size (0 FAIL layers)"
            else:
                why = plain[0] if plain else "no candidate: no operator in this build changes this design"
            notes = [str(n) for n in d.get("notes") or [] if str(n) != why]
            if notes:
                why += " — " + "; ".join(notes)[:300]
        return {"verdict": _verdict(int(orig.get("fail_layers", 0)), int(orig.get("warn_layers", 0))) + " (original)",
                "fail_layers": orig.get("fail_layers"), "warn_layers": orig.get("warn_layers"), "candidates": 0,
                "original": o_txt, "reason": " ".join(x for x in (why, pcheck) if x), "suggestions": sugg,
                "best": None, "all_candidates": [], "profile": prof}
    best = cands[0]
    m = best.get("metrics") or {}
    ok_layers, layers, plan = None, None, None
    sj = (best.get("files") or {}).get("summary_json")
    if sj and (job_out / sj).is_file():
        s = json.loads((job_out / sj).read_text(encoding="utf-8"))
        lsc = s.get("layer_status_counts") or {}
        ok_layers = int(lsc.get("ok", 0)) + int(lsc.get("info", 0))
        layers = s.get("layers")
        plan = {"name": s.get("name"), "n_layers": layers, "passes": (s.get("print_time") or {}).get("passes") or 1}
    sil = m.get("silhouette_iou") or {}
    fail, warn = int(m.get("fail_layers") or 0), int(m.get("warn_layers") or 0)
    losses = "; ".join(best.get("element_losses") or [])
    return {"verdict": _verdict(fail, warn), "fail_layers": fail, "warn_layers": warn, "ok_layers": ok_layers,
            "layers": layers, "features": m.get("features"), "print_time_s": m.get("print_time_s"),
            "print_time_text": ("~" + _fmt_s(m.get("print_time_s"))) if m.get("print_time_s") else "",
            "best": best.get("name"), "candidates": len(cands), "original": o_txt,
            "all_candidates": [_cand_line(c) for c in cands], "suggestions": sugg, "profile": prof,
            "volume_match_pct": None if m.get("volume_iou") is None else round(100 * float(m["volume_iou"]), 1),
            "material_ratio": None if m.get("volume_ratio") is None else round(float(m["volume_ratio"]), 3),
            "outline_pct": "/".join("" if sil.get(k) is None else f"{100 * float(sil[k]):.0f}"
                                    for k in ("top", "front", "side")) if sil else "",
            "reason": " ".join(x for x in (losses, pcheck) if x), "plan": plan,
            "candidate_dirs": sorted({str(Path(f).parts[0]) for c in cands for f in (c.get("files") or {}).values()})}


def _expect_profile(spec: "BatchSpec") -> Optional[dict]:
    """The active profile's values the optimizer reports in its summary (v1.1 A2)."""
    prof = getattr(spec, "_profile_obj", None)
    if prof is None:
        return None
    return {"arc_diameter_um": prof.arc_diameter_um, "layer_height_um": prof.layer_height_um,
            "critical_angle_deg": prof.critical_angle_deg}


def _error_line(log: str) -> str:
    """The child's `error: …` line (the CLI prints exactly one), made batch-specific where it names a flag the batch
    does not have."""
    lines = [ln.strip() for ln in log.splitlines() if ln.strip()]
    err = next((ln[len("error: "):] for ln in reversed(lines) if ln.startswith("error: ")), None)
    if err is None:
        return lines[-1][:400] if lines else "the job stopped without a message"
    if "above the confirmation limit" in err:
        head = err.split("; nothing was")[0]
        return (f"{head} — not sliced: a batch never slices past the confirmation limit; give a smaller size "
                "(--max-height / --max-width, --auto-scale) or slice this file on its own")
    return err


# --------------------------------------------------------------------------- #
# the state + summary files
# --------------------------------------------------------------------------- #
def _now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def load_state(out: Path) -> Optional[dict]:
    p = out / STATE_NAME
    if not p.is_file():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise BatchError(f"{p} cannot be read ({e}) — choose another output folder or remove it") from e
    if d.get("schema") != STATE_SCHEMA:
        raise BatchError(f"{p} is not an ajslice batch state ({STATE_SCHEMA})")
    return d


def summary_rows(state: dict) -> list[dict]:
    rows = []
    for key in state.get("order") or list(state["jobs"]):
        j = state["jobs"].get(key)
        if not j:
            continue
        r = j.get("result") or {}
        rows.append({
            "file": j.get("input", key), "mode": state["spec"]["mode"], "status": j.get("status", ""),
            "verdict": r.get("verdict", ""), "fail_layers": r.get("fail_layers", ""),
            "warn_layers": r.get("warn_layers", ""), "ok_layers": r.get("ok_layers", ""),
            "layers": r.get("layers", ""), "features": r.get("features", ""),
            "print_time_ours_s": "" if r.get("print_time_s") is None else round(float(r["print_time_s"]), 1),
            "print_time_ours": r.get("print_time_text", ""), "best_candidate": r.get("best") or "",
            "volume_match_pct": "" if r.get("volume_match_pct") is None else r["volume_match_pct"],
            "material_ratio": "" if r.get("material_ratio") is None else r["material_ratio"],
            "outline_top_front_side_pct": r.get("outline_pct", ""),
            "candidates": "" if r.get("candidates") is None else r["candidates"],
            "all_candidates": " | ".join(r.get("all_candidates") or []),
            "original": r.get("original", ""), "reason": j.get("reason") or r.get("reason", ""),
            "suggestions": "; ".join(r.get("suggestions") or []),
            "profile": _profile_text(r.get("profile")),
            "seconds": "" if j.get("seconds") is None else round(float(j["seconds"]), 1),
            "output_folder": j.get("export_dir") or ""})
    return [{k: ("" if v is None else v) for k, v in r.items()} for r in rows]


def _profile_text(p: Optional[dict]) -> str:
    if not isinstance(p, dict):
        return ""
    from .model import read_record_value                 # the summary's keys: the record's (an earlier name kept)
    d = read_record_value(p, "arc_diameter_um")
    return (f"{p.get('preset')}: arc diameter {d:g} µm, layer {p.get('layer_height_um'):g} µm, "
            f"critical {p.get('critical_angle_deg'):g}°") if d is not None else str(p.get("preset"))


def summary_csv(state: dict) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
    w.writeheader()
    for r in summary_rows(state):
        w.writerow(r)
    return buf.getvalue().encode("utf-8")


_HTML_CSS = """
:root{--bg:#fff;--fg:#1f2328;--muted:#59636e;--line:#d1d9e0;--head:#f6f8fa;--fail:#b91c1c;--warn:#a15c00;--ok:#1a7f37}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--fg:#e6edf3;--muted:#9198a1;--line:#30363d;--head:#161b22;
--fail:#f87171;--warn:#e3b341;--ok:#3fb950}}
body{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;margin:24px}
h1{font-size:20px;margin:0 0 4px} p{margin:4px 0;color:var(--muted)} .wrap{overflow-x:auto}
table{border-collapse:collapse;margin-top:16px;min-width:100%} th,td{border-bottom:1px solid var(--line);
padding:6px 10px;text-align:left;vertical-align:top} th{background:var(--head);font-weight:600;white-space:nowrap}
td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap} .FAIL{color:var(--fail);font-weight:600}
.WARN{color:var(--warn);font-weight:600} .OK{color:var(--ok);font-weight:600} .reason{max-width:42em;white-space:pre-line}
.st{color:var(--muted)}
"""


def summary_html(state: dict) -> bytes:
    """A self-contained table (inline CSS, no script, no external file)."""
    rows = summary_rows(state)
    spec = state.get("spec") or {}
    counts: dict = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    e = html.escape
    head = [("file", "File"), ("status", "Status"), ("verdict", "Verdict"), ("fail_layers", "FAIL"),
            ("warn_layers", "WARN"), ("ok_layers", "OK"), ("features", "Features"),
            ("print_time_ours", "Print time (ours)"), ("best_candidate", "Best candidate"),
            ("volume_match_pct", "Volume match % (IoU)"), ("material_ratio", "Material ×"),
            ("outline_top_front_side_pct", "Outline top/front/side %"), ("all_candidates", "All candidates"),
            ("original", "Original"), ("reason", "Reason / note"), ("suggestions", "What would work"),
            ("seconds", "Time taken (s)")]
    if spec.get("mode") != "optimize":
        head = [h for h in head if h[0] not in ("best_candidate", "volume_match_pct", "material_ratio",
                                                "outline_top_front_side_pct", "all_candidates", "original",
                                                "suggestions")]
    num = {"fail_layers", "warn_layers", "ok_layers", "features", "volume_match_pct", "material_ratio", "seconds"}
    out = io.StringIO()
    out.write("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
              "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
              f"<title>ajslice batch summary</title><style>{_HTML_CSS}</style></head><body>")
    out.write("<h1>ajslice batch summary</h1>")
    out.write(f"<p>{e(state.get('describe') or '')}</p>")
    out.write(f"<p>{len(rows)} file(s): " + e(", ".join(f"{v} {k}" for k, v in sorted(counts.items()))) +
              f" · updated {e(state.get('updated') or '')} · ajslice {e(str(state.get('ajslice_version') or ''))}</p>")
    out.write("<p>(ours) = calculated by ajslice (print time: path length / scan speed + travel; [ASSUMED] layer "
              "height). FAIL / WARN / OK count layers. Volume match is the IoU with the original design (added "
              "material lowers it), not the share kept.</p>")
    out.write("<div class=\"wrap\"><table><thead><tr>" + "".join(f"<th>{e(t)}</th>" for _, t in head) +
              "</tr></thead><tbody>")
    for r in rows:
        cells = []
        for k, _ in head:
            v = r.get(k, "")
            cls = []
            if k in num:
                cls.append("n")
            if k == "verdict":
                cls.append(str(v).split(" ")[0])
            if k == "status":
                cls.append("st")
            if k in ("reason", "all_candidates", "suggestions"):
                cls.append("reason")
            if k == "all_candidates":
                v = "\n".join(str(v).split(" | "))
            if k == "file":
                v = Path(str(v)).name
            c = f" class=\"{' '.join(cls)}\"" if cls else ""
            cells.append(f"<td{c}>{e(str(v))}</td>")
        out.write("<tr>" + "".join(cells) + "</tr>")
    out.write("</tbody></table></div></body></html>\n")
    return out.getvalue().encode("utf-8")


# --------------------------------------------------------------------------- #
# running
# --------------------------------------------------------------------------- #
def _python() -> str:
    """The interpreter for the job processes: this one (python.exe next to pythonw.exe on Windows, so a job's
    output can be read; no console window opens — CREATE_NO_WINDOW)."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        alt = exe.with_name("python.exe")
        if alt.is_file():
            return str(alt)
    return str(exe)


def _child_env() -> dict:
    env = dict(os.environ)
    root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("PYTHONUTF8", "1")
    env["PYTHONIOENCODING"] = "utf-8"
    return env


PRESET_TABLE_NAME = "batch_presets.json"


def preset_table_for(spec: "BatchSpec", out: Path) -> Optional[Path]:
    """The preset table each job's process must read when the batch's preset is not in the table the CLI loads.

    A preset the app made (Presets & inks: a fit, Duplicate & edit, an import) lives in the app's own library and is
    registered in this process's `model.NOZZLE_PRESETS` only; a job's process reads `$AJSLICE_NOZZLES` or the
    packaged table and would not find it.  Then the active table + that ONE preset, as it is in memory, is written
    to `<out>/batch_presets.json` (kept with the summary: the exact values the batch ran with) and named to the jobs
    by `AJSLICE_NOZZLES`.  None when the jobs' own table has the preset (the CLI's case)."""
    from . import model as M
    pid = (spec.profile or {}).get("nozzle")
    if pid is None:
        return None
    src = Path(os.environ.get("AJSLICE_NOZZLES") or M._DEFAULT_PRESET_FILE)
    try:
        table = json.loads(src.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    presets = table.setdefault("presets", {})
    if str(pid) in presets:
        return None
    entry = M.NOZZLE_PRESETS.get(pid)
    if entry is None and str(pid).isdigit():
        entry = M.NOZZLE_PRESETS.get(int(pid))
    if entry is None:
        raise BatchError(f"preset {pid!r} is in neither the preset table ({src}) nor this app's library — pick "
                         "another preset, or import it in Presets & inks")
    presets[str(pid)] = dict(entry)
    path = Path(out) / PRESET_TABLE_NAME
    _write_atomic(path, json.dumps(table, indent=1, ensure_ascii=False).encode("utf-8"))
    return path


def _check_out(out: Path, inputs: Sequence[BatchInput], given: Sequence[Any]) -> None:
    from .cli import _refuse_raw, CliError
    try:
        _refuse_raw(out)
    except CliError as e:
        raise BatchError(str(e)) from e
    o = out.resolve()
    folders = {Path(g).expanduser().resolve() for g in given if Path(g).expanduser().is_dir()}
    folders |= {i.path.parent for i in inputs}
    for f in sorted(folders):
        if o == f or f in o.parents:
            raise BatchError(f"--out {out} is in the input folder {f} — the input folder is never written to; "
                             "choose an output folder outside it")


@dataclass
class BatchReport:
    out: Path
    state: dict
    ran: int = 0
    skipped: int = 0
    cancelled: bool = False
    notes: list = field(default_factory=list)

    def counts(self) -> dict:
        c: dict = {}
        for j in self.state["jobs"].values():
            c[j.get("status", "")] = c.get(j.get("status", ""), 0) + 1
        return c

    @property
    def html(self) -> Path:
        return self.out / SUMMARY_HTML

    @property
    def csv(self) -> Path:
        return self.out / SUMMARY_CSV


class _Job:
    def __init__(self, inp: BatchInput, index: int) -> None:
        self.inp, self.index = inp, index
        self.proc: Optional[subprocess.Popen] = None
        self.tmp: Optional[Path] = None
        self.t0 = 0.0
        self.log_path: Optional[Path] = None
        self.log_fh = None
        self.last_msg = ""
        self.model: Optional[Path] = None


def _tail(path: Optional[Path], n: int = 4000) -> str:
    if path is None or not path.is_file():
        return ""
    with open(path, "rb") as fh:
        try:
            fh.seek(-n, os.SEEK_END)
        except OSError:
            fh.seek(0)
        return fh.read().decode("utf-8", "replace")


def run_batch(spec: BatchSpec, inputs: Sequence[BatchInput], out: Path, *, given: Sequence[Any] = (),
              force: bool = False, progress: Optional[Callable[[dict], None]] = None,
              cancel: Optional[threading.Event] = None, python: Optional[str] = None) -> BatchReport:
    """Run every input as its own job (a subprocess of the ajslice CLI), `spec.jobs` at a time; write the state and
    the summary after each job.  `progress(event)` gets {"kind": start | skip | job_start | job_progress | job_done |
    done, "key", "file", "index", "total", "status", "message", "result"}; `cancel` stops the batch (running jobs are
    ended at once, marked cancelled, and re-run next time)."""
    from . import __version__
    out = Path(out)
    notes = check_spec(spec)
    _check_out(out, inputs, given)
    state = load_state(out)
    fp = spec.fingerprint()
    if state is not None and state.get("fingerprint") != fp and not force:
        raise BatchError(f"{out} holds a batch with other settings ({state.get('describe')}) — choose another "
                         "output folder, or --force to run everything again with these settings")
    if state is None or force:
        state = {"schema": STATE_SCHEMA, "created": _now(), "jobs": {}}
    state.update({"fingerprint": fp, "spec": {"mode": spec.mode, "intent": spec.intent, "profile": spec.profile,
                                              "size": spec.size, "export": spec.export, "timeout_s": spec.timeout_s,
                                              "jobs": spec.jobs},
                  "describe": spec.describe(), "ajslice_version": __version__, "updated": _now(),
                  "order": [i.key for i in inputs]})
    out.mkdir(parents=True, exist_ok=True)
    total = len(inputs)
    rep = BatchReport(out, state, notes=list(notes))
    lock = threading.Lock()

    def emit(**ev) -> None:
        ev.setdefault("total", total)
        if progress is not None:
            try:
                progress(ev)
            except Exception:                               # a progress view never stops the batch
                pass

    def save() -> None:
        with lock:
            state["updated"] = _now()
            _write_atomic(out / STATE_NAME, json.dumps(state, indent=1, ensure_ascii=False, default=str)
                          .encode("utf-8"))
            _write_atomic(out / SUMMARY_CSV, summary_csv(state))
            _write_atomic(out / SUMMARY_HTML, summary_html(state))

    emit(kind="start", message=spec.describe(), notes=notes)
    todo: list[tuple[int, BatchInput]] = []
    for idx, inp in enumerate(inputs, 1):
        prev = state["jobs"].get(inp.key)
        sha = file_sha256(inp.path) if inp.path.is_file() else None
        if inp.skip:
            state["jobs"][inp.key] = {"input": str(inp.path), "status": "skipped", "reason": inp.skip, "sha256": sha}
            emit(kind="skip", key=inp.key, file=str(inp.path), index=idx, status="skipped", message=inp.skip)
            rep.skipped += 1
            continue
        if prev and prev.get("status") in FINISHED and prev.get("sha256") == sha and prev.get("input") == str(inp.path):
            emit(kind="skip", key=inp.key, file=str(inp.path), index=idx, status=prev["status"],
                 message="finished earlier — kept (--force runs it again)", result=prev.get("result"))
            rep.skipped += 1
            continue
        if prev and prev.get("export_dir") and spec.export:
            old = out / prev["export_dir"]
            if old.exists():
                shutil.rmtree(old)                          # this batch's own earlier output for the file
        state["jobs"][inp.key] = {"input": str(inp.path), "status": "pending", "sha256": sha}
        todo.append((idx, inp))
    save()
    py = python or _python()
    env = _child_env()
    table = preset_table_for(spec, out)                 # v1.1: a user preset the app holds in memory
    if table is not None:
        env["AJSLICE_NOZZLES"] = str(table)
        state["preset_table"] = table.name
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    running: list[_Job] = []
    queue = list(todo)

    def start(idx: int, inp: BatchInput) -> _Job:
        j = _Job(inp, idx)
        j.tmp = Path(tempfile.mkdtemp(prefix="ajslice_batch_"))
        model = inp.path
        if inp.kind == "project":
            model = Path(_project_support()(inp.path, j.tmp))   # type: ignore[misc]
        j.model = model
        job_out = j.tmp / "out"
        argv = [py, "-m", "ajslice.cli", *job_argv(spec, model, job_out)]
        j.log_path = j.tmp / "job.log"
        j.log_fh = open(j.log_path, "wb")
        j.t0 = time.monotonic()
        j.proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=j.log_fh, stderr=subprocess.STDOUT,
                                  env=env, cwd=str(j.tmp), creationflags=flags)
        state["jobs"][inp.key].update({"status": "running", "started": _now(), "argv": argv[3:]})
        emit(kind="job_start", key=inp.key, file=str(inp.path), index=idx, status="running",
             message=("slicing …" if spec.mode == "slice" else f"optimizing ({spec.intent}) …"))
        return j

    def finish(j: _Job, status: Optional[str] = None, reason: str = "") -> None:
        inp = j.inp
        rc = j.proc.returncode if j.proc is not None else None
        secs = time.monotonic() - j.t0
        if j.log_fh is not None:
            j.log_fh.close()
        log = _tail(j.log_path, 20000)
        job_out = j.tmp / "out"
        res: dict = {}
        if status is None:
            try:
                res = (slice_result(job_out, rc) if spec.mode == "slice"
                       else optimize_result(job_out, rc, _expect_profile(spec)))
            except Exception as e:                          # a summary we cannot read is that file's error
                res, status, reason = {}, "error", f"could not read the job's summary ({e.__class__.__name__}: {e})"
            if status is None:
                if res:
                    status = "done"
                elif rc is not None and rc < 0:
                    status, reason = "crashed", (f"the job process ended with signal {-rc}"
                                                 + (" (killed — out of memory?)" if -rc == 9 else ""))
                elif rc not in (0, 1):
                    status, reason = "error", _error_line(log)
                else:
                    status, reason = "error", _error_line(log) or "the job wrote no summary"
        rec = state["jobs"][inp.key]
        rec.update({"status": status, "finished": _now(), "seconds": round(secs, 2), "returncode": rc,
                    "result": {k: v for k, v in res.items() if k not in ("plan", "candidate_dirs")} or None,
                    "reason": reason or None, "log_tail": [ln for ln in log.splitlines() if ln.strip()][-12:]})
        if status == "done" and spec.export and job_out.is_dir():
            dest = out / inp.key
            if dest.exists():
                shutil.rmtree(dest)
            shutil.move(str(job_out), str(dest))
            rec["export_dir"] = inp.key
            try:
                rec["print_records"] = [str(p.relative_to(out)) for p in
                                        _pending_records(spec, dest, res, inp)]
            except Exception as e:                          # the outputs are there; the record is a convenience
                rec["print_records_error"] = f"{e.__class__.__name__}: {e}"
        shutil.rmtree(j.tmp, ignore_errors=True)
        rep.ran += 1
        save()
        emit(kind="job_done", key=inp.key, file=str(inp.path), index=j.index, status=status,
             message=reason or _done_line(res), result=rec.get("result"), seconds=secs)

    try:
        while queue or running:
            if cancel is not None and cancel.is_set():
                break
            while queue and len(running) < max(1, spec.jobs):
                idx, inp = queue.pop(0)
                try:
                    running.append(start(idx, inp))
                except Exception as e:                      # e.g. a project whose model cannot be extracted
                    j = _Job(inp, idx)
                    j.tmp = Path(tempfile.mkdtemp(prefix="ajslice_batch_"))
                    j.t0 = time.monotonic()
                    finish(j, "error", f"could not start: {e.__class__.__name__}: {e}")
            time.sleep(POLL_S)
            for j in list(running):
                rc = j.proc.poll()
                el = time.monotonic() - j.t0
                if rc is None and spec.timeout_s and el > spec.timeout_s:
                    _stop(j.proc)
                    running.remove(j)
                    finish(j, "timeout", f"stopped after the per-job timeout of {spec.timeout_s:g} s "
                                         "(--timeout to change it)")
                    continue
                if rc is None:
                    msg = _last_progress(_tail(j.log_path, 2000))
                    if msg and msg != j.last_msg:
                        j.last_msg = msg
                        emit(kind="job_progress", key=j.inp.key, file=str(j.inp.path), index=j.index,
                             status="running", message=msg, seconds=el)
                    continue
                running.remove(j)
                finish(j)
    except KeyboardInterrupt:
        if cancel is None:
            cancel = threading.Event()
        cancel.set()
    finally:
        if running:
            for j in running:
                _stop(j.proc)
            for j in list(running):
                running.remove(j)
                finish(j, "cancelled", "cancelled — it runs again when the batch is re-run")
        for idx, inp in queue:
            if state["jobs"].get(inp.key, {}).get("status") == "pending":
                state["jobs"][inp.key].update({"status": "cancelled", "reason": "not started (the batch was "
                                                                                 "cancelled)"})
        save()
    rep.cancelled = bool(cancel is not None and cancel.is_set())
    emit(kind="done", status="cancelled" if rep.cancelled else "done", message=str(out / SUMMARY_HTML),
         counts=rep.counts())
    return rep


def _stop(proc: Optional[subprocess.Popen]) -> None:
    """End a job at once: terminate, then kill after 2 s."""
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)
    except OSError:
        pass


def _last_progress(log: str) -> str:
    for ln in reversed([x.strip() for x in log.splitlines() if x.strip()]):
        if ln.startswith("[") or ln.startswith("estimate:"):
            return ln[:200]
    return ""


def _done_line(res: dict) -> str:
    if not res:
        return ""
    bits = [res.get("verdict", "")]
    if res.get("fail_layers") is not None:
        bits.append(f"{res.get('fail_layers')} FAIL / {res.get('warn_layers')} WARN"
                    + (f" / {res.get('ok_layers')} OK" if res.get("ok_layers") is not None else "") + " layers")
    if res.get("features") is not None:
        bits.append(f"{res['features']:,} features")
    if res.get("print_time_s"):
        bits.append(f"~{_fmt_s(res['print_time_s'])} (ours)")
    if res.get("best"):
        bits.append(f"best: {res['best']}"
                    + (f" (volume match {res['volume_match_pct']:.0f} %, material ×{res['material_ratio']:.2f})"
                       if res.get("volume_match_pct") is not None and res.get("material_ratio") is not None else ""))
    if res.get("reason"):
        bits.append(res["reason"])
    return " — ".join(b for b in bits if b)


def _pending_records(spec: BatchSpec, dest: Path, res: dict, inp: BatchInput) -> list[Path]:
    """--export: a pending print record next to every exported .lsp (the same as the app's Export)."""
    from . import records as R
    prof = getattr(spec, "_profile_obj", None)
    written = []
    for lsp in sorted(dest.rglob("*.lsp")):
        sj = next(iter(sorted(lsp.parent.glob(lsp.stem + "_summary.json"))), None)
        plan = res.get("plan") or {}
        if sj is not None:
            s = json.loads(sj.read_text(encoding="utf-8"))
            plan = {"name": s.get("name") or lsp.stem, "n_layers": s.get("layers"),
                    "passes": (s.get("print_time") or {}).get("passes") or 1}
        files = [p for p in lsp.parent.iterdir() if p.is_file()]
        note = f"batch {spec.mode}" + (f" --intent {spec.intent}" if spec.mode == "optimize" else "") + \
               f" of {inp.path.name} (sha256 {file_sha256(inp.path)[:16]}...)"
        rec = R.pending_record(plan, prof, files, lsp=lsp, design_note=note)
        written.append(R.write_pending(rec, overwrite=True))
    return written


def report_lines(rep: BatchReport) -> list[str]:
    c = rep.counts()
    parts = ", ".join(f"{v} {k}" for k, v in sorted(c.items()))
    lines = [f"batch: {sum(c.values())} file(s): {parts}" + (" (cancelled — re-run to resume)" if rep.cancelled else ""),
             f"summary: {rep.csv} and {rep.html}"]
    return lines
