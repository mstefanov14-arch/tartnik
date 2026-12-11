"""The baseline tool: record what a version of Tartnik does on a set of models, and diff two records.

    python -m ajslice.baseline record synthetic --out DIR [--only PATTERN] [--slices-only]
    python -m ajslice.baseline record FOLDER --name mike --heights "3DBenchy=470;articulated_manta=220,400" --out DIR
    python -m ajslice.baseline diff OLD NEW [--common]

``record`` writes, per model: the plain slice at each preset (layers, FAIL / WARN / ok counts, flag counts, failure
ranges, the ``ajslice review`` numbers, a fingerprint of the per-layer rows) and the designs the optimizer offers at
preset 300, *Preserve* (name, FAIL, WARN, material ratio, volume match, deviation, elements kept, parts and links, each
operator's lines).  Seconds are recorded and reported, never compared.  The output is the layout of the committed
baselines (``docs/qa/baselines/<version>/``): ``<set>.json`` (``{"meta", "models"}``) and ``<set>_layers.json`` (the
per-layer rows ``[k, design area µm², drops (Arcs), paths, status]`` behind each fingerprint).

``record`` is resumable per job (one slice at one preset, or one optimizer run): a job whose result file exists is not
run again, and two workers given the same ``--out`` share the work (each job is claimed by creating its claim folder).
Each worker condenses every finished job into the set's files when it ends.  Run each worker under the machine's heavy
lock; the optimizer runs as a child process (``python -m ajslice.cli optimize …``, the command the 1.6.0 baseline ran),
so each run starts from a fresh interpreter, as the baseline's did; the slices run in the worker's own process.

``diff`` reads two records of that layout (a folder, or a ``<set>.json`` with its ``<set>_layers.json`` beside it) and
prints what changed, model by model.  Tolerances: areas ± 0.5 % (relative); lengths in µm ± 1 µm (the deviation
numbers, distances, juts); dimensionless area or volume ratios (material ratio, volume and outline match, deposit ÷
design, printed outside, left unprinted) ± 0.005 [ASSUMED: the brief's "areas ± 0.5 %" read as half a percentage point
for a ratio of areas; a relative tolerance would flag a 0.1 % → 0.2 % share]; a number inside a sentence (an operator's
line, a note) ± 1 in its last unit [ASSUMED: the sentences round to whole µm and whole percent].  Seconds, dates,
versions and paths are never differences.  Exit 0 when nothing changed, 1 when something did.

Every number recorded is the program's own calculation (ours).
"""
from __future__ import annotations

import argparse
import collections
import fnmatch
import glob
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Optional, Sequence

#: the folder above the package: where `fixtures/` lives and the tree the optimizer child process imports
TREE = Path(__file__).resolve().parent.parent

#: the three synthetic sets of the committed baselines: key prefix → (folder under TREE, height when drawn in mm and the
#: manifest names none)
SYNTHETIC_SETS = (("v160", "fixtures/synthetic_v160", 300), ("opt", "fixtures/optimizer/synthetic", 500),
                  ("prim", "fixtures/synthetic", None))
SYNTHETIC_PRESETS = ("300", "300-LFP", "300-NMC")
FOLDER_PRESETS = ("300",)
#: the optimizer command of the 1.6.0 baseline (preset 300 with user/process usual values given explicitly, *Preserve*)
OPT_ARGS = ("--intent", "preserve", "--preset", "300", "--crit", "40", "--layer", "2", "--droplet", "30")
OPT_TIMEOUT_S = 5400

#: tolerances of `diff` (see the module text)
AREA_REL = 0.005          # areas ± 0.5 % (brief)
LENGTH_UM = 1.0           # deviation and other lengths ± 1 µm (brief)
RATIO_ABS = 0.005         # [ASSUMED] ratios of areas / volumes: ± 0.5 percentage points
TEXT_NUM_ABS = 1.0        # [ASSUMED] a number inside a sentence: ± 1 in its last unit

ROWS_DOC = "[k, design area µm², drops (Arcs), paths, status]"


# --------------------------------------------------------------------------- #
# the jobs
# --------------------------------------------------------------------------- #
def _z_extent_mm(path: str) -> float:
    import trimesh
    return float(trimesh.load(path, force="mesh").extents[2])


def synthetic_items() -> list:
    """[(set, path, height µm | "native")] of the three synthetic sets, with the 1.6.0 baseline's heights: fixtures drawn
    in µm (at most 1 mm tall) as they are; drawn in mm, at the height their manifest names ("slice at N µm"), else the
    set's default."""
    items = []
    for setname, folder, default in SYNTHETIC_SETS:
        d = TREE / folder
        man_p = d / "MANIFEST.json"
        man = json.loads(man_p.read_text(encoding="utf-8")).get("files", {}) if man_p.exists() else {}
        for p in sorted(glob.glob(str(d / "*.stl"))):
            b = os.path.basename(p)
            z = _z_extent_mm(p)
            m = re.search(r"slice at (\d+) µm", str((man.get(b) or {}).get("construction", "")))
            h = "native" if z <= 1.0 else (int(m.group(1)) if m else default)
            items.append((setname, p, h))
    return items


def parse_heights(spec: Optional[str]) -> dict:
    """``"a=470;b=220,400"`` or a JSON file ``{"a": 470, "b": [220, 400]}`` → {stem: [heights µm]}."""
    if not spec:
        return {}
    if os.path.isfile(spec):
        raw = json.loads(Path(spec).read_text(encoding="utf-8"))
        return {str(k): [v] if not isinstance(v, list) else list(v) for k, v in raw.items()}
    out = {}
    for part in re.split(r"[;\n]", spec):
        part = part.strip()
        if not part:
            continue
        stem, _, hs = part.partition("=")
        if not hs:
            raise ValueError(f"--heights: '{part}' is not name=height[,height]")
        out[stem.strip()] = [h.strip() if h.strip() == "native" else float(h) for h in hs.split(",") if h.strip()]
    return out


def _h_text(h) -> str:
    if h == "native":
        return "native"
    h = float(h)
    return f"{int(h)}" if h == int(h) else f"{h:g}"


def folder_items(folder: str, name: str, heights: dict, default_height) -> tuple:
    """[(name, path, height)] for every STL of a folder, and [(file, reason)] skipped.  A model's heights come from
    ``heights`` (its stem); else as it is when it is at most 1 mm tall; else ``default_height``; else it is skipped
    (no height is chosen for it)."""
    items, skipped = [], []
    for p in sorted(glob.glob(os.path.join(folder, "*.stl")) + glob.glob(os.path.join(folder, "*.STL"))):
        stem = os.path.splitext(os.path.basename(p))[0]
        if stem in heights:
            for h in heights[stem]:
                items.append((name, p, "native" if h == "native" else (int(h) if float(h) == int(h) else float(h))))
            continue
        if _z_extent_mm(p) <= 1.0:
            items.append((name, p, "native"))
        elif default_height is not None:
            items.append((name, p, default_height))
        else:
            skipped.append((os.path.basename(p), "no height given (--heights or --default-height)"))
    return items, skipped


def model_key(setname: str, path: str, h) -> str:
    return f"{setname}/{os.path.splitext(os.path.basename(path))[0]}_{_h_text(h)}"


def selected(key: str, patterns: Sequence[str]) -> bool:
    """--only: a pattern with * ? [ is a glob on the key ("v160/SYNTH_v160_table_300") or the model's name; any other
    pattern is a substring of the key."""
    if not patterns:
        return True
    name = key.split("/", 1)[-1]
    for pat in patterns:
        if any(ch in pat for ch in "*?["):
            if fnmatch.fnmatchcase(key, pat) or fnmatch.fnmatchcase(name, pat):
                return True
        elif pat in key:
            return True
    return False


# --------------------------------------------------------------------------- #
# one slice record (the 1.6.0 baseline's `wp0_slice_rec.py`, in-process)
# --------------------------------------------------------------------------- #
def _profile(preset: str):
    from .model import ProcessProfile
    if preset == "300":
        return ProcessProfile.from_nozzle(300, droplet_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle(preset)


def slice_record(model: str, height, preset: str) -> dict:
    """One model's plain slice at one preset: verdict, review numbers and line, flag counts, the per-layer rows and
    their fingerprint (sha256 of ``json.dumps`` of the rows; area rounded to 0.1 µm²).  A model the slicer refuses
    is recorded with its error line (an outcome)."""
    import shapely

    import ajslice
    from .pipeline import slice_stl
    from .review import review, review_line
    P = _profile(preset)
    raw = open(model, "rb").read()
    rec = {"version": ajslice.__version__, "model": os.path.basename(model), "bytes": len(raw),
           "sha256": hashlib.sha256(raw).hexdigest(), "preset": preset,
           "profile": {"droplet_um": P.droplet_um, "layer_height_um": P.layer_height_um,
                       "critical_angle_deg": P.critical_angle_deg, "line_width_um": P.line_width_um,
                       "clearance_um": P.clearance_um},
           "height_um": height}
    t0 = time.time()
    try:
        kw = {} if height == "native" else {"target_height_mm": float(height) / 1000.0}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = slice_stl(model, P, workers=1, **kw)
    except Exception as e:                       # the slicer's own refusal (ValueError, CliError, …)
        rec.update({"outcome": "error", "error": (type(e).__name__ + ": " + str(e))[:400],
                    "seconds": round(time.time() - t0, 1)})
        return rec
    except SystemExit as e:
        rec.update({"outcome": "error", "error": ("SystemExit: " + str(e))[:400], "seconds": round(time.time() - t0, 1)})
        return rec
    plan = res.plan
    status = {s.k: (s.severity, list(s.codes)) for s in res.layer_status()}
    arcs = collections.Counter(k for c in plan.columns for k, _x, _y in c.centers)
    paths = collections.Counter(p.k for p in plan.paths)
    rows, area_sum = [], 0.0
    for L in plan.layers:
        polys = [p for p in (L.polygons or []) if p is not None and not p.is_empty]
        a = float(shapely.union_all(polys).area) * 1e6 if polys else 0.0        # mm² → µm²
        area_sum += a
        rows.append([int(L.k), round(a, 1), int(arcs.get(L.k, 0)), int(paths.get(L.k, 0)),
                     status.get(L.k, ("?", []))[0]])
    flags = collections.Counter(f"{getattr(f.severity, 'value', f.severity)}:{f.code}" for f in plan.flags)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = review(res, juts=True)
    counts = res.layer_status_counts()
    rec.update({
        "outcome": "sliced", "layers": plan.n_layers, "status_counts": counts,
        "fingerprint": hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
        "area_sum_um2": round(area_sum, 1), "drops": int(sum(arcs.values())), "columns": len(plan.columns),
        "paths": len(plan.paths), "predicted_features": int(plan.predicted_features()),
        "flag_counts": dict(sorted(flags.items())),
        "failure_ranges": [[fr.k0, fr.k1, fr.severity, list(fr.codes)] for fr in res.failure_ranges()][:40],
        "review": {k: v for k, v in r.items() if k not in ("wider", "sampled_layers")},
        "review_line": review_line(rec["model"], r),
        "per_layer": rows,
        "timings_s": {k: round(float(v), 2) for k, v in (getattr(res, "timings", None) or {}).items()},
        "seconds": round(time.time() - t0, 1)})
    return json.loads(json.dumps(rec, default=str))


# --------------------------------------------------------------------------- #
# one optimizer record (child process; the 1.6.0 baseline's command and `wp0_condense.opt_record`)
# --------------------------------------------------------------------------- #
def optimize_height_arg(model: str, h) -> str:
    if h == "native":
        return f"{round(_z_extent_mm(model) * 1000.0, 1):g}"
    return f"{h:g}" if isinstance(h, float) else str(h)


_JOINT_KEYS = ("bodies", "joints", "links", "fused_links", "links_bridged", "pin_links", "pinned_links",
               "loose_links", "separate_links", "moving_links", "assembled_links", "locked_links", "hooked_links",
               "unheld_links", "apart_links", "pin_apart_links", "chevron_joints", "bracket_joints", "hook_joints")


def parts_and_links(c: dict) -> Optional[dict]:
    """Parts made and links of an articulated design, from its operators' counts (the jointing and the bridging
    operators report them); None for a design no such operator made."""
    out = {}
    for r in c.get("ops") or []:
        ea = r.get("elements_after") or {}
        if r.get("op") in ("articulate_chevron",) or "links_bridged" in ea:
            for k in _JOINT_KEYS:
                if k in ea and isinstance(ea[k], (int, float)):
                    out[k] = int(ea[k])
    return out or None


def summary_record(d: dict) -> dict:
    """The record of one `optimize_summary.json` (the fields of the 1.6.0 baseline, plus parts and links)."""
    rec = {}
    o = d.get("original") or {}
    rec["original"] = {k: o.get(k) for k in ("fail_layers", "warn_layers", "elements")}
    rec["reasons"] = len(d.get("reasons") or [])
    rec["notes"] = [str(n)[:500] for n in (d.get("notes") or [])]
    if d.get("why"):
        rec["why"] = str(d["why"])[:500]
    cands = []
    for c in d.get("candidates") or []:
        m = c.get("metrics") or {}
        dev = m.get("deviation") or {}
        cand = {
            "name": c["name"], "intent_label": c.get("intent_label"),
            "fail": m.get("fail_layers"), "warn": m.get("warn_layers"),
            "material_ratio": m.get("volume_ratio"), "volume_iou": m.get("volume_iou"),
            "silhouette_iou": m.get("silhouette_iou"), "mean_dist_um": m.get("mean_dist_um"),
            "max_dist_um": m.get("max_dist_um"),
            "deviation": {k: dev.get(k) for k in ("largest_jut_um", "p95_jut_um", "printed_outside", "left_unprinted",
                                                  "match")},
            "elements": m.get("elements"), "features": m.get("features"), "print_time_s": m.get("print_time_s"),
            "element_losses": c.get("element_losses"), "detail_lost": c.get("detail_lost"),
            "ops": [{"op": r["op"], "summary": r.get("summary"), "details": r.get("details")} for r in c.get("ops") or []],
            "written": sorted((c.get("files") or {}).keys()), "refused": c.get("refused"),
            "stl_refused": c.get("stl_refused")}
        pl = parts_and_links(c)
        if pl is not None:
            cand["parts_links"] = pl
        cands.append(cand)
    rec["candidates"] = cands
    return rec


def optimize_record(model: str, h, work: str, timeout_s: int = OPT_TIMEOUT_S, keep: bool = False) -> dict:
    """Run the 1.6.0 baseline's optimizer command on one model in a child process and record what it offers.  Exit 0
    with no design = the model prints as it is; exit 1 = no design; no summary = an error (its last "error:" line)."""
    import shutil
    out = work + ".out"
    shutil.rmtree(out, ignore_errors=True)
    cmd = [sys.executable, "-m", "ajslice.cli", "optimize", model, *OPT_ARGS, "--height", optimize_height_arg(model, h),
           "--out", out]
    env = dict(os.environ, PYTHONPATH=str(TREE) + (os.pathsep + os.environ["PYTHONPATH"]
                                                   if os.environ.get("PYTHONPATH") else ""))
    t0 = time.time()
    rec = {}
    try:
        p = subprocess.run(cmd, cwd=str(TREE), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=timeout_s)
        log = p.stdout.decode("utf-8", errors="replace")
        rec["job_rc"], rec["exit"] = 0, p.returncode
    except subprocess.TimeoutExpired as e:
        log = (e.stdout or b"").decode("utf-8", errors="replace")
        rec["job_rc"], rec["exit"] = 124, None
    rec["seconds"] = int(round(time.time() - t0))
    Path(work + ".log").write_text(log, encoding="utf-8")
    sj = os.path.join(out, "optimize_summary.json")
    if not os.path.exists(sj):
        err = [ln for ln in log.splitlines() if ln.startswith("error:")]
        tail = log.strip().splitlines()[-2:] if log.strip() else []
        rec.update({"outcome": "error" if rec["job_rc"] != 124 else "timeout",
                    "error": (err[-1] if err else tail[0] if tail else "")[:400]})
    else:
        rec.update(summary_record(json.loads(Path(sj).read_text(encoding="utf-8"))))
        rec["outcome"] = "designs" if rec["candidates"] else ("prints as it is" if rec["exit"] == 0 else "no design")
    if not keep:
        shutil.rmtree(out, ignore_errors=True)
    return rec


# --------------------------------------------------------------------------- #
# record: resumable jobs, shared by any number of workers
# --------------------------------------------------------------------------- #
def _claim(path: str) -> bool:
    """Claim a job by creating its claim folder; a claim left by a worker that is gone (same machine, no such process)
    is taken over."""
    try:
        os.mkdir(path)
    except FileExistsError:
        owner = os.path.join(path, "owner")
        try:
            host, pid = Path(owner).read_text().split()
            if host == socket.gethostname() and not _alive(int(pid)):
                Path(owner).write_text(f"{socket.gethostname()} {os.getpid()}")
                return True
        except (OSError, ValueError):
            pass
        return False
    Path(path, "owner").write_text(f"{socket.gethostname()} {os.getpid()}")
    return True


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
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _release(path: str) -> None:
    try:
        os.remove(os.path.join(path, "owner"))
        os.rmdir(path)
    except OSError:
        pass


def _write_json(path: str, obj, **kw) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, **kw)
    os.replace(tmp, path)


def plan_jobs(items, presets, slices_only: bool) -> list:
    """[(kind, key, path, height, preset)] — the optimizer runs first (the long jobs), then the slices."""
    opt = [("opt", model_key(s, p, h), p, h, None) for s, p, h in items]
    sl = [("slice", model_key(s, p, h), p, h, pr) for s, p, h in items for pr in presets]
    return sl if slices_only else opt + sl


def job_file(work: str, job) -> str:
    kind, key, _p, _h, preset = job
    return os.path.join(work, key + (f"_{preset}.json" if kind == "slice" else ".opt.json"))


def run_jobs(jobs, work: str, timeout_s: int = OPT_TIMEOUT_S, keep: bool = False, log=print) -> dict:
    """Run every job not yet done and not claimed by another worker.  Returns counts of work (ran, done before,
    claimed elsewhere)."""
    n = collections.Counter()
    for job in jobs:
        kind, key, path, h, preset = job
        res = job_file(work, job)
        if os.path.exists(res):
            n["done before"] += 1
            continue
        os.makedirs(os.path.dirname(res), exist_ok=True)
        claim = res + ".claim"
        if not _claim(claim):
            n["claimed elsewhere"] += 1
            continue
        try:
            if os.path.exists(res):                 # finished by another worker between the check and the claim
                n["done before"] += 1
                continue
            t0 = time.time()
            if kind == "slice":
                rec = slice_record(path, h, preset)
            else:
                rec = optimize_record(path, h, res[:-len(".opt.json")] + ".opt", timeout_s=timeout_s, keep=keep)
            _write_json(res, rec, indent=1, ensure_ascii=False)
            n["ran"] += 1
            log(f"{kind} {key}" + (f" {preset}" if preset else "") + f": {rec.get('outcome')} "
                f"({time.time() - t0:.0f} s)")
        finally:
            _release(claim)
    return dict(n)


def condense(items, presets, work: str, setname: str, folders: dict, meta: dict) -> tuple:
    """The finished jobs → ({"meta", "models"}, {"meta", "rows", "layers"}) in the committed baselines' layout."""
    models, layers = {}, {}
    for s, p, h in items:
        key = model_key(s, p, h)
        rec = {"set": s, "folder": folders.get(s), "height_um": h, "slice": {}}
        for pr in presets:
            f = os.path.join(work, f"{key}_{pr}.json")
            if not os.path.exists(f):
                continue
            r = json.loads(Path(f).read_text(encoding="utf-8"))
            rows = r.pop("per_layer", None)
            rec["model"] = r["model"]
            rec["sha256"] = r["sha256"]
            rec["slice"][pr] = {k: v for k, v in r.items()
                                if k not in ("model", "sha256", "bytes", "version", "preset", "height_um")}
            if rows is not None:
                layers.setdefault(key, {})[pr] = rows
        f = os.path.join(work, key + ".opt.json")
        rec["optimize"] = json.loads(Path(f).read_text(encoding="utf-8")) if os.path.exists(f) else {"outcome": "not run"}
        if "model" not in rec:
            rec["model"] = os.path.basename(p)
        if not rec["slice"] and rec["optimize"].get("outcome") == "not run":
            continue
        models[key] = rec
    return ({"meta": meta, "models": dict(sorted(models.items()))},
            {"meta": meta, "rows": ROWS_DOC, "layers": dict(sorted(layers.items()))})


def _git_commit() -> Optional[str]:
    try:
        return subprocess.run(["git", "-C", str(TREE), "rev-parse", "--short", "HEAD"], stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=20).stdout.decode().strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def cmd_record(a) -> int:
    import ajslice
    if a.set == "synthetic":
        setname = "synthetic"
        items = synthetic_items()
        presets = tuple(a.presets.split(",")) if a.presets else SYNTHETIC_PRESETS
        folders = {s: f for s, f, _d in SYNTHETIC_SETS}
        skipped = []
    else:
        if not os.path.isdir(a.set):
            print(f"error: {a.set}: not 'synthetic' and not a folder", file=sys.stderr)
            return 2
        setname = a.name or os.path.basename(os.path.normpath(a.set))
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", setname):
            print(f"error: --name {setname!r}: letters, digits, _ . - only", file=sys.stderr)
            return 2
        try:
            heights = parse_heights(a.heights)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        items, skipped = folder_items(a.set, setname, heights, a.default_height)
        presets = tuple(a.presets.split(",")) if a.presets else FOLDER_PRESETS
        folders = {setname: None}
    items = [it for it in items if selected(model_key(*it), a.only)]
    for f, why in skipped:
        print(f"skipped {f}: {why}", file=sys.stderr)
    if not items:
        print("error: no model selected", file=sys.stderr)
        return 2
    out = os.path.abspath(a.out)
    work = os.path.join(out, "work")
    os.makedirs(work, exist_ok=True)
    jobs = plan_jobs(items, presets, a.slices_only)
    print(f"record {setname}: {len(items)} models, {len(jobs)} jobs "
          f"({sum(j[0] == 'opt' for j in jobs)} optimizer runs, {sum(j[0] == 'slice' for j in jobs)} slices) → {out}",
          file=sys.stderr)
    t0 = time.time()
    n = run_jobs(jobs, work, timeout_s=a.timeout, keep=a.keep_designs, log=lambda s: print(s, file=sys.stderr))
    # condense every item of the set this worker knows (not only --only's): two workers with different patterns
    # still write one complete file
    all_items = synthetic_items() if a.set == "synthetic" else folder_items(a.set, setname, parse_heights(a.heights),
                                                                           a.default_height)[0]
    meta = {"version": ajslice.__version__, "commit": _git_commit(), "recorded": time.strftime("%Y-%m-%d %H:%M"),
            "tool": "ajslice.baseline record", "note": "numbers are ours (the program's own calculations); seconds "
            "are reported only", "presets": list(presets),
            "slice": "ajslice.pipeline.slice_stl(model, profile, target_height_mm=height | as it is, workers=1); "
                     "preset 300 = droplet 30 µm, layer 2 µm, critical 40° given explicitly; other presets = the "
                     "preset's own values",
            "optimize": "python -m ajslice.cli optimize <model> " + " ".join(OPT_ARGS) + " --height <h>",
            "fingerprint": "sha256 of json.dumps of the per-layer rows " + ROWS_DOC}
    if skipped:
        meta["skipped"] = [f"{f}: {w}" for f, w in skipped]
    recs, lay = condense(all_items, presets, work, setname, folders, meta)
    _write_json(os.path.join(out, f"{setname}.json"), recs, indent=1, ensure_ascii=False)
    _write_json(os.path.join(out, f"{setname}_layers.json"), lay, separators=(",", ":"))
    print(f"record {setname}: ran {n.get('ran', 0)}, done before {n.get('done before', 0)}, claimed by another "
          f"worker {n.get('claimed elsewhere', 0)}; {len(recs['models'])} models in {setname}.json "
          f"({time.time() - t0:.0f} s)", file=sys.stderr)
    return 0


# --------------------------------------------------------------------------- #
# diff
# --------------------------------------------------------------------------- #
def load_record(path: str) -> dict:
    """{set name: (records, layers or None)} from a folder (every ``<set>.json`` in it) or one ``<set>.json``."""
    p = Path(path)
    files = [p] if p.is_file() else sorted(x for x in p.glob("*.json") if not x.name.endswith("_layers.json"))
    out = {}
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        if not isinstance(d, dict) or "models" not in d:
            continue
        lf = f.with_name(f.stem + "_layers.json")
        lay = json.loads(lf.read_text(encoding="utf-8")).get("layers") if lf.exists() else None
        out[f.stem] = (d, lay)
    if not out:
        raise FileNotFoundError(f"{path}: no baseline record (<set>.json with a 'models' table)")
    return out


_NUM = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
_PATH = re.compile(r"(?:[A-Za-z]:)?(?:[\\/][^\s\\/'\"]+){2,}")


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _close(a, b, kind: str) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if not (_num(a) and _num(b)):
        return a == b
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if kind == "area":
        return abs(a - b) <= AREA_REL * max(abs(a), abs(b)) + 1e-9
    if kind == "um":
        return abs(a - b) <= LENGTH_UM + 1e-9
    if kind == "ratio":
        return abs(a - b) <= RATIO_ABS + 1e-12
    return a == b


def _text_same(a, b) -> bool:
    """Two sentences are the same when their words match and each number is within ± 1 (paths ignored)."""
    if a == b:
        return True
    if not isinstance(a, str) or not isinstance(b, str):
        return a == b
    a, b = _PATH.sub("<path>", a), _PATH.sub("<path>", b)
    if _NUM.sub("#", a) != _NUM.sub("#", b):
        return False
    na, nb = _NUM.findall(a), _NUM.findall(b)
    for x, y in zip(na, nb):
        try:
            if abs(float(x.replace(",", "")) - float(y.replace(",", ""))) > TEXT_NUM_ABS + 1e-9:
                return False
        except ValueError:
            if x != y:
                return False
    return True


def _texts_same(a, b) -> bool:
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_text_same(x, y) for x, y in zip(a, b))
    return _text_same(a, b)


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.6g}"
    s = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else repr(v)
    return s if len(s) <= 160 else s[:157] + "…"


#: review numbers: kind of each (anything not named is compared exactly)
_REVIEW_KIND = {"deposit_over_design": "ratio", "printed_outside": "ratio", "step_um": "um",
                "wider_largest_um": "um", "jut_band_largest_um": "um"}
#: slice fields compared, with their kind (seconds, timings, the review line and the version are not compared: the
#: line is the review numbers in words)
_SLICE_FIELDS = (("outcome", "exact"), ("error", "text"), ("profile", "exact"), ("layers", "exact"),
                 ("status_counts", "exact"), ("area_sum_um2", "area"), ("drops", "exact"), ("columns", "exact"),
                 ("paths", "exact"), ("predicted_features", "exact"), ("flag_counts", "exact"),
                 ("failure_ranges", "exact"))
_CAND_FIELDS = (("intent_label", "exact"), ("fail", "exact"), ("warn", "exact"), ("material_ratio", "ratio"),
                ("volume_iou", "ratio"), ("mean_dist_um", "um"), ("max_dist_um", "um"), ("elements", "exact"),
                ("features", "exact"), ("print_time_s", "area"), ("element_losses", "text"),
                ("detail_lost", "exact"), ("written", "exact"), ("refused", "text"), ("stl_refused", "text"),
                ("parts_links", "exact"))
_DEV_KIND = {"largest_jut_um": "um", "p95_jut_um": "um", "printed_outside": "ratio", "left_unprinted": "ratio",
             "match": "ratio"}


def _cmp(out: list, where: str, a, b, kind: str) -> None:
    if kind == "text":
        if not _texts_same(a, b):
            out.append(f"{where}: {_fmt(a)} → {_fmt(b)}")
    elif kind in ("area", "um", "ratio"):
        if not _close(a, b, kind):
            out.append(f"{where}: {_fmt(a)} → {_fmt(b)}")
    elif a != b:
        out.append(f"{where}: {_fmt(a)} → {_fmt(b)}")


def diff_rows(ra: list, rb: list) -> list:
    """Per-layer rows: the layer count, then each layer's drops, paths and status exactly and its area ± 0.5 %."""
    out = []
    if len(ra) != len(rb):
        return [f"per-layer rows: {len(ra)} → {len(rb)} layers"]
    bad = collections.defaultdict(list)
    for x, y in zip(ra, rb):
        k = x[0]
        if x[0] != y[0]:
            bad["layer index"].append(k)
        if not _close(x[1], y[1], "area"):
            bad["design area"].append(k)
        for j, what in ((2, "drops"), (3, "paths"), (4, "status")):
            if x[j] != y[j]:
                bad[what].append(k)
    for what, ks in bad.items():
        first = next(i for i, x in enumerate(ra) if x[0] == ks[0])
        out.append(f"per-layer {what} differs on {len(ks)} layer(s), first k={ks[0]}: "
                   f"{_fmt(ra[first])} → {_fmt(rb[first])}")
    return out


def diff_slice(sa: dict, sb: dict, rows_a, rows_b) -> list:
    out = []
    for f, kind in _SLICE_FIELDS:
        if f in sa or f in sb:
            _cmp(out, f, sa.get(f), sb.get(f), kind)
    ra, rb = sa.get("review") or {}, sb.get("review") or {}
    for k in sorted(set(ra) | set(rb)):
        if k == "name":
            continue
        _cmp(out, f"review {k}", ra.get(k), rb.get(k), _REVIEW_KIND.get(k, "exact"))
    if sa.get("fingerprint") != sb.get("fingerprint"):
        if rows_a is not None and rows_b is not None:
            out += diff_rows(rows_a, rows_b)      # within the tolerances: not a difference
        else:
            out.append("fingerprint differs (no per-layer rows on one side to compare with a tolerance)")
    return out


def diff_optimize(oa: dict, ob: dict) -> list:
    out = []
    for f, kind in (("outcome", "exact"), ("exit", "exact"), ("error", "text"), ("original", "exact"),
                    ("reasons", "exact"), ("why", "text"), ("notes", "text")):
        if f in oa or f in ob:
            _cmp(out, f, oa.get(f), ob.get(f), kind)
    ca, cb = oa.get("candidates") or [], ob.get("candidates") or []
    na, nb = [c["name"] for c in ca], [c["name"] for c in cb]
    if na != nb:
        out.append(f"designs: {_fmt(na)} → {_fmt(nb)}")
    bya = {c["name"]: c for c in ca}
    for c in cb:
        if c["name"] not in bya:
            continue
        a, n = bya[c["name"]], c["name"]
        for f, kind in _CAND_FIELDS:
            if f == "parts_links" and (f not in a or f not in c):
                continue                           # recorded since the baseline tool; older records lack it
            if f in a or f in c:
                _cmp(out, f"design '{n}' {f}", a.get(f), c.get(f), kind)
        sa, sb = a.get("silhouette_iou") or {}, c.get("silhouette_iou") or {}
        for k in sorted(set(sa) | set(sb)):
            _cmp(out, f"design '{n}' outline match {k}", sa.get(k), sb.get(k), "ratio")
        da, db = a.get("deviation") or {}, c.get("deviation") or {}
        for k in sorted(set(da) | set(db)):
            _cmp(out, f"design '{n}' deviation {k}", da.get(k), db.get(k), _DEV_KIND.get(k, "exact"))
        oa_, ob_ = a.get("ops") or [], c.get("ops") or []
        if [r.get("op") for r in oa_] != [r.get("op") for r in ob_]:
            out.append(f"design '{n}' operators: {_fmt([r.get('op') for r in oa_])} → "
                       f"{_fmt([r.get('op') for r in ob_])}")
        else:
            for i, (x, y) in enumerate(zip(oa_, ob_)):
                _cmp(out, f"design '{n}' {x.get('op')} summary", x.get("summary"), y.get("summary"), "text")
                dx, dy = x.get("details") or [], y.get("details") or []
                if not _texts_same(dx, dy):
                    j = next((j for j, (p, q) in enumerate(zip(dx, dy)) if not _text_same(p, q)), min(len(dx), len(dy)))
                    out.append(f"design '{n}' {x.get('op')} line {j + 1} of {len(dx)} → {len(dy)}: "
                               f"{_fmt(dx[j] if j < len(dx) else None)} → {_fmt(dy[j] if j < len(dy) else None)}")
    return out


def diff_records(old: dict, new: dict, common: bool = False) -> tuple:
    """(lines, number of models that differ, models compared).  ``old`` / ``new``: {set: (records, layers)}."""
    lines, n_diff, n_cmp = [], 0, 0
    for s in sorted(set(old) | set(new)):
        if s not in old or s not in new:
            if not common:
                lines.append(f"{s}: only in {'new' if s in new else 'old'}")
                n_diff += 1
            continue
        (da, la), (db, lb) = old[s], new[s]
        ma, mb = da["models"], db["models"]
        keys = sorted(set(ma) & set(mb)) if common else sorted(set(ma) | set(mb))
        for key in keys:
            if key not in ma or key not in mb:
                lines.append(f"{key}: only in {'new' if key in mb else 'old'}")
                n_diff += 1
                continue
            a, b = ma[key], mb[key]
            n_cmp += 1
            d = []
            if a.get("sha256") != b.get("sha256") and a.get("sha256") and b.get("sha256"):
                d.append("the model file differs (sha256)")
            if a.get("height_um") != b.get("height_um"):
                d.append(f"height: {_fmt(a.get('height_um'))} → {_fmt(b.get('height_um'))}")
            sa, sb = a.get("slice") or {}, b.get("slice") or {}
            for pr in sorted(set(sa) | set(sb)):
                if pr not in sa or pr not in sb:
                    if not common:
                        d.append(f"slice {pr}: only in {'new' if pr in sb else 'old'}")
                    continue
                ra = ((la or {}).get(key) or {}).get(pr)
                rb = ((lb or {}).get(key) or {}).get(pr)
                d += [f"slice {pr} {x}" for x in diff_slice(sa[pr], sb[pr], ra, rb)]
            oa, ob = a.get("optimize") or {}, b.get("optimize") or {}
            if common and "not run" in (oa.get("outcome"), ob.get("outcome")):
                pass
            else:
                d += [f"designs {x}" if not x.startswith("design") else x for x in diff_optimize(oa, ob)]
            if d:
                n_diff += 1
                lines.append(f"{key}:")
                lines += [f"  {x}" for x in d]
    return lines, n_diff, n_cmp


def cmd_diff(a) -> int:
    try:
        old, new = load_record(a.old), load_record(a.new)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    lines, n_diff, n_cmp = diff_records(old, new, common=a.common)
    for ln in lines:
        print(ln)
    print(f"baseline diff: {n_diff} model(s) differ; {n_cmp} compared "
          f"(areas ± {100 * AREA_REL:g} %, lengths ± {LENGTH_UM:g} µm, ratios ± {RATIO_ABS:g}; seconds, dates and "
          f"paths not compared)" + ("; models in one record only: skipped (--common)" if a.common else ""))
    return 1 if n_diff else 0


# --------------------------------------------------------------------------- #
def build_parser(p: Optional[argparse.ArgumentParser] = None) -> argparse.ArgumentParser:
    p = p or argparse.ArgumentParser(prog="ajslice baseline",
                                     description="record what this version does on a set of models; diff two records")
    sub = p.add_subparsers(dest="baseline_cmd", required=True)
    r = sub.add_parser("record", help="record a set: 'synthetic' (the committed fixtures) or a folder of STLs")
    r.add_argument("set", help="'synthetic' or a folder of STL files")
    r.add_argument("--out", required=True, help="output folder (resumable: finished jobs are kept in <out>/work)")
    r.add_argument("--only", action="append", default=[], metavar="PATTERN",
                   help="only models whose key or name matches (glob, or substring); repeatable")
    r.add_argument("--slices-only", action="store_true", dest="slices_only", help="the slices, no optimizer run")
    r.add_argument("--presets", help="comma-separated presets (default: 300,300-LFP,300-NMC for synthetic; 300 for a "
                                     "folder)")
    r.add_argument("--name", help="a folder set's name (default: the folder's name); keys are <name>/<model>_<height>")
    r.add_argument("--heights", help="a folder set's heights µm: 'stem=470;other=220,400' or a JSON file")
    r.add_argument("--default-height", dest="default_height", type=float,
                   help="height µm for a folder model taller than 1 mm with no --heights entry (else it is skipped)")
    r.add_argument("--timeout", type=int, default=OPT_TIMEOUT_S, help="seconds per optimizer run (default 5400)")
    r.add_argument("--keep-designs", action="store_true", dest="keep_designs",
                   help="keep each optimizer run's design folders under <out>/work")
    r.set_defaults(func=cmd_record)
    d = sub.add_parser("diff", help="what changed between two records (a folder or a <set>.json)")
    d.add_argument("old")
    d.add_argument("new")
    d.add_argument("--common", action="store_true",
                   help="compare only the models, presets and optimizer runs both records hold")
    d.set_defaults(func=cmd_diff)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    return int(a.func(a) or 0)


if __name__ == "__main__":
    sys.exit(main())
