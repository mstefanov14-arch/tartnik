"""
kit/lean_study.py — (v1.7): can a linked model print as modelled if the WHOLE model is leaned?

A study, not a feature: nothing here is called by the program.  For one model, one preset and one size it leans the
whole model about a horizontal axis (x, y and the two diagonals, every 10° from 0° to 90°, plus the ways up
`ajslice.orient.candidate_poses` proposes), and slices each leaned model with the program's own pipeline exactly as
`slice --orient best` slices a turned model: `pipeline.slice_stl(path, profile, scale=s, pose=Pose(down))`, the
scale s being the one the as-loaded model gets at the asked height (a lean keeps every part's size; the leaned model
prints at its own height).  No redesign, no support added.

Per lean it records (every number ours, from the program's own slice and verdicts):
- the FAIL / WARN layer counts, the failure ranges and the FAIL / WARN flag codes (the support check, the rules);
- the bodies as printed: `optimize.stack.stack_from_plan` of the slice -> `optimize.hold.stack_bodies` (the joint
  code's body count; crumbs under its share left out), against the bodies of the model (trimesh split);
- the smallest same-layer gap between two bodies (`optimize.joints._min_gap`) against the preset's print gap
  (`optimize.joints.joint_gap_mm`, ceramic, at the slice's layer count — the gap G5 keeps between parts);
- per body: its first layer, whether anything is deposited under it there (the layer below, any body), and the
  program's verdict on that layer — a part that starts in mid-air can never print;
- per FAIL range: which body its FAIL flags sit on (the body section nearest the flag's xy);
- the height it prints at, the layers, the print time estimate (`summary()["print_time"]`), seconds.

One result file per run (resumable: a run whose file exists is not run again).  `drive` runs the missing runs one
by one, each in its own process under the machine's lock helper (`heavy`), never a batch under one lock.

Usage (from the worktree, PYTHONPATH = the worktree):
  python kit/lean_study.py plan  --model M --height H --preset P [--crit C] [--leans all|LIST] --out DIR
  python kit/lean_study.py one   --model M --height H --preset P [--crit C] --lean NAME --out DIR
  python kit/lean_study.py drive --model M --height H --preset P [--crit C] [--leans …] --out DIR [--heavy PATH]
  python kit/lean_study.py table --out DIR [--md FILE]
  python kit/lean_study.py pic   --model M --height H --preset P [--crit C] --lean NAME --out DIR --png FILE
  python kit/lean_study.py summary --out DIR [--crit-out DIR2] [--md FILE]
  python kit/lean_study.py explain --model M --height H --preset P [--crit C] --lean NAME --out DIR [--layers K,…]
Lean names: "x30" (30° about +x), "y60", "d+40" (about the (1,1,0) diagonal), "d-40" (about (1,-1,0)), "asloaded",
"cand3" (the 4th pose of candidate_poses).  Synthetic test models only.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import subprocess
import sys
import time
import warnings

import numpy as np

AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0),
        "d+": (1 / math.sqrt(2), 1 / math.sqrt(2), 0.0), "d-": (1 / math.sqrt(2), -1 / math.sqrt(2), 0.0)}
ANGLES = tuple(range(10, 91, 10))
HEAVY = "heavy"                 # the machine-lock wrapper on PATH (`drive --heavy PATH` names another)
RUN_TIMEOUT_S = 1200                       # the brief: a run over 20 minutes is reported, not waited for


# --------------------------------------------------------------------------- #
# the profile and the leans
# --------------------------------------------------------------------------- #
def profile_for(preset: str, crit=None):
    """`ajslice.baseline._profile` (preset 300 = droplet 30 µm, layer 2 µm, critical 40° given explicitly), with
    the critical angle replaced when `crit` is given (the CLI's --crit)."""
    from ajslice.baseline import _profile
    from ajslice.model import ProcessProfile
    P = _profile(preset)
    if crit is None:
        return P
    if preset == "300":
        return ProcessProfile.from_nozzle(300, droplet_um=30.0, layer_height_um=2.0, critical_angle_deg=float(crit))
    return ProcessProfile.from_nozzle(preset, critical_angle_deg=float(crit))


def lean_down(axis: str, deg: float) -> tuple:
    """The direction, in the file's axes, that points down after the model is turned `deg` about `axis` (right
    hand): R⁻¹ · (0, 0, −1).  `orient.Pose(down)` turns by the smallest rotation that points it down — for a
    horizontal axis that is exactly this lean."""
    import trimesh
    R = trimesh.transformations.rotation_matrix(math.radians(-deg), AXES[axis])[:3, :3]
    d = R @ np.array([0.0, 0.0, -1.0])
    return tuple(float(x) for x in d)


def all_leans(mesh) -> list:
    """[(name, Pose, text)] — as loaded, the four axes × ANGLES, then candidate_poses' other ways up (same down
    direction as a lean already listed: kept once, under the lean's name)."""
    from ajslice.orient import Pose, candidate_poses
    out = [("asloaded", Pose((0.0, 0.0, -1.0), "as loaded"), "as loaded")]
    for ax in AXES:
        for a in ANGLES:
            out.append((f"{ax}{a}", Pose(lean_down(ax, a), "lean"), f"leaned {a}° about {ax}"))
    cands, _notes = candidate_poses(mesh)
    for i, p in enumerate(cands):
        same = [n for n, q, _t in out if float(np.dot(p.d, q.d)) > 1.0 - 1e-9]
        if same:
            continue
        out.append((f"cand{i}", p, f"candidate_poses #{i} ({p.source}): {p.text()}"))
    return out


def run_key(model: str, height, preset: str, crit, lean: str) -> str:
    stem = os.path.splitext(os.path.basename(model))[0]
    return f"{stem}_h{height}_{preset}" + (f"_c{crit}" if crit is not None else "") + f"_{lean}"


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #
def _bodies_as_printed(res):
    from ajslice.optimize.hold import stack_bodies
    from ajslice.optimize.stack import stack_from_plan
    stack = stack_from_plan(res.plan)
    return stack, stack_bodies(stack)


#: a part that starts in mid-air counts as caught when the program FAILs that part within this many layers of its
#: first layer (its first section is often a point the slicer drops as noise; the next layers are the part) [ASSUMED]
CAUGHT_WITHIN_LAYERS = 5


def _caught(s_: dict) -> bool:
    ff = s_.get("first_fail_on_body")
    return s_.get("verdict") == "fail" or (ff is not None and ff - s_["first_layer"] <= CAUGHT_WITHIN_LAYERS)


def _first_layer(body) -> int:
    for k, s in enumerate(body):
        if s is not None and not s.is_empty:
            return k
    return -1


def one(model: str, height, preset: str, crit, lean: str) -> dict:
    import shapely
    import trimesh

    import ajslice
    from ajslice.io.stl import load_mesh
    from ajslice.optimize.joints import _min_gap, joint_gap_mm
    from ajslice.pipeline import slice_stl
    P = profile_for(preset, crit)
    m0 = load_mesh(model)
    leans = {n: (p, t) for n, p, t in all_leans(m0)}
    pose, text = leans[lean]
    s = float(height) / 1000.0 / float(m0.extents[2])           # the as-loaded run's scale (cli._orient_best)
    n_model_bodies = len(m0.split(only_watertight=False))
    rec = {"version": ajslice.__version__, "model": os.path.basename(model), "height_um_asked": float(height),
           "preset": preset, "crit_given": crit, "lean": lean, "lean_text": text,
           "down": [round(x, 6) for x in pose.d], "pose_angle_deg": round(pose.angle_deg, 3), "scale": s,
           "profile": {"droplet_um": P.droplet_um, "layer_height_um": P.layer_height_um,
                       "critical_angle_deg": P.critical_angle_deg, "line_width_um": P.line_width_um,
                       "clearance_um": P.clearance_um},
           "model_bodies": n_model_bodies}
    t0 = time.time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = slice_stl(model, P, scale=s, pose=None if pose.is_as_loaded() else pose, workers=1)
    except Exception as e:                       # the slicer's own refusal is an outcome
        rec.update({"outcome": "error", "error": (type(e).__name__ + ": " + str(e))[:400],
                    "seconds": round(time.time() - t0, 1)})
        return rec
    t_slice = time.time() - t0
    plan = res.plan
    counts = res.layer_status_counts()
    status = {st.k: (st.severity, list(st.codes)) for st in res.layer_status()}
    flags = {}
    for f in plan.flags:
        sev = getattr(f.severity, "value", f.severity)
        if str(sev).lower() in ("fail", "warn"):
            key = f"{str(sev).upper()}:{f.code}"
            flags[key] = flags.get(key, 0) + 1
    zs = {int(L.k): float(L.z_mm) for L in plan.layers}
    # bodies as printed (the joint code's own count) and the gap between them
    stack, bodies = _bodies_as_printed(res)
    nl = len(plan.layers)
    g, g_how = joint_gap_mm(P, "ceramic", n_layers=nl)
    pairs = []
    for i in range(len(bodies)):
        for j in range(i + 1, len(bodies)):
            d, kb = _min_gap(bodies[i], bodies[j])
            pairs.append({"a": i, "b": j, "gap_um": None if not math.isfinite(d) else round(d * 1000, 2),
                          "k": kb})
    finite = [p for p in pairs if p["gap_um"] is not None]
    min_gap = min(finite, key=lambda p: p["gap_um"]) if finite else None
    # per body: where it starts and whether anything is under it there
    starts = []
    kidx = {int(L.k): i for i, L in enumerate(plan.layers)}
    for bi, b in enumerate(bodies):
        k0 = _first_layer(b)
        if k0 < 0:
            continue
        sec = b[k0]
        below_area = 0.0
        if k0 > 0:
            under = stack.sections[k0 - 1]
            if under is not None and not under.is_empty:
                below_area = float(sec.intersection(under).area)
        k_plan = int(plan.layers[k0].k) if k0 < nl else None
        sev, codes = status.get(k_plan, ("?", []))
        starts.append({"body": bi, "first_layer": k0, "z_um": round(zs.get(k_plan, float("nan")) * 1000, 2),
                       "on_plate": k0 == 0, "area_um2": round(float(sec.area) * 1e6, 1),
                       "deposit_under_um2": round(below_area * 1e6, 1), "verdict": sev, "codes": codes,
                       "layer_count": sum(1 for x in b if x is not None and not x.is_empty)})
    # which body each FAIL flag sits on
    fail_by_body: dict = {}
    for f in plan.flags:
        if str(getattr(f.severity, "value", f.severity)).lower() != "fail" or f.k is None or f.xy_mm is None:
            continue
        i = kidx.get(int(f.k))
        if i is None:
            continue
        pt = shapely.Point(float(f.xy_mm[0]), float(f.xy_mm[1]))
        best, bb = math.inf, None
        for bi, b in enumerate(bodies):
            if i < len(b) and b[i] is not None and not b[i].is_empty:
                dd = float(b[i].distance(pt))
                if dd < best:
                    best, bb = dd, bi
        e = fail_by_body.setdefault(str(bb), {"flags": 0, "codes": {}, "k_min": None, "k_max": None})
        e["flags"] += 1
        e["codes"][f.code] = e["codes"].get(f.code, 0) + 1
        e["k_min"] = int(f.k) if e["k_min"] is None else min(e["k_min"], int(f.k))
        e["k_max"] = int(f.k) if e["k_max"] is None else max(e["k_max"], int(f.k))
    # a part that starts in mid-air: does the program FAIL it, on its first layer or soon after?
    for s_ in starts:
        s_["first_fail_on_body"] = (fail_by_body.get(str(s_["body"])) or {}).get("k_min")
    # per body: its layer range (relative position: a FAIL near the start or the top of a body)
    body_ranges = []
    for bi, b in enumerate(bodies):
        ks = [k for k, x in enumerate(b) if x is not None and not x.is_empty]
        body_ranges.append([ks[0], ks[-1]] if ks else None)
    try:
        pt_block = res.summary().get("print_time") or {}
    except Exception as e:                       # report, never fatal
        pt_block = {"error": f"{type(e).__name__}: {e}"}
    ext = res.mesh.extents if res.mesh is not None else None
    fails = int(counts.get("fail", 0))
    sep = len(bodies) == n_model_bodies
    gap_ok = (min_gap is None) or (min_gap["gap_um"] >= g * 1000 * (1 - 1e-6))
    mid_air = [s_ for s_ in starts if not s_["on_plate"] and s_["deposit_under_um2"] <= 0.0]
    rec.update({
        "outcome": "sliced", "layers": nl, "status_counts": counts,
        "height_um": round(float(ext[2]) * 1000, 2) if ext is not None else None,
        "extents_um": [round(float(x) * 1000, 2) for x in ext] if ext is not None else None,
        "failure_ranges": [[fr.k0, fr.k1, fr.severity, list(fr.codes)] for fr in res.failure_ranges()][:60],
        "flag_counts": dict(sorted(flags.items())),
        "fail_layers": sorted(k for k, v in status.items() if v[0] == "fail"),
        "bodies_as_printed": len(bodies), "body_ranges": body_ranges,
        "print_gap_um": round(g * 1000, 2), "print_gap_how": g_how,
        "pair_gaps": pairs, "min_gap": min_gap,
        "body_starts": starts, "mid_air_starts": len(mid_air),
        "mid_air_caught": all(_caught(s_) for s_ in mid_air) if mid_air else None,
        "fail_by_body": fail_by_body,
        "print_time_s": pt_block.get("total_seconds", pt_block.get("seconds")),
        "print_time_text": pt_block.get("total_text") or pt_block.get("text"),
        "verdict": ("prints as modelled" if fails == 0 and sep and gap_ok else
                    "; ".join(x for x in (f"{fails} FAIL layers" if fails else "",
                                          f"{len(bodies)} of {n_model_bodies} bodies (parts fuse)" if not sep else "",
                                          (f"parts {min_gap['gap_um']:.0f} µm apart < print gap {g * 1000:.0f} µm"
                                           if not gap_ok else "")) if x)),
        "seconds_slice": round(t_slice, 1), "seconds": round(time.time() - t0, 1)})
    return json.loads(json.dumps(rec, default=str))


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
def _leans_of(a, mesh=None) -> list:
    from ajslice.io.stl import load_mesh
    names = [n for n, _p, _t in all_leans(mesh if mesh is not None else load_mesh(a.model))]
    if a.leans and a.leans != "all":
        want = a.leans.split(",")
        names = [n for n in names if n in want]
    return names


def _crit(a):
    return None if a.crit is None else (int(a.crit) if float(a.crit).is_integer() else float(a.crit))


def cmd_plan(a) -> int:
    for n in _leans_of(a):
        k = run_key(a.model, a.height, a.preset, _crit(a), n)
        print(n, "done" if os.path.exists(os.path.join(a.out, k + ".json")) else "todo")
    return 0


def _group(n: str) -> str:
    """The lock unit of a lean: the lean alone (one run per lock, never a batch under one lock)."""
    return n


def cmd_one(a) -> int:
    """One run per lean (one result file each); `--lean` may list several (`drive` passes one)."""
    os.makedirs(a.out, exist_ok=True)
    for n in a.lean.split(","):
        k = run_key(a.model, a.height, a.preset, _crit(a), n)
        path = os.path.join(a.out, k + ".json")
        if os.path.exists(path):
            print("done already:", path)
            continue
        rec = one(a.model, a.height, a.preset, _crit(a), n)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, path)
        print(k, rec.get("outcome"), rec.get("status_counts"), rec.get("bodies_as_printed"), rec.get("verdict"),
              f"{rec.get('seconds')} s", flush=True)
    return 0


def cmd_drive(a) -> int:
    """The missing runs, one by one, each in its own process under the lock helper (one run per lock)."""
    os.makedirs(a.out, exist_ok=True)
    here = os.path.abspath(__file__)
    todo: dict = {}
    for n in _leans_of(a):
        if not os.path.exists(os.path.join(a.out, run_key(a.model, a.height, a.preset, _crit(a), n) + ".json")):
            todo.setdefault(_group(n), []).append(n)
    for grp, names in todo.items():
        cmd = [a.heavy, "timeout", str(RUN_TIMEOUT_S * len(names)), sys.executable, here, "one", "--model", a.model,
               "--height", str(a.height), "--preset", a.preset, "--lean", ",".join(names), "--out", a.out]
        if a.crit is not None:
            cmd += ["--crit", str(a.crit)]
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True)
        sys.stdout.write(r.stdout)
        for n in names:
            path = os.path.join(a.out, run_key(a.model, a.height, a.preset, _crit(a), n) + ".json")
            if os.path.exists(path):
                continue
            why = "timeout" if r.returncode == 124 else (r.stderr.strip().splitlines() or ["?"])[-1][:300]
            with open(path, "w") as f:
                json.dump({"model": os.path.basename(a.model), "height_um_asked": a.height, "preset": a.preset,
                           "crit_given": _crit(a), "lean": n, "outcome": "run failed", "error": why,
                           "returncode": r.returncode, "seconds": round(time.time() - t0, 1)}, f, indent=1)
            print(f"{n} run failed: {why}", flush=True)
            break                                  # the rest of the series is tried again on the next drive
        sys.stdout.flush()
    return 0


def _upgrade(r: dict) -> dict:
    """Records written before `first_fail_on_body` existed: the same field from their own `fail_by_body`."""
    if r.get("outcome") != "sliced":
        return r
    for s_ in r.get("body_starts", []):
        if "first_fail_on_body" not in s_:
            s_["first_fail_on_body"] = (r.get("fail_by_body", {}).get(str(s_["body"])) or {}).get("k_min")
    ma = [s_ for s_ in r.get("body_starts", []) if not s_["on_plate"] and s_["deposit_under_um2"] <= 0.0]
    r["mid_air_caught"] = all(_caught(s_) for s_ in ma) if ma else None
    return r


def _load(out: str) -> list:
    recs = []
    for p in sorted(glob.glob(os.path.join(out, "*.json"))):
        with open(p) as f:
            recs.append(_upgrade(json.load(f)))
    return recs


def _lean_sort(n: str) -> tuple:
    if n == "asloaded":
        return (0, "", 0)
    if n.startswith("cand"):
        return (2, "", int(n[4:]))
    ax = n.rstrip("0123456789")
    return (1, ax, int(n[len(ax):]))


def cmd_table(a) -> int:
    recs = _load(a.out)
    groups: dict = {}
    for r in recs:
        groups.setdefault((r["model"], r["height_um_asked"], r["preset"], r.get("crit_given")), []).append(r)
    lines = []
    for key in sorted(groups, key=lambda t: (t[0], float(t[1]), t[2], -1 if t[3] is None else float(t[3]))):
        rs = sorted(groups[key], key=lambda r: _lean_sort(r["lean"]))
        mdl, h, pr, c = key
        lines.append(f"\n#### {mdl} at {h:g} µm, preset {pr}" + (f", critical {c}°" if c is not None else "") + "\n")
        lines.append("| lean | prints at (µm) | layers | FAIL | WARN | FAIL codes | bodies (model → printed) | "
                     "smallest gap / print gap (µm) | mid-air starts (caught) | print time (est.) | verdict |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rs:
            if r.get("outcome") != "sliced":
                lines.append(f"| {r['lean']} | — | — | — | — | — | — | — | — | — | {r.get('outcome')}: "
                             f"{str(r.get('error'))[:80]} |")
                continue
            sc = r["status_counts"]
            fc = ", ".join(f"{k.split(':')[1]} {v}" for k, v in r["flag_counts"].items() if k.startswith("FAIL"))
            mg = r.get("min_gap")
            gap = (f"{mg['gap_um']:.1f} / {r['print_gap_um']:.1f}" if mg else f"— / {r['print_gap_um']:.1f}")
            ma = r.get("mid_air_starts", 0)
            mac = "" if not ma else (" (yes)" if r.get("mid_air_caught") else " (NO)")
            pt = r.get("print_time_s")
            lines.append(f"| {r['lean']} | {r['height_um']:.0f} | {r['layers']} | {sc.get('fail', 0)} | "
                         f"{sc.get('warn', 0)} | {fc or '—'} | {r['model_bodies']} → {r['bodies_as_printed']} | {gap} | "
                         f"{ma}{mac} | {'—' if pt is None else f'{pt / 60:.1f} min'} | {r['verdict']} |")
    txt = "\n".join(lines) + "\n"
    if a.md:
        with open(a.md, "w") as f:
            f.write(txt)
    print(txt)
    return 0


def _fw(r) -> str:
    if r is None:
        return "—"
    if r.get("outcome") != "sliced":
        return str(r.get("outcome"))
    sc = r["status_counts"]
    fused = "" if r["bodies_as_printed"] == r["model_bodies"] else (f" fused {r['model_bodies']}→{r['bodies_as_printed']}"
                                                                  if r["bodies_as_printed"] < r["model_bodies"] else
                                                                  f" bodies {r['model_bodies']}→{r['bodies_as_printed']}")
    return f"{sc.get('fail', 0)} / {sc.get('warn', 0)}{fused}"


def cmd_summary(a) -> int:
    """One compact table per model and size (rows: leans; columns: FAIL / WARN layers at each preset, bodies fused,
    smallest gap and mid-air starts at preset 300), then the critical-angle sweep (`--crit-out`)."""
    recs = [r for r in _load(a.out) if r.get("crit_given") is None]
    by: dict = {}
    for r in recs:
        by.setdefault((r["model"], r["height_um_asked"]), {})[(r["lean"], r["preset"])] = r
    presets = ("300", "300-LFP", "300-NMC")
    lines = []
    for (mdl, h) in sorted(by, key=lambda t: (t[0], float(t[1]))):
        d = by[(mdl, h)]
        leans = sorted({ln for ln, _p in d}, key=_lean_sort)
        r0 = d.get(("asloaded", "300"))
        lines.append(f"\n#### {mdl} at {h:g} µm (as loaded; {r0['model_bodies'] if r0 else '?'} bodies in the model)\n")
        lines.append("| lean | prints at (µm) | 300: FAIL / WARN | 300-LFP: FAIL / WARN | 300-NMC: FAIL / WARN | "
                     "smallest gap (µm, 300) | mid-air starts (300) | print time (est., 300) |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for ln in leans:
            r = d.get((ln, "300"))
            ok = r is not None and r.get("outcome") == "sliced"
            mg = (r.get("min_gap") or {}).get("gap_um") if ok else None
            pt = r.get("print_time_s") if ok else None
            txt = ln if not ok or not ln.startswith("cand") else f"{ln} ({r['lean_text'].split(': ', 1)[-1]})"
            lines.append(f"| {txt} | {r['height_um']:.0f} | " if ok else f"| {txt} | — | ")
            lines[-1] += " | ".join(_fw(d.get((ln, p))) for p in presets) + \
                f" | {'—' if mg is None else f'{mg:.1f}'} | {r.get('mid_air_starts', '—') if ok else '—'} | " \
                f"{'—' if pt is None else f'{pt / 60:.0f} min'} |"
        gaps = sorted({(p, d[k]["print_gap_um"]) for k in d for p in [k[1]] if d[k].get("outcome") == "sliced"})
        lines.append("\nprint gap (joints.joint_gap_mm, ceramic, at the run's layers): "
                     + "; ".join(f"{p} {g:.1f} µm" for p, g in gaps) + " (ours)")
    if a.crit_out:
        cr = [r for r in _load(a.crit_out)]
        cb: dict = {}
        for r in cr:
            cb.setdefault((r["model"], r["height_um_asked"], r["lean"]), {})[float(r["crit_given"])] = r
        crits = sorted({float(r["crit_given"]) for r in cr})
        lines.append("\n#### Critical-angle sweep, preset 300 (droplet 30 µm, layer 2 µm), FAIL / WARN layers\n")
        lines.append("| model | size (µm) | lean | " + " | ".join(f"{c:g}°" for c in crits) + " | smallest with 0 FAIL "
                     "and separate bodies |")
        lines.append("|---|---|---|" + "---|" * len(crits) + "---|")
        for (mdl, h, ln) in sorted(cb, key=lambda t: (t[0], float(t[1]), _lean_sort(t[2]))):
            row = cb[(mdl, h, ln)]
            ok = [c for c in crits if c in row and row[c].get("outcome") == "sliced"
                  and row[c]["status_counts"].get("fail", 0) == 0 and row[c]["bodies_as_printed"] == row[c]["model_bodies"]]
            lines.append(f"| {mdl} | {h:g} | {ln} | " + " | ".join(_fw(row.get(c)) for c in crits)
                         + f" | {f'{min(ok):g}°' if ok else 'none'} |")
    txt = "\n".join(lines) + "\n"
    if a.md:
        with open(a.md, "w") as f:
            f.write(txt)
    print(txt)
    return 0


def cmd_explain(a) -> int:
    """The program's own explanation (`SliceResult.explain_layer`) of the given layers of one run (`--layers`), or
    of its FAIL layers when none are given; written to <out>/<run>.explain.txt."""
    from ajslice.io.stl import load_mesh
    from ajslice.pipeline import slice_stl
    m0 = load_mesh(a.model)
    pose = {n: p for n, p, _t in all_leans(m0)}[a.lean]
    s = float(a.height) / 1000.0 / float(m0.extents[2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = slice_stl(a.model, profile_for(a.preset, _crit(a)), scale=s,
                        pose=None if pose.is_as_loaded() else pose, workers=1)
    ks = [int(k) for k in a.layers.split(",")] if a.layers else \
        sorted(st.k for st in res.layer_status() if st.severity == "fail")[:12]
    out = []
    for k in ks:
        ex = res.explain_layer(k)
        out.append(f"layer {k} (z {ex.z_mm * 1000:.1f} µm) {ex.severity} {','.join(ex.codes)}: {ex.text}")
        out += [f"    {o}" for o in (ex.other or [])]
    txt = "\n".join(out)
    path = os.path.join(a.out, run_key(a.model, a.height, a.preset, _crit(a), a.lean) + ".explain.txt")
    with open(path, "w") as f:
        f.write(txt + "\n")
    print(txt)
    return 0


def cmd_pic(a) -> int:
    """The leaned model as the slice prepares it (scaled, set on the plate), side view (x–z) and view from above,
    bodies in colours, the FAIL ranges of the run's record as red bands on the side view."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    from ajslice.io.stl import load_mesh
    k = run_key(a.model, a.height, a.preset, _crit(a), a.lean)
    with open(os.path.join(a.out, k + ".json")) as f:
        rec = json.load(f)
    m0 = load_mesh(a.model)
    pose = {n: p for n, p, _t in all_leans(m0)}[a.lean]
    m = pose.apply(m0)
    m.apply_scale(rec["scale"] * 1000.0)                           # mm → µm at the run's scale
    m.apply_translation(-np.array([m.bounds[:, 0].mean(), m.bounds[:, 1].mean(), m.bounds[0, 2]]))
    bodies = sorted(m.split(only_watertight=False), key=lambda b: (b.bounds[0][0], b.bounds[0][1]))
    COL = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756", "#72B7B2"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), dpi=90)
    fl = rec.get("fail_layers")
    if fl is None:                                 # an older record: the FAIL layers from the same slice again
        from ajslice.pipeline import slice_stl
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = slice_stl(a.model, profile_for(a.preset, _crit(a)), scale=rec["scale"],
                            pose=None if pose.is_as_loaded() else pose, workers=1)
        fl = sorted(st.k for st in res.layer_status() if st.severity == "fail")
        zk = {int(L.k): float(L.z_mm) * 1000 for L in res.plan.layers}
    else:
        zk = None
    dz = rec["profile"]["layer_height_um"]
    for k in fl:
        z = zk[k] if zk else (k + 0.5) * dz
        axs[0].axhspan(z - dz / 2, z + dz / 2, color="#E45756", alpha=0.6, lw=0)
    for i, b in enumerate(bodies):
        for ax, (u, w), nz in ((axs[0], (0, 2), 1), (axs[1], (0, 1), 2)):
            keep = b.face_normals[:, nz] > 1e-6 if nz == 2 else b.face_normals[:, 1] < -1e-6
            ax.add_collection(PolyCollection(b.vertices[b.faces[keep]][:, :, [u, w]], facecolors=COL[i % len(COL)],
                                             edgecolors="none", alpha=0.75))
    lo, hi = m.bounds
    axs[0].set_xlim(lo[0] - 10, hi[0] + 10); axs[0].set_ylim(-5, hi[2] + 10)
    axs[1].set_xlim(lo[0] - 10, hi[0] + 10); axs[1].set_ylim(lo[1] - 10, hi[1] + 10)
    for ax, t in ((axs[0], "side (x–z, from −y); red lines: the FAIL layers"), (axs[1], "from above (x–y)")):
        ax.set_aspect("equal"); ax.set_title(t, fontsize=9)  # noqa; ax.tick_params(labelsize=7)
        ax.set_xlabel("µm", fontsize=8)
    sc = rec.get("status_counts", {})
    fig.suptitle(f"{rec['model']} {rec['lean_text']},\npreset {rec['preset']}"
                 + (f" crit {rec['crit_given']}°" if rec.get("crit_given") is not None else "")
                 + f": {sc.get('fail', 0)} FAIL / {sc.get('warn', 0)} WARN layers, bodies {rec['model_bodies']} → "
                 f"{rec['bodies_as_printed']} (ours)  [synthetic test model]", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(a.png)
    print("wrote", a.png, os.path.getsize(a.png), "bytes")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("cmd", choices=("plan", "one", "drive", "table", "summary", "pic", "explain"))
    p.add_argument("--model")
    p.add_argument("--height", type=float)
    p.add_argument("--preset", default="300")
    p.add_argument("--crit")
    p.add_argument("--lean")
    p.add_argument("--leans", default="all")
    p.add_argument("--out", required=True)
    p.add_argument("--md")
    p.add_argument("--crit-out", dest="crit_out")
    p.add_argument("--layers")
    p.add_argument("--png")
    p.add_argument("--heavy", default=HEAVY)
    a = p.parse_args(argv)
    if a.height is not None and float(a.height).is_integer():
        a.height = int(a.height)
    return {"plan": cmd_plan, "one": cmd_one, "drive": cmd_drive, "table": cmd_table, "summary": cmd_summary, "pic": cmd_pic, "explain": cmd_explain}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
