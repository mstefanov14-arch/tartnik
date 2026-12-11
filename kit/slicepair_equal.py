#!/usr/bin/env python
"""work-package's equality sweep: the one-pass paired slice (`ajslice.slicepair.slice_paired`, `slice_sections(pair=…)`) and
the notes made without the print-time estimate, against the genuine slices, on every synthetic fixture
(`baseline.synthetic_items`: 62) at the presets 300, 300-LFP and 300-NMC, and on six fixtures at one critical angle
away from the presets' (70°).

One unit = one fixture at one profile: its source prepared and cut into a stack as `optimize` does
(`optimize.stack.prepare_source` / `stack_from_prepared`), then
  (1) genuine with-mesh: ``slice_sections(stack, P, mesh=pm)``      (the optimizer's slice of its original)
  (2) genuine plain:     ``slice_sections(stack, P)``                (the same stack without its mesh)
  (3) paired, inside `without_print_time()`: ``slice_sections(stack, P, mesh=pm, pair=box)`` → result and
      ``box["plain"]``
and (3)'s two results compared with (1) and (2) by `slicepair.differences` (every value but the clock, the lazy caches
and the mesh object), plus their layer statuses and the summary blocks (print time asked for afterwards).

    python kit/slicepair_equal.py unit <key|fixture> --out DIR   # one unit or a fixture's units, DIR/<key>.json
    python kit/slicepair_equal.py keys                      # every unit's key
    python kit/slicepair_equal.py run --out DIR             # every unit not done, one fixture per lock
    python kit/slicepair_equal.py table DIR                 # the table of a run

Seconds are the pipeline's wall clock on this machine (ours); nothing here decides on them.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

#: six fixtures sliced at a critical angle away from the presets' (40° for 300, the LFP / NMC presets' own)
CRIT_FIXTURES = ("SYNTH_mushroom", "SYNTH_v160_arch", "SYNTH_v160_bracket", "SYNTH_v160_frustum_out45",
                 "SYNTH_v160_mug", "SYNTH_pin_hinge")
CRIT_DEG = 70.0
#: fixtures whose slices take minutes each (the lattice disc: about 500 s per record slice after wave 3, ours): one
#: process and one lock per unit, not per fixture
SPLIT = ("SYNTH_hex_lattice_disc",)
HEAVY = os.environ.get("HEAVY", "/home/design spec")


def items() -> list:
    from ajslice.baseline import SYNTHETIC_PRESETS, synthetic_items
    out = []
    its = synthetic_items()
    for setname, path, h in its:
        stem = Path(path).stem
        for preset in SYNTHETIC_PRESETS:
            out.append((f"{setname}_{stem}@{preset}", path, h, preset, None))
    for want in CRIT_FIXTURES:
        hit = [(s, p, h) for s, p, h in its if Path(p).stem.startswith(want)]
        if hit:
            s, p, h = hit[0]
            out.append((f"{s}_{Path(p).stem}@300@crit{CRIT_DEG:g}", p, h, "300", CRIT_DEG))
    return out


def profile(preset: str, crit):
    from ajslice.baseline import _profile
    from ajslice.model import ProcessProfile
    if crit is None:
        return _profile(preset)
    return ProcessProfile.from_nozzle(300, droplet_um=30.0, layer_height_um=2.0, critical_angle_deg=float(crit))


def prepared(path: str, h, P):
    import trimesh
    from ajslice.optimize.candidates import DEFAULT_MAX_WIDTH_MM
    from ajslice.optimize.stack import prepare_source, stack_from_prepared
    mesh = trimesh.load(path, force="mesh")
    src = prepare_source(mesh, P, target_height_mm=None if h == "native" else float(h) / 1000.0,
                         max_width_mm=DEFAULT_MAX_WIDTH_MM)
    return src.mesh, stack_from_prepared(src, P, name=Path(path).stem, source=os.path.basename(path))


def _summ(res) -> dict:
    s = res.summary()
    return {k: v for k, v in s.items() if k not in ("timings", "timings_s", "pipeline_s", "seconds")}


def _warm() -> None:
    """One small slice first, so that no measured slice pays for the imports (the seconds are compared)."""
    import trimesh
    from ajslice import pipeline as PL
    from ajslice import slicepair as SP
    P = profile("300", None)
    m = trimesh.creation.box(extents=(0.2, 0.2, 0.02))
    from ajslice.optimize.stack import prepare_source, stack_from_prepared
    src = prepare_source(m, P)
    st = stack_from_prepared(src, P, name="warm")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        PL.slice_sections(st, P, mesh=src.mesh, pair={})
        with SP.without_print_time():
            PL.slice_sections(st, P)


def run_unit(key: str) -> dict:
    from ajslice import pipeline as PL
    from ajslice import slicepair as SP
    hit = [it for it in items() if it[0] == key]
    if not hit:
        raise SystemExit(f"no unit {key!r}")
    _k, path, h, preset, crit = hit[0]
    P = profile(preset, crit)
    rec = {"key": key, "model": os.path.basename(path), "height": h, "preset": preset, "crit_deg": P.critical_angle_deg}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            pm, st = prepared(path, h, P)
        except ValueError as exc:                # no stack to slice (a flat sheet): refused as `optimize` refuses it
            rec.update({"refused": f"{type(exc).__name__}: {exc}", "equal": None, "shared": False,
                        "why": "no stack", "s_genuine_mesh": 0.0, "s_genuine_plain": 0.0, "s_paired": 0.0})
            return rec
        rec["layers"] = int(st.n_layers)
        t0 = time.perf_counter()
        gm = PL.slice_sections(st, P, mesh=pm)
        t1 = time.perf_counter()
        gp = PL.slice_sections(st, P)
        t2 = time.perf_counter()
        box: dict = {}
        with SP.without_print_time():
            pr = PL.slice_sections(st, P, mesh=pm, pair=box)
        t3 = time.perf_counter()
        pp = box["plain"]
        d_m = SP.differences(pr, gm)
        d_p = SP.differences(pp, gp)
        st_m = [(s.k, str(s.severity), list(s.codes)) for s in gm.layer_status()]
        st_p = [(s.k, str(s.severity), list(s.codes)) for s in gp.layer_status()]
        rec.update({
            "shared": bool(box.get("shared")), "why": box.get("why", ""),
            "mesh_equal": not d_m, "plain_equal": not d_p, "diff_mesh": [list(x) for x in d_m],
            "diff_plain": [list(x) for x in d_p],
            "mesh_is_given": pr.mesh is pm,
            "status_mesh_equal": st_m == [(s.k, str(s.severity), list(s.codes)) for s in pr.layer_status()],
            "status_plain_equal": st_p == [(s.k, str(s.severity), list(s.codes)) for s in pp.layer_status()],
            "notes_mesh_equal": pr.notes == gm.notes, "notes_plain_equal": pp.notes == gp.notes,
            "summary_mesh_equal": _summ(pr) == _summ(gm), "summary_plain_equal": _summ(pp) == _summ(gp),
            "fail_warn_mesh": [gm.layer_status_counts().get("fail", 0), gm.layer_status_counts().get("warn", 0)],
            "fail_warn_plain": [gp.layer_status_counts().get("fail", 0), gp.layer_status_counts().get("warn", 0)],
            "fillets": len(gm.fillets),
            "s_genuine_mesh": round(t1 - t0, 2), "s_genuine_plain": round(t2 - t1, 2), "s_paired": round(t3 - t2, 2)})
    rec["equal"] = all(rec[k] for k in ("mesh_equal", "plain_equal", "mesh_is_given", "status_mesh_equal",
                                        "status_plain_equal", "notes_mesh_equal", "notes_plain_equal",
                                        "summary_mesh_equal", "summary_plain_equal"))
    return rec


def _fname(key: str) -> str:
    return key.replace("/", "_").replace("@", "__")


def _fixture(key: str) -> str:
    return key.split("@", 1)[0]


def cmd_run(out: Path, timeout_s: int) -> int:
    """Every fixture with a unit not done: one process per fixture (its presets and its critical angle), one lock each."""
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parent.parent))
    todo: dict = {}
    for key, *_ in items():
        if not (out / (_fname(key) + ".json")).exists():
            todo.setdefault(key if any(x in key for x in SPLIT) else _fixture(key), []).append(key)
    for fx in todo:
        cmd = [HEAVY, "timeout", str(timeout_s), sys.executable, str(Path(__file__).resolve()), "unit", fx,
               "--out", str(out)]
        r = subprocess.run(cmd, env=env, cwd=env["PYTHONPATH"], capture_output=True, text=True)
        if r.returncode != 0:
            (out / (_fname(fx) + ".err")).write_text(r.stdout[-4000:] + "\n" + r.stderr[-8000:])
        print(fx, "rc", r.returncode, time.strftime("%H:%M:%S"), flush=True)
    return 0


def cmd_table(out: Path) -> int:
    allr = [json.loads(p.read_text()) for p in sorted(out.glob("*.json"))]
    refused = [r["key"] for r in allr if r.get("refused")]
    recs = [r for r in allr if not r.get("refused")]
    errs = sorted(p.name for p in out.glob("*.err"))
    n = len(recs)
    eq = sum(r["equal"] for r in recs)
    sh = sum(r["shared"] for r in recs)
    why: dict = {}
    for r in recs:
        if not r["shared"]:
            why[r["why"]] = why.get(r["why"], 0) + 1
    g = sum(r["s_genuine_mesh"] + r["s_genuine_plain"] for r in recs)
    p = sum(r["s_paired"] for r in recs)
    print(f"refused (no stack to slice): {len(refused)} {refused}")
    print(f"units {n} (errors {len(errs)}), equal {eq}, shared {sh}, not shared {n - sh} {why}")
    print(f"seconds (ours): two genuine slices {g:.1f}, paired {p:.1f} ({100 * (1 - p / g) if g else 0:.0f} % less)")
    for k in ("mesh_equal", "plain_equal", "mesh_is_given", "status_mesh_equal", "status_plain_equal",
              "notes_mesh_equal", "notes_plain_equal", "summary_mesh_equal", "summary_plain_equal"):
        print(f"  {k}: {sum(r[k] for r in recs)}/{n}")
    for r in recs:
        if not r["equal"]:
            print("DIFFERS", r["key"], r["diff_mesh"][:3], r["diff_plain"][:3])
    for e in errs:
        print("ERROR", e)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("unit")
    u.add_argument("key")
    u.add_argument("--out", required=True)
    sub.add_parser("keys")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--timeout", type=int, default=5400)
    t = sub.add_parser("table")
    t.add_argument("out")
    a = ap.parse_args(argv)
    if a.cmd == "keys":
        for it in items():
            print(it[0])
        return 0
    if a.cmd == "unit":                          # a key, or a fixture (every key of it)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        keys = [k for k, *_ in items() if k == a.key or _fixture(k) == a.key]
        if not keys:
            raise SystemExit(f"no unit {a.key!r}")
        _warm()
        for key in keys:
            if (out / (_fname(key) + ".json")).exists():
                continue
            rec = run_unit(key)
            tmp = out / (_fname(key) + ".json.tmp")
            tmp.write_text(json.dumps(rec, indent=1, default=str))
            tmp.replace(out / (_fname(key) + ".json"))
            print(json.dumps({k: rec[k] for k in ("key", "equal", "shared", "why", "s_genuine_mesh",
                                                  "s_genuine_plain", "s_paired")}), flush=True)
        return 0
    if a.cmd == "run":
        return cmd_run(Path(a.out), a.timeout)
    return cmd_table(Path(a.out))


if __name__ == "__main__":
    sys.exit(main())
