#!/usr/bin/env python3
"""
kit/joint_scorecard.py — the joint scorecard: the optimizer over the link family (fixtures/synthetic_v170/) at three
sizes and three presets, and one table per link: pin / slotted loop / loose / separate / fused, with the code's
reason beside the expected outcome.

Expected outcomes are formulas over the profile (`expected_link`; text in the manifest's `expected_rule`), never
numbers copied from a run. Everything computed here is (ours). A pin's fit is judged as designed (the formulas use the
designed sizes); the preset's estimate of the fit as printed only warns (process rule, "As designed, warn if
tight"): the table marks each pin the estimate calls tight, with the estimate and the fit.

Runs are resumable and safe for several workers: each run (model × size × preset) is claimed by creating
`<out>/runs/<tag>/claim` exclusively; a finished run leaves `done.json`; a claim whose process is gone is taken over.
The table is written from whatever runs exist.

Usage
  python kit/joint_scorecard.py plan  --out DIR [--slice first|all] [--models GLOB ...]
  python kit/joint_scorecard.py run   --out DIR [--slice first|all] [--models GLOB ...] [--wrap CMD] [--timeout S]
                                      [--workers N]
  python kit/joint_scorecard.py table --out DIR
`--slice first` = every model at the native size and preset 300, plus the keyring pairs (kr_*) at 300-LFP and
300-NMC; `--slice all` (default) = every model × sizes 0.75 / 1 / 1.5 × the three presets. `--wrap` prefixes each
optimizer run (e.g. the build machine's shared lock helper). `--workers N` (default 2, 1.7a: both of the machine's
slots) runs N runs at once, each still through `--wrap` (one lock per run, never one per worker); the claims keep them
apart and a resume takes up what a dead run left. Preset 300 is run with user/process usual values typed
(droplet 30 µm, layer 2 µm, critical 40°), as the 1.6.0 baselines; 300-LFP and 300-NMC with the preset's own.
"""
from __future__ import annotations

import argparse
import fnmatch
import importlib.util
import json
import math
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "fixtures" / "synthetic_v170"
PRESETS = ("300", "300-LFP", "300-NMC")
#: [ASSUMED] the three sizes, as multiples of the model's own height (the scorecard's choice: one under, one over)
SIZES = (0.75, 1.0, 1.5)
#: [ASSUMED] per-run time limit, s: articulated chains have a 600 s budget at 1.6.0; twice that, for the slow ones
RUN_TIMEOUT_S = 1200
#: runs at once (1.7a, FOLLOWUPS §3: the build machine's two slots; the lock helper given as --wrap holds each run)
WORKERS = 2
#: the flags for preset 300: user/process usual values, typed (the 1.6.0 baselines' runs)
PRESET_FLAGS = {"300": ["--preset", "300", "--crit", "40", "--layer", "2", "--droplet", "30"],
                "300-LFP": ["--preset", "300-LFP"], "300-NMC": ["--preset", "300-NMC"]}
_USER = {"300": dict(critical_angle_deg=40.0, layer_height_um=2.0, droplet_um=30.0)}


def _gen():
    """The fixture generator as a module (fixtures/ is not a package)."""
    spec = importlib.util.spec_from_file_location("make_links_v170", REPO / "fixtures" / "make_links_v170.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def manifest(fixtures: Path = FIXTURES) -> dict:
    return json.loads((fixtures / "MANIFEST.json").read_text(encoding="utf-8"))


def profile(preset: str):
    """The ProcessProfile the CLI builds for the run's flags."""
    from ajslice.model import ProcessProfile
    ov = _USER.get(preset, {})
    return ProcessProfile.from_nozzle(int(preset) if preset.isdigit() else preset, user_supplied=tuple(ov), **ov)


# --------------------------------------------------------------------------------------------- expected outcomes
def numbers(prof) -> dict:
    """The profile's values the joint formulas use (µm): droplet d, line L, fit f, the cut cap."""
    from ajslice.optimize.pins import CUT_MAX_SHARE, pin_clearance_mm
    from ajslice.model import printed_arc_radius_for
    d = float(prof.droplet_um)
    # r1: one drop's printed radius by the 1.6 drop model (the one-drop column, ArcR = d / 2): 27.5 µm at preset 300,
    # 28.15 µm at 300-LFP / 300-NMC — the pin size floor since design rule (process rule; was the droplet d)
    r1 = float(printed_arc_radius_for(prof, float(prof.droplet_mm) / 2.0)) * 1000.0
    return dict(d=d, L=float(prof.line_width_mm) * 1000.0, f=pin_clearance_mm(prof)[0] * 1000.0,
                cap=float(CUT_MAX_SHARE), layer=float(prof.layer_height_um), r1=r1)


def joint_gap_um(prof, height_um: float) -> float:
    """The joint code's gap g at this height (two parts closer than g in top view are a link)."""
    from ajslice.optimize.joints import joint_gap_mm
    return joint_gap_mm(prof, n_layers=max(1, int(round(height_um / float(prof.layer_height_um)))))[0] * 1000.0


_SHARE_CACHE: dict = {}


def knob_share(stl: Path, entry: dict, C: int, P: int, s: float, fit_um: float) -> float:
    """The share of part P (1-based) that lies inside part C's filled top view grown by the fit — what the pin code
    cuts away as the knob, the pieces the cut leaves apart included (`pins.py`, step 3), on the mesh at size s (ours)."""
    key = (str(stl), C, P, round(s, 4), round(fit_um, 3))
    if key in _SHARE_CACHE:
        return _SHARE_CACHE[key]
    import manifold3d as M
    import numpy as np
    import shapely
    import trimesh
    g = _gen()
    parts = _parts(stl, entry)
    oc = g.top_view(parts[C - 1])
    filled = shapely.union_all([shapely.Polygon(q.exterior) for q in shapely.get_parts(oc)
                                if q.geom_type == "Polygon"])
    reg = filled.buffer(fit_um / 1000.0 / s)
    z0, z1 = float(parts[P - 1].bounds[0][2]) - 0.01, float(parts[P - 1].bounds[1][2]) + 0.01
    prism = trimesh.creation.extrude_polygon(reg, z1 - z0)
    prism.apply_translation([0, 0, z0])

    def man(m):
        return M.Manifold(M.Mesh(vert_properties=np.asarray(m.vertices, np.float32),
                                 tri_verts=np.asarray(m.faces, np.uint32)))
    mp = man(parts[P - 1])
    rest = mp - man(prism)
    pieces = rest.decompose()
    main = max((float(q.volume()) for q in pieces), default=0.0)
    v = float(mp.volume())
    share = (v - main) / v if v > 0 else 0.0
    _SHARE_CACHE[key] = share
    return share


def _parts(stl: Path, entry: dict) -> list:
    """The model's parts in the manifest's order (matched by centroid)."""
    import numpy as np
    import trimesh
    m = trimesh.load(stl, force="mesh")
    bodies = m.split(only_watertight=False)
    cents = np.array(entry["part_centroids_um"]) / 1000.0
    out = []
    for c in cents:
        k = int(np.argmin([np.linalg.norm(b.centroid - c) for b in bodies]))
        out.append(bodies[k])
    return out


def _size_from(cond, s_now: float) -> Optional[float]:
    """The smallest size (× native, 0.25–4 in steps of 0.01) at which cond(s) holds, else None."""
    for i in range(25, 401):
        if cond(i / 100.0):
            return i / 100.0
    return None


def expected_link(link: dict, entry: dict, prof, s: float, stl: Optional[Path] = None,
                  taken_holes: Optional[set] = None, share_fn=None) -> dict:
    """The expected outcome of one link at size s (× native) and the profile — the manifest's `expected_rule`:
    separate (the original holds neither part, or only hooks them — process rule) · pin (the widest top-view hole one part has and the other reaches
    into is ≥ 2 (one drop's printed radius + f) across — design rule, was 2 (d + f) —, the knob ≤ the cap, the hole not taken) · slotted loop (§2.3: a vertical and a
    horizontal loop; channel k = max(s·wire, L) + 2 f; the vertical loop ≥ k + 2 L wide where cut, else it grows —
    reading 3 [VERIFY]; the horizontal loop's hole ≥ max(s·arm, L) + 2 f) · loose, with the size at which a pin or
    a slotted loop fits. Returns {kind, why, pin_from, slot_from, grow_um, hole}."""
    n = numbers(prof)
    d, L, f, cap = n["d"], n["L"], n["f"], n["cap"]
    H = float(entry["native_height_um"])
    if link["hold"] == "none":
        return dict(kind="separate", why="the original holds neither part: separate parts, not articulated")
    if link["hold"] == "hooked":                       # process rule: a part that can leave one way
        return dict(kind="separate", why="the original only hooks the parts (one way off): separate parts, "
                                         "not articulated (process rule)")
    a, b = link["parts"]
    holes = [h for h in entry["measured_ours"]["top_view_holes"] if {h["C"], h["P"]} == {a, b}]
    best = max(holes, key=lambda h: h["inscribed_diameter_um"]) if holes else None
    need = 2.0 * (n["r1"] + f)                            # design rule: 2·(one drop as printed + f); was 2·(d + f)
    why = []
    pin_ok = False
    if best is None:
        why.append("no top-view hole for a pin")
    else:
        hole = s * best["inscribed_diameter_um"]
        hk = (best["C"], best["area_um2"])                 # the hole itself: one pin per hole
        if hole < need - 1e-9:
            why.append(f"hole {hole:.0f} µm < 2·(one drop as printed + f) = {need:.1f} µm")
        elif taken_holes is not None and hk in taken_holes:
            why.append(f"part {best['C']}'s hole already holds a pin")
        else:
            sh = (share_fn or knob_share)(stl, entry, best["C"], best["P"], s, f) \
                if (stl is not None or share_fn is not None) else None
            if sh is not None and sh > cap + 1e-9:
                why.append(f"knob {100 * sh:.0f} % of part {best['P']} > cap {100 * cap:.0f} %")
            else:
                pin_ok = True
                if taken_holes is not None:
                    taken_holes.add(hk)
    pin_from = None if best is None else _size_from(lambda q: q * best["inscribed_diameter_um"] >= need - 1e-9, s)
    out = dict(pin_from_um=None if pin_from is None else round(pin_from * H))
    if pin_ok:
        out.update(kind="pin", why=f"hole {s * best['inscribed_diameter_um']:.0f} µm ≥ {need:.0f} µm")
        return out
    V, Hz = link.get("vertical"), link.get("horizontal")
    if not V or not Hz:
        why.append("no vertical and horizontal loop for a slotted loop")
        out.update(kind="loose", why="; ".join(why))
        return out

    def slot(q: float) -> tuple[bool, float, float, float]:
        k = max(q * Hz["wire_um"], L) + 2 * f
        grow = max(0.0, k + 2 * L - q * V["width_at_cut_um"])
        hole_need = max(q * V["arm_um"], L) + 2 * f
        return q * Hz["hole_across_um"] >= hole_need - 1e-9, k, grow, hole_need
    ok, k, grow, hole_need = slot(s)
    sf = _size_from(lambda q: slot(q)[0], s)
    out.update(slot_from_um=None if sf is None else round(sf * H), channel_um=round(k, 1), grow_um=round(grow, 1))
    # v1.7 work-package (2026-11-15): two cases the build leaves loose — the horizontal loop's part already holds a pin of an
    # earlier link (a slotted loop is not made beside a pin), and reading 4 of §2.3 (the horizontal loop's contour
    # does not reach the plate where its part prints apart: loose parts, process rule, answer 4)
    if ok and link.get("shares_hole_with") is not None:
        why.append(f"part {Hz['part']} already holds a pin: no slotted loop beside a pin")
        out.update(kind="loose", why="; ".join(why))
        return out
    if ok and Hz.get("rests_on_plate") is False:
        why.append(f"part {Hz['part']}'s loop hangs on its block when it prints apart: it does not reach the plate, "
                   "so it has nothing to rest on in the channel")
        out.update(kind="loose", why="; ".join(why))
        return out
    if ok:
        g = f"; part {V['part']} grows {grow:.0f} µm round the channel [VERIFY: reading 3]" if grow > 0 else ""
        out.update(kind="slotted loop", why="; ".join(why) + f"; channel {k:.0f} µm through part {V['part']}'s top{g}")
        return out
    why.append(f"part {Hz['part']}'s hole {s * Hz['hole_across_um']:.0f} µm < {hole_need:.0f} µm for a slotted loop")
    out.update(kind="loose", why="; ".join(why))
    return out


def expected_model(entry: dict, prof, s: float, stl: Optional[Path] = None, share_fn=None) -> list:
    """Every expected link of a model: the manifest's links in order (a hole takes one pin), then each pair of parts
    the manifest does not link that comes within the joint gap (only neighbours → separate)."""
    taken: set = set()
    res = []
    for ln in entry["links"]:
        e = expected_link(ln, entry, prof, s, stl=stl, taken_holes=taken, share_fn=share_fn)
        e["parts"] = ln["parts"]
        res.append(e)
    linked = {frozenset(ln["parts"]) for ln in entry["links"]}
    g = joint_gap_um(prof, s * float(entry["native_height_um"]))
    for c in entry["measured_ours"]["closest"]:
        if frozenset(c["parts"]) not in linked and s * c["closest_um"] < g:
            res.append(dict(kind="separate", parts=c["parts"],
                            why=f"only neighbours, {s * c['closest_um']:.0f} µm apart (< the joint gap {g:.0f} µm)"))
    return res


# --------------------------------------------------------------------------------------------- what the code gave
_LINK_RE = re.compile(r"^link (\d+)(?: \(([^)]*)\))?: (.*)$")


def classify(text: str) -> str:
    t = text.lower()
    if t.startswith("pin and hole"):
        return "flange pin"            # the older method: a pin on a flange and a new hole (no top-view loop)
    if t.startswith("pin"):
        return "pin"
    if t.startswith("slotted loop"):  # (v1.7 work-package: a loose link's line may say why it has no slotted loop)
        return "slotted loop"
    if t.startswith("flat slotted ring"):              # v1.7 work-package: the flat form of a slotted link
        return "flat slotted ring"
    if t.startswith("loose"):
        return "loose"
    if t.startswith("separate"):
        return "separate"
    if any(w in t for w in ("fused", "bridged", "joined", "gap filled")):
        return "fused"
    return "other"


def got_links(summary: dict) -> dict:
    """The code's outcome per link from an `optimize_summary.json`: the link lines of the Jointed design (or of the
    one "Separate parts" design of a model whose original holds none of its parts); with neither but a Solid body,
    every link of the Solid body is 'fused'."""
    cands = summary.get("candidates") or []
    # 1.7a (FOLLOWUPS row P): a Jointed design that sets no joint is named "Loose parts · N, no joint"
    jointed = [c for c in cands if str(c.get("name", "")).startswith(("Jointed", "Separate parts", "Loose parts"))]
    out = dict(designs=[f"{c['name']} ({(c.get('metrics') or {}).get('fail_layers')} / "
                        f"{(c.get('metrics') or {}).get('warn_layers')})" for c in cands],
               notes=[str(n) for n in summary.get("notes") or []], links=[], source=None)
    if len(jointed) > 1:
        # v1.7 work-package (process rule): beside a design with slotted loops the loose parts are offered as their
        # own design — read the one that joins its links (the fewest loose / separate words in its title)
        jointed.sort(key=lambda c: (str(c.get("name")).startswith("Loose parts")
                                    or ("loose" in str(c.get("name")) and "slotted" not in str(c.get("name"))
                                        and "pin" not in str(c.get("name")))))
    if jointed:
        out["source"] = jointed[0]["name"]
        for op in jointed[0].get("ops") or []:
            pa = op.get("params") or {}
            warn = {int(w["link"]): w for w in pa.get("fit_warnings") or [] if isinstance(w, dict) and "link" in w}
            out["tight_loose"] = out.get("tight_loose", []) + list(pa.get("fit_tight_loose") or [])
            # v1.7 work-package: the parts printed turned (their own pose), with the support each saves
            out["turned"] = out.get("turned", []) + [p for p in pa.get("poses") or [] if isinstance(p, dict)]
            for ln in op.get("details") or []:
                m = _LINK_RE.match(str(ln))
                if m:
                    out["links"].append(dict(n=int(m.group(1)), kind=classify(m.group(3)), why=m.group(3),
                                             warn=warn.get(int(m.group(1)))))
        return out
    solid = [c for c in cands if str(c.get("name", "")).startswith("Solid body")]
    if solid:
        out["source"] = solid[0]["name"] + " (no Jointed design)"
        for op in solid[0].get("ops") or []:
            for ln in op.get("details") or []:
                m = _LINK_RE.match(str(ln))
                if m:
                    out["links"].append(dict(n=int(m.group(1)), kind="fused", why=m.group(3)))
    return out


# --------------------------------------------------------------------------------------------- jobs
def tag(model: str, s: float, preset: str) -> str:
    return f"{model}__x{s:g}__{preset}"


def jobs(man: dict, which: str = "all", models: Optional[list] = None) -> list:
    names = [n[:-4] for n in man["files"]]
    if models:
        names = [n for n in names if any(fnmatch.fnmatch(n, g) or fnmatch.fnmatch(n, "SYNTH_v170_" + g)
                                         for g in models)]
    out = []
    for n in names:
        if which == "first":
            out.append((n, 1.0, "300"))
            if n.startswith("SYNTH_v170_kr_"):
                out += [(n, 1.0, "300-LFP"), (n, 1.0, "300-NMC")]
        else:
            out += [(n, s, p) for p in PRESETS for s in SIZES]
    return out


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


def claim(rd: Path) -> bool:
    """Take the run: create `claim` exclusively; a claim left by a process that is gone (same host) is taken over."""
    rd.mkdir(parents=True, exist_ok=True)
    cp = rd / "claim"
    for _ in range(2):
        try:
            fd = os.open(cp, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                info = json.loads(cp.read_text() or "{}")
            except (OSError, ValueError):
                info = {}
            if info.get("host") == socket.gethostname() and info.get("pid") and not _alive(int(info["pid"])):
                cp.unlink(missing_ok=True)
                continue
            return False
        with os.fdopen(fd, "w") as fh:
            json.dump(dict(pid=os.getpid(), host=socket.gethostname(), t=time.time()), fh)
        return True
    return False


def run_one(out: Path, man: dict, model: str, s: float, preset: str, wrap: list, timeout: int) -> Optional[dict]:
    rd = out / "runs" / tag(model, s, preset)
    if (rd / "done.json").is_file() or not claim(rd):
        return None
    entry = man["files"][model + ".stl"]
    h = s * float(entry["native_height_um"])
    od = rd / "out"
    if od.exists():
        import shutil
        shutil.rmtree(od)
    cmd = wrap + ["timeout", str(timeout), sys.executable, "-m", "ajslice.cli", "optimize",
                  str(FIXTURES / (model + ".stl")), "--intent", "preserve", *PRESET_FLAGS[preset],
                  "--height", f"{h:g}", "--out", str(od)]
    env = dict(os.environ, PYTHONPATH=str(REPO))
    t0 = time.time()
    with open(rd / "log.txt", "w", encoding="utf-8") as fh:
        fh.write(" ".join(shlex.quote(c) for c in cmd) + "\n")
        fh.flush()
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(REPO))
    rec = dict(model=model, size=s, preset=preset, height_um=h, rc=rc, seconds=round(time.time() - t0, 1),
               timeout=rc == 124)
    (rd / "done.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    (rd / "claim").unlink(missing_ok=True)
    return rec


def run_all(out: Path, man: dict, js: list, wrap: list, timeout: int, workers: int = 1) -> list:
    """Every job not done, `workers` at once (threads, each starting one optimizer process at a time through `wrap`);
    `run_one`'s exclusive claim gives each run to one worker.  Returns the records of the runs made here."""
    import threading
    todo = list(js)
    lock = threading.Lock()
    made: list = []

    def worker() -> None:
        while True:
            with lock:
                if not todo:
                    return
                j = todo.pop(0)
            rec = run_one(out, man, *j, wrap=wrap, timeout=timeout)
            if rec:
                with lock:
                    made.append(rec)
                    print(f"{tag(*j)}: rc {rec['rc']}, {rec['seconds']:.0f} s", flush=True)
    ts = [threading.Thread(target=worker, name=f"scorecard-{i + 1}", daemon=True) for i in range(max(1, int(workers)))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return made


# --------------------------------------------------------------------------------------------- the table
def rows(out: Path, man: dict) -> list:
    res = []
    for rd in sorted((out / "runs").glob("*/done.json")):
        rec = json.loads(rd.read_text(encoding="utf-8"))
        entry = man["files"].get(rec["model"] + ".stl")
        if entry is None:
            continue
        prof = profile(rec["preset"])
        exp = expected_model(entry, prof, rec["size"], stl=FIXTURES / (rec["model"] + ".stl"))
        sj = rd.parent / "out" / "optimize_summary.json"
        if sj.is_file():
            got = got_links(json.loads(sj.read_text(encoding="utf-8")))
        else:
            got = dict(designs=[], notes=[], links=[], source=("timed out" if rec.get("timeout") else
                                                              f"no summary (exit {rec['rc']})"))
        ek = sorted(e["kind"] for e in exp)
        gk = sorted(g["kind"] for g in got["links"])
        # v1.7 work-package (process rule, "whichever is easiest to print"): the expected "slotted loop" is a slotted
        # link in either form — the standing loop or the flat slotted ring, whichever the code found easier to print
        same = sorted(SLOTTED_ANY.get(k, k) for k in ek) == sorted(SLOTTED_ANY.get(k, k) for k in gk)
        res.append(dict(rec, expected=exp, got=got, match=same, expected_kinds=ek, got_kinds=gk))
    return res


#: v1.7 work-package: the two slotted forms count as one kind when the expected outcome is compared
SLOTTED_ANY = {"slotted loop": "slotted", "flat slotted ring": "slotted"}


def tight_mark(w: Optional[dict]) -> str:
    """The table's mark of a pin the preset's estimate calls tight (it stays; process rule): "" when none."""
    if not w:
        return ""
    return (f"[tight with {w.get('preset') or 'this preset'}: est. {float(w['clear_um']):.0f} µm clear < "
            f"{float(w['fit_um']):.0f} µm fit] ")


def _short(t: str, n: int = 230) -> str:
    t = str(t).replace("|", "/").replace("\n", " ")
    return t if len(t) <= n else t[: n - 1] + "…"


def write_table(out: Path, man: dict) -> Path:
    rs = rows(out, man)
    (out / "scorecard.json").write_text(json.dumps(rs, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    L = ["# Joint scorecard (ours)", "",
         f"Code: `{REPO}` at `{_git_head()}`. Fixtures: `fixtures/synthetic_v170/` (SYNTHETIC). Runs: {len(rs)}, "
         f"{sum(r['seconds'] for r in rs) / 60:.0f} min of optimizer time. "
         "Every number is (ours). Expected = the manifest's `expected_rule` (formulas over the profile, "
         "`expected_link`); got = the code's own link lines of its Jointed design (or 'fused' when only a Solid body "
         "is offered). The code numbers links its own way: kinds are compared as a set per run.", "",
         "Expected rule: " + man.get("expected_rule", ""), "",
         "## Per run", "",
         "| Model | × | Preset | µm | s | Expected (per link) | Got (per link, the code's reason) | Match | Designs | Notes |",
         "|---|---|---|---:|---:|---|---|---|---|---|"]
    for r in rs:
        e = "<br>".join(f"{'/'.join(map(str, x['parts']))}: **{x['kind']}** — {_short(x['why'], 160)}"
                        + (f" (pin from {x['pin_from_um']} µm)" if x.get("pin_from_um") and x["kind"] != "pin" else "")
                        + (f" (slot from {x['slot_from_um']} µm)" if x.get("slot_from_um") and x["kind"] == "loose"
                           else "") for x in r["expected"])
        g = "<br>".join(f"{x['n']}: **{x['kind']}** — {tight_mark(x.get('warn'))}"
                        f"{_short(re.sub(r'^(loose|separate parts)[ ,—:-]*', '', x['why']))}"
                        for x in r["got"]["links"]) or \
            (r["got"]["source"] or "no Jointed design")
        tl = r["got"].get("tight_loose") or []
        notes = [f"link {t['link']}: a pin the estimate calls tight ({float(t['clear_um']):.0f} µm) failed "
                 f"{t['fail_layers']} layer(s) (first k={t['first_k']}) kept, so it printed loose as in 1.6"
                 for t in tl] + [f"part {t['part']} prints {t['text']} (support {float(t['added_mm3']) * 1e9:,.0f} µm³, "
                                 f"as modelled {float(t['added_as_modelled_mm3']) * 1e9:,.0f})"
                                 for t in r["got"].get("turned") or []] + list(r["got"]["notes"])
        L.append(f"| {r['model'].replace('SYNTH_v170_', '')} | {r['size']:g} | {r['preset']} | {r['height_um']:.0f} | "
                 f"{r['seconds']:.0f} | {e} | {g} | {'yes' if r['match'] else 'no'} | "
                 f"{_short('; '.join(r['got']['designs']), 120)} | {_short(' · '.join(notes), 200)} |")
    # per link shape: where pins work, and why not where they fail
    L += ["", "## Per link shape: pins", "",
          "| Model | Runs | Pin expected | Pin got (in a loop or on a flange) | Pins the preset calls tight (est.) | "
          "Got kinds | Why no pin (the code's words, first run) |",
          "|---|---:|---:|---:|---|---|---|"]
    by: dict = {}
    for r in rs:
        by.setdefault(r["model"], []).append(r)
    for m, rr in by.items():
        pe = sum(x["kind"] == "pin" for r in rr for x in r["expected"])
        pg = sum(x["kind"] in ("pin", "flange pin") for r in rr for x in r["got"]["links"])
        kinds = sorted({k for r in rr for k in r["got_kinds"]})
        why = next((x["why"] for r in rr for x in r["got"]["links"] if x["kind"] not in ("pin", "flange pin")), "")
        if not why and not any(r["got"]["links"] for r in rr):
            why = "no link found: " + (rr[0]["got"]["source"] or "no Jointed design") + " — " + \
                "; ".join(rr[0]["got"]["designs"])
        tight = [f"{r['preset']}: {float(x['warn']['clear_um']):.0f} < {float(x['warn']['fit_um']):.0f} µm"
                 for r in rr for x in r["got"]["links"] if x.get("warn")]
        L.append(f"| {m.replace('SYNTH_v170_', '')} | {len(rr)} | {pe} | {pg} | {'; '.join(tight) or '—'} | "
                 f"{', '.join(kinds) or '—'} | {_short(why, 260)} |")
    n_match = sum(r["match"] for r in rs)
    n_tight = sum(1 for r in rs for x in r["got"]["links"] if x.get("warn"))
    L += ["", f"Runs whose link kinds match the expected: {n_match} of {len(rs)} (ours).",
          f"Pins the preset's as-printed estimate calls tight (they stay, with a warning): {n_tight} (ours)."]
    p = out / "scorecard.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return p


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                              text=True).stdout.strip() or "?"
    except OSError:
        return "?"


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("cmd", choices=("plan", "run", "table"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--slice", default="all", choices=("first", "all"))
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--wrap", default="", help="command to prefix each optimizer run with")
    ap.add_argument("--timeout", type=int, default=RUN_TIMEOUT_S)
    ap.add_argument("--workers", type=int, default=WORKERS, help="runs at once (each through --wrap)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    man = manifest()
    js = jobs(man, a.slice, a.models)
    if a.cmd == "plan":
        for j in js:
            done = (out / "runs" / tag(*j) / "done.json").is_file()
            print(("done " if done else "todo ") + tag(*j))
        print(f"{len(js)} runs, {sum((out / 'runs' / tag(*j) / 'done.json').is_file() for j in js)} done")
        return 0
    if a.cmd == "run":
        run_all(out, man, js, shlex.split(a.wrap), a.timeout, a.workers)
    p = write_table(out, man)
    print(f"table: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
