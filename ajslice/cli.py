"""
ajslice.cli — command line front end (argparse, stdlib only).

    python3 -m ajslice.cli slice model.stl --nozzle 300 --arc-diameter 30 --layer 2 --crit 40 --height 750 \\
        --bands 4 --summary-json --sheet --out out/model
    python3 -m ajslice.cli estimate model.stl --nozzle 300 --arc-diameter 30 --layer 2 [--height 750 | --scale S]
    python3 -m ajslice.cli slice model.stl … --auto-scale [--yes] [--workers N]
    python3 -m ajslice.cli explain model.stl --nozzle 300 --arc-diameter 30 --layer 2 --crit 40 --auto-scale \
        [--k 34 | --k 30-36] [--json [--geometry]]
    python3 -m ajslice.cli min-scale model.stl --nozzle 300 --arc-diameter 30 --layer 2 [--survive 0.95]
    python3 -m ajslice.cli prg-check file.prg --expect 2430 [--cal-box-kept]
    python3 -m ajslice.cli gen pad  --dia 4 --passes 8  --out out/pad
    python3 -m ajslice.cli gen wavy --dia 4 --passes 20 --out out/wavy
    python3 -m ajslice.cli gen grid --angles 90,80,70,60,50 --rows 4 --cell 500 --layers 200 \\
        --layer 2 --bands 4 --speeds 0.15,0.2,0.25,0.3 --arc-diameters 30,27,24,21 --out out/sweep
    python3 -m ajslice.cli params --nozzle 300 --layer 2

Lab route (the only route): AutoCAD -> APPLOAD -> type the command -> VMTools extension -> .prg.

Units: µm for process parameters, cell, spacing, x-step and target height; mm for pad / wall
diameter (the group names pads by mm: "Pad_2D_4mm_x8").  Critical angle, arc diameter (--arc-diameter, the
circle the toolpath draws; --droplet is its old name) and layer height are USER inputs: every one taken from the
preset table / defaults is announced on stderr with its marker.  The bead width (what one trace prints, by layer
count) comes from the preset.  Writing commands refuse a non-empty --out unless --overwrite and write
<name>.provenance.json next to the outputs.  Every input is validated BEFORE anything is written
(a refused or failed run leaves no partial .lsp in --out).  Exit codes: 0 ok · 1 FAIL flags in the
plan, or a prg-check mismatch, or min-scale found no scale · 2 bad input / unreadable mesh or preset
table / missing module / refused output / a slice above the confirmation limits without --yes (one
`error:` line; -v shows the traceback).

v0.3: `slice` prints the estimate first (layers, height, scale, estimated time; stderr) and the stage
progress while it runs (stderr; per-layer lines at most every PROGRESS_EVERY_S seconds).  Above
progress.LAYER_CONFIRM layers or an estimated progress.SECONDS_CONFIRM seconds it stops BEFORE slicing —
exit 2, nothing written — unless --yes (ask first).  --auto-scale uses
pipeline.suggest_scale (the minimum-printable-scale tool) when neither --height nor --scale is given.
`estimate` prints the estimate and the suggestion without slicing.  --workers N: worker processes for the
long per-layer stages (default min(4, CPUs − 1); 1 = serial; the result is identical).

v0.4: `explain` slices like `slice` (same flags, estimate and confirmation; nothing written) and prints
`SliceResult.explain_layer(k)` for --k K (or the first layer of every failure range): what sticks out of
the layer below, where, by how much, the implied slope and the limit, plus one line per other flag; --json.
`slice` prints a print-time line and `estimate` the print time as loaded and at the suggestion (ours, [ASSUMED]:
path length / scan speed, shutter cycles ignored).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import shlex
import shutil
import sys
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from .model import (NOZZLE_PRESETS, BuildPlan, PresetTableError, ProcessProfile, profile_asdict, record_dict,
                    record_names)
from .progress import LAYER_CONFIRM, SECONDS_CONFIRM, Cancelled
from .rules.constraints import check_band_overlap, run_all_checks, summarize, validate_name

log = logging.getLogger("ajslice.cli")

#: The values the console/app must never silently assume (COMMON conventions).
CRITICAL_INPUTS = (("critical_angle_deg", "critical angle", "°", "--crit"),
                   ("arc_diameter_um", "arc diameter", " µm", "--arc-diameter"),
                   ("layer_height_um", "layer height", " µm", "--layer"))
_PACKAGES = ("numpy", "scipy", "trimesh", "shapely", "ezdxf", "networkx", "matplotlib", "pillow", "plotly")


class CliError(Exception):
    """Bad input or refused output → exit 2 with the message on stderr."""


# --------------------------------------------------------------------------- #
# presets / profile
# --------------------------------------------------------------------------- #
def _nozzle_key(s: str):
    return int(s) if str(s).isdigit() else s


def default_nozzle():
    """300 if the preset table has it, else its first row; None when the table could not be read."""
    if not NOZZLE_PRESETS:
        return None
    return 300 if 300 in NOZZLE_PRESETS else next(iter(NOZZLE_PRESETS))


def _floats(s: Optional[str], label: str = "value list") -> Optional[list[float]]:
    """'0.15,0.2' → [0.15, 0.2]; a non-number is a CliError naming the flag."""
    if s is None:
        return None
    out = []
    for x in s.split(","):
        if not x.strip():
            continue
        try:
            out.append(float(x))
        except ValueError:
            raise CliError(f"{label}: {x.strip()!r} is not a number (expected e.g. 0.15,0.2)") from None
    return out


def _prog() -> str:
    """'ajslice' when run through the console script (ajslice, ajslice.exe, ajslice-script.py), else the
    module form 'python3 -m ajslice.cli'."""
    base = (sys.argv[0] if sys.argv and sys.argv[0] else "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    for suffix in ("-script.pyw", "-script.py", ".exe"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
    return "ajslice" if base == "ajslice" else "python3 -m ajslice.cli"


def _profile_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("process profile (µm unless noted; omitted values come from the preset table)")
    labels = "; ".join(f"{k} = {v.get('label', k)}" for k, v in NOZZLE_PRESETS.items())
    # A broken preset table must not crash the parser: no choices, and from_nozzle() reports PRESET_ERROR.
    g.add_argument("--nozzle", type=_nozzle_key, default=None, choices=list(NOZZLE_PRESETS) or None,
                   help=(f"preset row from config/nozzles.json (default {default_nozzle()}): {labels}"
                         if NOZZLE_PRESETS else "preset row (the preset table could not be read)"))
    g.add_argument("--arc-diameter", "--droplet", dest="droplet", type=float, metavar="UM",
                   help="arc diameter µm: the circle the toolpath draws for one drop, an Arc of half this radius "
                        "(USER value; --droplet is its old name)")
    g.add_argument("--deposit-from-bead-width", action="store_true", dest="deposit_from_bead_width",
                   help="size the deposit uses (thin wall, pillar cutoff, fallback line width, Echem pillar "
                        "thickness) from the bead width at the layer count instead of the arc diameter (off by "
                        "default: the arc diameter, as before)")
    g.add_argument("--width-by-layers-in-checks", action="store_true", dest="width_by_layers_in_checks",
                   help="the clearance checks (CLEARANCE, CONVERGE, the gap check) grow the clearance by the bead "
                        "width at each layer's stack height instead of the whole part's height (off by default; "
                        "needs a preset with a bead width table)")
    g.add_argument("--no-short-stroke-check", action="store_false", dest="short_stroke_check",
                   help="no SHORT warning for a one-trace stroke shorter than a few bead widths printed on many "
                        "layers in a row (on by default: such a stroke builds up as a cone, not a wall)")
    g.add_argument("--layer", "--dz", dest="layer", type=float,
                   help="layer height µm — USER ESTIMATE, always labelled [ASSUMED]; --dz is an alias")
    g.add_argument("--crit", type=float, help="critical angle from the substrate, deg (90 = vertical; USER value)")
    g.add_argument("--min-trace", type=float, dest="min_trace", help="minimum trace width µm")
    g.add_argument("--clearance", type=float, help="min edge gap between features µm")
    g.add_argument("--leaning-clearance", type=float, dest="leaning_clearance",
                   help="min start spacing (centres) for leaning columns µm")
    g.add_argument("--pillar-max", type=float, dest="pillar_max",
                   help="largest compact contour diameter µm still made a pillar Arc (default 4 × the arc "
                        "diameter)")
    g.add_argument("--speed", type=float, help="scan speed mm/s")
    g.add_argument("--focus", type=float, help="focus ratio")
    g.add_argument("--sweep", type=float, help="arc sweep deg (group standard 350)")
    # v0.7 (the NMC coupon, 2026-10-28): measured per-type growth, lean-step limit, machine speeds
    g.add_argument("--pillar-drop", type=float, dest="pillar_drop",
                   help="build height of one pillar drop µm (default: the layer height; 300-NMC: 3.59)")
    g.add_argument("--wall-layer", type=float, dest="wall_layer",
                   help="build height per layer of single-trace walls / outlines µm (300-NMC: 2.74)")
    g.add_argument("--fill-layer", type=float, dest="fill_layer",
                   help="build height per layer of filled areas µm (300-NMC: 1.35)")
    g.add_argument("--lean-step", type=float, dest="lean_step",
                   help="largest lateral step per drop µm that still stands (300-NMC: 1.155); STEP FAIL above it")
    g.add_argument("--growth-margin", type=float, dest="growth_margin", metavar="FRACTION",
                   help=GROWTH_MARGIN_HELP)
    g.add_argument("--rapid", type=float, help="rapid (travel) speed mm/s (AJ300: 12)")
    g.add_argument("--shutter-s", type=float, dest="shutter_s",
                   help="time per shutter cycle s (unknown by default — not counted in the print time)")


#: options added after the provenance's record of the arguments was fixed: left out of it when not given (None), so a
#: run that does not use them records its arguments exactly as before
QUIET_ARGS = ("growth_margin",)
#: the help of --growth-margin (slice, gen, optimize and the other commands with process flags)
GROWTH_MARGIN_HELP = ("judge and design leans at a growth lower again by this fraction (e.g. 0.1): below the low end of "
                      "a fitted preset's measured growth range, else below the layer height (default 0: none)")


def _growth_margin(a: argparse.Namespace, ov: dict) -> None:
    """--growth-margin into the profile's values: a fraction in [0, 1); 0 (or not given) leaves it out."""
    m = getattr(a, "growth_margin", None)
    if m is None:
        return
    if not 0.0 <= m < 1.0:
        raise CliError(f"--growth-margin must be a fraction in [0, 1) (got {m:g})")
    if m > 0.0:
        ov["growth_margin"] = float(m)


def _bead_text(p: ProcessProfile) -> str:
    """The bead width as the console says it: '55 µm', or '56.3 µm (by layers 1: 56.3, 10: 104, …)' with a table."""
    tab = p.width_table()
    s = f"{float(p.line_width_mm) * 1000.0:g} µm"
    if tab:
        s += " (by layers " + ", ".join(f"{n}: {w:g}" for n, w in tab) + ")"
    return s


def profile_from_args(a: argparse.Namespace, *, announce: bool = True) -> ProcessProfile:
    """Only the flags the user typed go to `from_nozzle`, so `user_supplied` is exact."""
    typed = dict(arc_diameter_um=a.droplet, layer_height_um=a.layer, critical_angle_deg=a.crit,
                 min_trace_um=a.min_trace, clearance_um=a.clearance,
                 leaning_clearance_um=a.leaning_clearance, pillar_max_diam_um=a.pillar_max,
                 scan_speed_mm_s=a.speed, focus_ratio=a.focus, arc_sweep_deg=a.sweep,
                 pillar_drop_um=getattr(a, "pillar_drop", None), path_layer_um=getattr(a, "wall_layer", None),
                 fill_layer_um=getattr(a, "fill_layer", None), max_lean_step_um=getattr(a, "lean_step", None),
                 rapid_speed_mm_s=getattr(a, "rapid", None), shutter_cycle_s=getattr(a, "shutter_s", None))
    ov = {k: v for k, v in typed.items() if v is not None}
    for k in ("arc_diameter_um", "layer_height_um", "min_trace_um", "pillar_max_diam_um", "scan_speed_mm_s",
              "pillar_drop_um", "path_layer_um", "fill_layer_um", "max_lean_step_um", "rapid_speed_mm_s"):
        if k in ov and ov[k] <= 0:
            raise CliError(f"{'arc diameter (arc_diameter_um)' if k == 'arc_diameter_um' else k} must be > 0 "
                           f"(got {ov[k]:g})")
    if getattr(a, "deposit_from_bead_width", False):
        ov["deposit_from_bead_width"] = True
    if getattr(a, "width_by_layers_in_checks", False):
        ov["width_by_layers_in_checks"] = True
    _growth_margin(a, ov)
    if not getattr(a, "short_stroke_check", True):
        ov["short_stroke_check"] = False
    if "critical_angle_deg" in ov and not 0 < ov["critical_angle_deg"] <= 90:
        raise CliError(f"--crit must be in (0, 90] degrees from the substrate (got {ov['critical_angle_deg']:g})")
    nozzle = a.nozzle if a.nozzle is not None else default_nozzle()
    prof = ProcessProfile.from_nozzle(nozzle, **ov)
    if announce:
        for line in preset_notices(prof):
            print(line, file=sys.stderr)
    return prof


#: `multi` takes --crit, --arc-diameter and --layer for every ink (1.9); what else its user can give per ink
MULTI_VALUE_HINT = ("for every ink, or give the ink as a preset table entry that holds it (<table.json>#<id>, e.g. "
                    "from calibrate-fit)")


def preset_notices(prof: ProcessProfile, command: str = "slice") -> list[str]:
    """One line per critical value NOT typed by the user, e.g.
    'critical angle 40° (default) — [ASSUMED]; pass --crit'.  For ``command="multi"`` the flag is every ink's value,
    so the line goes on with `MULTI_VALUE_HINT`."""
    row = NOZZLE_PRESETS.get(prof.nozzle_um, {})
    out = []
    for field, label, unit, flag in CRITICAL_INPUTS:
        if field in prof.user_supplied:
            continue
        src = f"preset '{prof.preset_label}'" if field in row else "default"
        note = prof.preset_notes.get(field) or "[ASSUMED]"
        how = f"pass {flag} {MULTI_VALUE_HINT}" if command == "multi" else f"pass {flag}"
        out.append(f"{label} {getattr(prof, field):g}{unit} ({src}) — {note}; {how}")
    from .model import take_name_notes                       # a file that gave the arc diameter twice, once
    return out + take_name_notes()


# --------------------------------------------------------------------------- #
# output folder, provenance
# --------------------------------------------------------------------------- #
def _output_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("output")
    g.add_argument("--out", default=None,
                   help="output folder (default ./out; a temporary staging folder when only --library is given)")
    g.add_argument("--overwrite", action="store_true",
                   help="allow writing into a non-empty --out (same-name files are replaced; nothing is deleted)")
    g.add_argument("--name", help="command/file stem (letters, digits, _; no leading digit)")
    g.add_argument("-v", "--verbose", action="store_true")


def _band_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("bands, extra outputs, library")
    g.add_argument("--bands", type=int, help="split into N equal bands (+ run sheet)")
    g.add_argument("--layers-per-band", type=int, dest="layers_per_band")
    g.add_argument("--budget", type=int, help="split so each band ≤ N features (declog breaks)")
    g.add_argument("--speeds", help="per-band scan speeds mm/s, e.g. 0.15,0.2,0.25,0.3")
    g.add_argument("--arc-diameters", "--droplets", dest="droplets", metavar="UM,UM,…",
                   help="per-band arc diameter µm, e.g. 30,27,24,21: the Arc radius scales with it, dx stays constant "
                        "(--droplets is its old name)")
    g.add_argument("--no-z-raise", action="store_true", help="do not raise Z between bands")
    g.add_argument("--passes", type=int, help="override repeat passes")
    g.add_argument("--summary-json", action="store_true", dest="summary_json",
                   help="write <name>_summary.json (SliceResult.summary() + files + bands)")
    g.add_argument("--plan-json", action="store_true", dest="plan_json", help="write <name>_plan.json")
    g.add_argument("--dxf", action="store_true", help="also write an archive .dxf (optional; not the print route)")
    g.add_argument("--sheet", action="store_true",
                   help="write ONE <name>_preview.png contact sheet (12 layers) — never the frame set")
    g.add_argument("--library", help="StructureLibrary root: also file the outputs as <root>/<category>/<name>/vNN/")
    g.add_argument("--category", default="sliced", help="library category (pads|walls|pillars|lattices|demos|sliced)")
    g.add_argument("--notes", default="", help="library notes line")


def _refuse_raw(out: Path) -> None:
    parts = [s.lower() for s in out.resolve().parts]
    if any(a == "data" and b == "raw" for a, b in zip(parts, parts[1:])):
        raise CliError(f"refusing to write under data/raw/ ({out})")


def check_out_dir(out: Path, overwrite: bool) -> None:
    """python.md: never overwrite silently — a non-empty --out needs --overwrite."""
    _refuse_raw(out)
    if out.exists():
        if not out.is_dir():
            raise CliError(f"--out {out} exists and is not a folder")
        if any(out.iterdir()) and not overwrite:
            raise CliError(f"--out {out} is not empty; pass --overwrite to write into it (same-name files are "
                           "replaced, nothing is deleted) or choose an empty folder")


def _out_target(a: argparse.Namespace) -> Optional[Path]:
    """The --out folder, checked but NOT created (nothing is written before every input is
    validated); None = a temporary staging folder, made at write time, when only --library is given."""
    if a.out is None and getattr(a, "library", None):
        return None
    out = Path(a.out if a.out is not None else "out")
    check_out_dir(out, a.overwrite)
    return out


# --------------------------------------------------------------------------- #
# input validation — all of it before anything is written
# --------------------------------------------------------------------------- #
def validate_run_args(a: argparse.Namespace) -> None:
    """Band / pass / output arguments: counts ≥ 1, per-band lists numeric, > 0 and (with --bands N)
    exactly N long, one band mode, a legal library category.  Raises CliError."""
    for flag, attr in (("--bands", "bands"), ("--layers-per-band", "layers_per_band"), ("--budget", "budget"),
                       ("--passes", "passes")):
        v = getattr(a, attr, None)
        if v is not None and v < 1:
            raise CliError(f"{flag} must be ≥ 1 (got {v})")
    chosen = [x for x in ("bands", "layers_per_band", "budget") if getattr(a, x, None) is not None]
    if len(chosen) > 1:
        raise CliError("give only one of --bands, --layers-per-band, --budget")
    for flag, attr in (("--speeds", "speeds"), ("--arc-diameters", "droplets")):
        vals = _floats(getattr(a, attr, None), flag)
        if vals is None:
            continue
        if not chosen:
            raise CliError("--speeds/--arc-diameters are per band: also give --bands, --layers-per-band or --budget")
        if not vals:
            raise CliError(f"{flag}: no values given")
        bad = [v for v in vals if not v > 0]
        if bad:
            raise CliError(f"{flag}: every value must be > 0 (got {bad[0]:g})")
        if getattr(a, "bands", None) is not None and len(vals) != a.bands:
            raise CliError(f"{flag}: expected {a.bands} values (one per band, --bands {a.bands}), got {len(vals)}")
    if getattr(a, "library", None):
        probs = validate_name(a.category)
        if probs:
            raise CliError("--category " + "; ".join(probs))


def _positive(flag: str, v: Optional[float]) -> None:
    if v is not None and not v > 0:
        raise CliError(f"{flag} must be > 0 (got {v:g})")


def validate_scale_args(a: argparse.Namespace) -> None:
    """--height (µm) / --scale: > 0 and not both (checked here, before the pipeline is called); v0.6: the
    size-to-fit limits --max-height / --max-width / --max-depth replace both."""
    _positive("--height", a.height)
    _positive("--scale", a.scale)
    if a.height is not None and a.scale is not None:
        raise CliError("give --height or --scale, not both")
    box = _fit_box(a)
    for flag, v in (("--max-height", getattr(a, "max_height", None)), ("--max-width", getattr(a, "max_width", None)),
                    ("--max-depth", getattr(a, "max_depth", None))):
        _positive(flag, v)
    if box is not None and (a.height is not None or a.scale is not None):
        raise CliError("give the size-to-fit limits (--max-height / --max-width / --max-depth) or --height / "
                       "--scale, not both")
    if getattr(a, "separate_height", False) and box is None:
        raise CliError("--separate-height goes with the size-to-fit limits (--max-width / --max-depth, "
                       "+ --max-height)")


def _fit_box(a: argparse.Namespace):
    """The size-to-fit limits as a sizing.FitBox (µm), or None when none is given (v0.6)."""
    from .sizing import FitBox
    v = (getattr(a, "max_height", None), getattr(a, "max_width", None), getattr(a, "max_depth", None))
    if all(x is None for x in v):
        return None
    return FitBox(max_height_um=v[0], max_width_um=v[1], max_depth_um=v[2])


def _fit(a: argparse.Namespace, mesh, prof: ProcessProfile, out=None):
    """(scale, z_scale, fit dict) from the size-to-fit limits, the fit line(s) printed to `out` (stderr); (None, None,
    None) without limits."""
    box = _fit_box(a)
    if box is None:
        return None, None, None
    from .sizing import fit_box
    try:
        fr = fit_box(mesh.extents, box, prof.layer_height_um, separate_height=bool(getattr(a, "separate_height", False)))
    except ValueError as e:
        raise CliError(f"size-to-fit: {e}") from e
    out = sys.stderr if out is None else out
    print(f"size-to-fit ({box.describe()}): {fr.line()}", file=out)
    for n in fr.notes:
        print(f"size-to-fit: {n}", file=out)
    d = {"box_um": {"max_height": box.max_height_um, "max_width": box.max_width_um, "max_depth": box.max_depth_um},
         "separate_height": fr.separate_height, "scale": fr.scale, "z_scale": fr.z_scale,
         "limited_by": fr.limited_by, "size_um": [round(v, 3) for v in fr.size_um], "n_layers": fr.n_layers,
         "notes": list(fr.notes)}
    return fr.scale, fr.z_scale, d


def _check_mesh_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"no such mesh file: {path}")
    if path.stat().st_size == 0:
        raise CliError(f"{path.name} is empty (0 bytes) — not a mesh file")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _package_versions() -> dict[str, str]:
    from importlib import metadata
    out = {}
    for pkg in _PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            continue
    return out


def write_provenance(out: Path, name: str, a: argparse.Namespace, inputs: Sequence[Path],
                     outputs: Sequence[Path], profile: Optional[ProcessProfile] = None) -> Path:
    """<out>/<name>.provenance.json — command, args, input paths + SHA-256, outputs + SHA-256,
    ajslice/Python/package versions, UTC time (python.md)."""
    from . import __version__
    argv = list(getattr(a, "_argv", []) or [])
    args = {k: v for k, v in vars(a).items() if not k.startswith("_") and k != "func"
            and not (k in QUIET_ARGS and v is None)}
    d: dict[str, Any] = {
        "tool": "ajslice", "ajslice_version": __version__,
        "subcommand": a.cmd + (f" {a.shape}" if getattr(a, "shape", None) else ""),
        "command": (getattr(a, "_prog", None) or _prog()) + " " + shlex.join(argv), "argv": argv, "args": args,
        "cwd": str(Path.cwd()),
        "inputs": [{"path": str(Path(p).resolve()), "sha256": sha256_file(Path(p)),
                    "bytes": Path(p).stat().st_size} for p in inputs],
        "outputs": [{"file": Path(p).name, "sha256": sha256_file(Path(p))} for p in outputs if Path(p).is_file()],
        "utc_time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": _package_versions(),
    }
    if profile is not None:
        d["profile"] = {k: v for k, v in record_dict(profile_asdict(profile)).items() if k != "preset_notes"}
        d["profile_user_supplied"] = record_names(profile.user_supplied)
        d["profile_provenance"] = profile.provenance_lines()
    path = out / f"{name}.provenance.json"
    path.write_text(json.dumps(d, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# summaries
# --------------------------------------------------------------------------- #
def plan_summary(plan: BuildPlan, bands=None, files: Sequence[Path] = ()) -> dict:
    """<name>_plan.json (v0.1 schema; file names instead of paths)."""
    d = {"name": plan.name, "profile": record_dict(profile_asdict(plan.profile)), "n_layers": plan.n_layers,
         "n_columns": len(plan.columns), "n_paths": len(plan.paths), "passes": plan.passes,
         "cal_box_mm": plan.cal_box_mm, "predicted_features": plan.predicted_features(),
         "source_stl": plan.source_stl, "scale_note": plan.scale_note,
         "flags": summarize(plan.flags), "worst": plan.worst_flag().value,
         "fails": [f.message for f in plan.flags if f.severity.value == "fail"][:50],
         "files": [Path(f).name for f in files]}
    if bands:
        d["bands"] = [record_dict(asdict(b)) for b in bands]
    if getattr(plan, "reference_set", None) is not None:
        from .refset import summary_block
        d["reference_set"] = summary_block(plan, bands)
    return d


def _lean_report(plan: BuildPlan) -> tuple[list[dict], list[str]]:
    try:
        from .slicer.overhang import column_lean_report
        p = plan.profile
        return list(column_lean_report(plan.columns, p.critical_angle_deg, p.layer_height_mm, profile=p)), []
    except Exception as exc:                         # optional: summary still valid without it
        return [], [f"lean report unavailable: {exc.__class__.__name__}: {exc}"]


#: Which summary values are our calculations (label them "(ours)").
OURS_NOTE = ("(ours) = calculated by ajslice from the mesh, the user's inputs and the [ASSUMED] layer-height "
             "estimate, not measured: predicted_features*, overhang, lean, support, flag_counts, worst_flags, "
             "dropped_subtrace* / subtrace_area_fraction, bands[].z_raise_um, bands[].arc_r_mm*")


def build_summary(plan: BuildPlan, result=None, bands=None, band_results=None,
                  files: Sequence[Path] = (), base: Optional[dict] = None) -> dict:
    """`SliceResult.summary()` (+ files, bands, route text).  Parametric plans get a
    SliceResult without a mesh, so the console reads one schema for both.  `base` = an already
    computed `result.summary()` (avoids computing it twice)."""
    from .lisp.emit import (ARC_R_RULE, CAL_BOX_LINE, LAB_ROUTE, NO_CAL_BOX_LINE, Z_RAISE_DATUM, drawn_arc_radii,
                            format_band_checklist, new_drawing_line)
    from .pipeline import SliceResult
    if base is None:
        if result is None:
            lean, notes = _lean_report(plan)
            result = SliceResult(plan=plan, mesh=None, scale_note=plan.scale_note, lean_report=lean, notes=notes)
        base = result.summary()
    d = dict(base)
    d["files"] = [Path(f).name for f in files]
    d["lab_route"] = LAB_ROUTE
    d["cal_box_line"] = CAL_BOX_LINE if plan.cal_box_mm else NO_CAL_BOX_LINE
    d["calculations_note"] = OURS_NOTE
    whole = drawn_arc_radii(plan)
    d["arc_r_mm_drawn"] = None if whole is None else [round(whole[0], 6), round(whole[1], 6)]
    d["arc_r_rule"] = ARC_R_RULE if plan.layers else "parametric: radius as generated (default droplet/2)"
    if getattr(plan, "alternate_starts", False) or getattr(plan, "lead_in", False):     # off: no key, as before
        d["starts"] = {"alternate": bool(getattr(plan, "alternate_starts", False)),
                       "lead_in": bool(getattr(plan, "lead_in", False)), "verify": "[VERIFY by a print]"}
    if bands:
        out_b = []
        for b, r in zip(bands, band_results):
            rng = drawn_arc_radii(plan, b)
            out_b.append({
                "index": b.index, "label": b.label, "file": r.path.name, "k_start": b.k_start,
                "k_end": b.k_end, "layers": b.k_end - b.k_start, **record_dict({"arc_diameter_um": b.arc_diameter_um}),
                # the radius the band file DRAWS (min over its columns; None = no Arcs) + the full range
                "arc_r_mm": None if rng is None else round(rng[0], 6),
                "arc_r_mm_range": None if rng is None else [round(rng[0], 6), round(rng[1], 6)],
                "scan_speed_mm_s": b.scan_speed_mm_s,
                "z_raise_um": b.z_raise_um, "z_raise_basis": f"k_start × layer height (ours); {Z_RAISE_DATUM}",
                "predicted_features": r.predicted_features, "note": b.note})
        d["bands"] = out_b
        d["band_checklist"] = format_band_checklist(plan.name, len(bands))
        from .lisp.order import drawn_passes
        d["band_new_drawing"] = new_drawing_line(1 if drawn_passes(plan) else plan.passes)
        d["run_sheet"] = f"{plan.name}_runsheet.md"
    if getattr(plan, "reference_set", None) is not None:
        from .refset import summary_block
        d["reference_set"] = summary_block(plan, bands)
    return d


# --------------------------------------------------------------------------- #
# shared output stage
# --------------------------------------------------------------------------- #
def _band_request(a: argparse.Namespace) -> bool:
    """True when a band mode was given (validate_run_args has checked the values)."""
    return any(getattr(a, x, None) is not None for x in ("bands", "layers_per_band", "budget"))


def plan_bands(plan: BuildPlan, a: argparse.Namespace):
    """Band specs for the requested mode, or None.  A band count that the plan cannot hold (more bands
    than layers, wrong per-band list length) is a CliError — raised BEFORE anything is written."""
    if not _band_request(a):
        return None
    from .lisp.bands import make_bands, split_by_feature_budget
    zr = not a.no_z_raise
    speeds, drops = _floats(a.speeds, "--speeds"), _floats(a.droplets, "--arc-diameters")
    try:
        if a.budget is not None:
            return split_by_feature_budget(plan, a.budget, speeds=speeds, droplets_um=drops, z_raise=zr)
        return make_bands(plan, n_bands=a.bands, layers_per_band=a.layers_per_band,
                          speeds=speeds, droplets_um=drops, z_raise=zr)
    except ValueError as e:
        mode = ("--budget" if a.budget is not None else "--bands" if a.bands is not None else "--layers-per-band")
        raise CliError(f"{mode}: {e} (the plan has {plan.n_layers} layer(s))") from e


def _output_names(plan: BuildPlan, bands) -> list[str]:
    names = [plan.name] + ([f"{plan.name}_{b.label}" for b in bands] if bands else [])
    for n in names:
        probs = validate_name(n)
        if probs:
            raise CliError("output name " + "; ".join(probs))
    return names


def _final_line(plan: BuildPlan, n_files: int, final_dir: Path, bands, report: Optional[dict]) -> str:
    fl = summarize(plan.flags)
    fails = sum(v for k, v in fl.items() if k.startswith("fail"))
    warns = sum(v for k, v in fl.items() if k.startswith("warn"))
    rep = report or {}
    n_drop = sum(L.dropped_subtrace for L in plan.layers)
    extra = ""
    if n_drop:
        frac = rep.get("subtrace_area_fraction")
        extra += (f" | {n_drop} sub-trace contour(s) dropped"
                  + (f" ({frac:.1%} of contour area)" if isinstance(frac, (int, float)) else ""))
    holes = rep.get("closed_subtrace_holes")
    holes = len(holes) if isinstance(holes, (list, tuple, dict)) else (holes or 0)
    if holes:
        extra += f" | {int(holes)} sub-trace hole(s) closed"
    wd = rep.get("widened") or {}
    if wd.get("features"):                       # v0.6
        extra += (f" | {wd['features']} thin contour(s) widened to one trace"
                  + (f" ({wd['merged_features']} merged)" if wd.get("merged_features") else ""))
    if wd.get("gaps_closed") or wd.get("gaps_narrowed"):
        extra += f" | gaps: {wd.get('gaps_closed', 0)} closed, {wd.get('gaps_narrowed', 0)} narrowed"
    return (f"{plan.name}: {len(plan.columns)} columns, {len(plan.paths)} paths, {plan.n_layers} layers, "
            f"{plan.passes} pass(es), {n_files} file(s) in {final_dir}{os.sep}"
            + (f", {len(bands)} bands" if bands else "")
            + f" | FAIL {fails} WARN {warns}{extra} | predicted features {plan.predicted_features()}")


# =========================================================================== v1.1 G4 — BEGIN
# the pending print record at Export (docs/RECORDS.md §1): `<name>.print_record.json` next to the .lsp, written by
# write_outputs below AND by the app's Export sheet (gui/export.py), with the same function
def write_pending_record(plan: Any, profile: Any, files: Sequence[Path], lsp: Path, *, design_note: str = "",
                         sets: Optional[dict] = None) -> Path:
    """`records.write_pending(records.pending_record(plan, profile, files, lsp=lsp))` next to the .lsp.  `sets`: values
    the app knows for this export (the ink picked in the header) — checked by `records.apply_sets`; everything else
    stays EMPTY.  A pending record of an EARLIER export of the same name is replaced (its .lsp was replaced too), but
    the print_ids it was logged as are kept under "previous_exports" (each print stays its own row in prints.csv)."""
    from . import records as R
    rec = R.pending_record(plan, profile, [Path(f) for f in files if f], lsp=Path(lsp), design_note=design_note)
    if sets:
        R.apply_sets(rec, {k: v for k, v in sets.items() if v not in (None, "")})
    path = R.pending_path_for(lsp)
    if path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old = None
        if isinstance(old, dict):
            prev = list(old.get("previous_exports") or [])
            if old.get("logged"):
                prev.append({"lsp_sha256": (old.get("export") or {}).get("lsp_sha256"), "created": old.get("created"),
                             "logged": old.get("logged")})
            if prev:
                rec["previous_exports"] = prev
    return R.write_pending(rec, path, overwrite=True)
# =========================================================================== v1.1 G4 — END


def write_outputs(plan: BuildPlan, a: argparse.Namespace, out: Optional[Path], *,
                  result=None, inputs: Sequence[Path] = (), extras: Optional[dict] = None,
                  expected_fail=None) -> int:
    """Plan everything (bands, band OVERLAP flags, names) → THEN write: whole .lsp (+bands, +run sheet,
    +dxf, +json, +sheet) → provenance → library → one summary line.  `out` None = staging folder.

    A failure while writing removes the files this run created (files that existed before are kept).
    v0.5.2: `extras` {file name: bytes | str} are written with the outputs (the calibration coupon's measurement
    sheet and map); `expected_fail(flag) -> bool` marks FAIL flags the structure is made to show (exit 0 if every
    FAIL is expected)."""
    from .lisp.bands import emit_bands
    from .lisp.emit import emit_lisp
    # ---------------- phase 1: plan + validate (nothing on disk yet) ----------------
    ref_on = bool(getattr(a, "reference_set", False))
    if ref_on:                                   # after the checks (they never judge it); before the bands (a feature
        from . import refset                     # budget counts it)
        refset.attach(plan)
    bands = plan_bands(plan, a)
    if bands:
        plan.flags = list(plan.flags) + check_band_overlap(plan, bands)
    if ref_on:                                   # one set per file: a slot per band; its clearance checked
        refset.attach(plan, bands=bands)
        extras = dict(extras or {})
        extras[f"{plan.name}_reference.csv"] = refset.sheet_csv(refset.sheet_rows(plan, bands))
    _output_names(plan, bands)
    if a.dxf:
        try:
            from .lisp.dxf import emit_dxf
        except ImportError as e:
            raise CliError(f"--dxf needs ezdxf ({e})") from e
    report = result.summary() if result is not None else None
    # ---------------- phase 2: write ----------------
    staging = out is None
    if staging:
        out = Path(tempfile.mkdtemp(prefix="ajslice_stage_"))
    created_dir = not out.exists()
    before = {f.name for f in out.iterdir()} if out.exists() else set()
    files: list[Path] = []
    try:
        out.mkdir(parents=True, exist_ok=True)
        whole = emit_lisp(plan, out, slice_report=report)
        files.append(whole.path)
        if a.dxf:
            files.append(emit_dxf(plan, out))
        be = None
        if bands:
            be = emit_bands(plan, out, bands, slice_report=report)
            files += be.paths + [be.runsheet_path]
            if a.dxf:
                files += [emit_dxf(plan, out, name=f"{plan.name}_{b.label}", band=b) for b in bands]
        if a.plan_json:
            jp = out / f"{plan.name}_plan.json"
            jp.write_text(json.dumps(plan_summary(plan, bands, files + [jp]), indent=2, default=str), encoding="utf-8")
            files.append(jp)
        for fname, data in (extras or {}).items():
            xp = out / fname
            xp.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
            files.append(xp)
        sheet_png: Optional[bytes] = None
        if a.sheet or a.library:
            try:
                from .preview.frames import LayerSweep
                sheet_png = LayerSweep(plan).contact_sheet(12)
                if a.sheet:
                    sp = out / f"{plan.name}_preview.png"
                    sp.write_bytes(sheet_png)
                    files.append(sp)
            except Exception as e:                    # preview is optional, never fatal
                print(f"warning: contact sheet skipped: {e}", file=sys.stderr)
        summary_path = None
        if a.summary_json:
            summary_path = out / f"{plan.name}_summary.json"
            prov_name = out / f"{plan.name}.provenance.json"
            d = build_summary(plan, result, bands, be.results if be else None, files + [summary_path, prov_name],
                              base=report)
            if getattr(a, "_estimate", None):
                d["estimate"] = a._estimate            # v0.3: the pre-slice estimate vs the actual time
            summary_path.write_text(json.dumps(d, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
            files.append(summary_path)
        files.append(write_provenance(out, plan.name, a, inputs, files, plan.profile))
    except BaseException:
        for f in files:
            if f.name not in before:
                Path(f).unlink(missing_ok=True)
        for f in out.iterdir() if out.exists() else ():
            if f.name not in before and f.is_file():   # anything half-written by this run
                f.unlink(missing_ok=True)
        if staging or (created_dir and out.exists() and not any(out.iterdir())):
            shutil.rmtree(out, ignore_errors=True)
        raise
    final_dir = out
    pending = None
    if not staging:                              # v1.1 G4: the pending print record (not filed into the library)
        try:
            pending = write_pending_record(plan, plan.profile, files, whole.path)
        except Exception as e:                    # the outputs stand; the record is a convenience — said, not fatal
            print(f"warning: no pending print record ({e.__class__.__name__}: {e})", file=sys.stderr)
    if a.library:
        from .library import StructureLibrary
        try:
            lib = StructureLibrary(Path(a.library))
            final_dir = lib.add(plan, [f for f in files if f.exists()], a.category, plan.name,
                                notes=a.notes, preview_png=sheet_png)
        except Exception as e:
            raise CliError(f"library filing failed ({e}); the outputs are in {out}") from e
        print(f"filed in library: {final_dir}")
        if staging:
            shutil.rmtree(out, ignore_errors=True)
    if summary_path is not None:
        print(f"summary json: {final_dir / summary_path.name}")
    if pending is not None:                      # v1.1 G4 (before the one summary line, which stays the last)
        print(f"pending print record: {pending} — after printing: ajslice records log --csv <registry>/prints.csv "
              f"--from {pending.name} --set …")
    if ref_on:
        n_files = 1 + len(bands or ())
        print(f"reference set: {refset.REF_PILLAR_ID} (pillar) and {refset.REF_WALL_ID} (wall) on layer "
              f"{refset.REF_LAYER} in each of the {n_files} .lsp file(s), counted in the features and the time; measure "
              f"them in {plan.name}_reference.csv, then: {_prog()} runs store {plan.name}_reference.csv --runs <folder> "
              "--date YYYY-MM-DD --ink <ink id> --speed <mm/s>")
    print(_final_line(plan, len(files), final_dir, bands, report))
    for f in files:
        log.info("wrote %s", f.name)
    fails = sum(v for k, v in summarize(plan.flags).items() if k.startswith("fail"))
    if fails and expected_fail is not None:
        from .model import Severity
        unexpected = [f for f in plan.flags if f.severity == Severity.FAIL and not expected_fail(f)]
        if not unexpected:
            print(f"expected: all {fails} FAIL flag(s) are the ones this structure is made to show (exit 0)")
            return 0
    return 1 if fails else 0


def _check_name(a: argparse.Namespace) -> None:
    """--name is the command typed in AutoCAD and the file's stem: an illegal one is refused with the legal form."""
    if a.name:
        probs = validate_name(a.name)
        if probs:
            from .pipeline import safe_command_name
            raise CliError("; ".join(probs) + f" — the name is the command typed in AutoCAD; try --name "
                           f"{safe_command_name(a.name)}")


# --------------------------------------------------------------------------- #
# subcommands
# --------------------------------------------------------------------------- #
def cmd_params(a: argparse.Namespace) -> int:
    p = profile_from_args(a)
    d = record_dict(profile_asdict(p))
    # v0.7: the drift limit for the drops that get printed — sliced parts (growth matched, the pipeline default) and
    # plans built directly (gen pad / wavy / grid / coupon: one drop per layer) differ when drops are left out
    dx_slice, dx_gen = p.max_dx_mm("auto") * 1000.0, p.max_dx_mm("off") * 1000.0
    d.update(arc_r_mm=p.arc_r_mm, max_dx_um=dx_slice, max_dx_um_one_drop_per_layer=dx_gen,
             layer_height_mm=p.layer_height_mm, pillar_max_diam_mm=p.pillar_max_diam_mm,
             provenance=p.provenance_lines())
    print(json.dumps(d, indent=2, ensure_ascii=False))
    drift = (f"{dx_slice:.3f} µm/layer" if abs(dx_slice - dx_gen) < 1e-9 else
             f"{dx_slice:.3f} µm/layer sliced (growth matched), {dx_gen:.3f} µm/layer one drop per layer (gen)")
    print(f"profile: nozzle {p.nozzle_um}, arc diameter {p.arc_diameter_um:g} µm, bead width {_bead_text(p)}, "
          f"layer {p.layer_height_um:g} µm "
          f"[ASSUMED], crit {p.critical_angle_deg:g}° → max drift {drift} | predicted features n/a")
    return 0


def _int_list(s: Optional[str], flag: str) -> Optional[list]:
    v = _floats(s, flag)
    if v is None:
        return None
    if any(x < 1 or x != int(x) for x in v):
        raise CliError(f"{flag}: whole numbers ≥ 1 (got {s})")
    return [int(x) for x in v]


def cmd_gen_coupon(a: argparse.Namespace) -> int:
    """v0.5.2: the calibration coupon (.lsp) + its measurement sheet (CSV) + its feature map (PNG)."""
    from .calibration import coupon, map_png, sheet_csv
    from .model import Severity
    _check_name(a)
    validate_run_args(a)
    kw = dict(wall_layers=_int_list(a.walls, "--walls"), pillar_drops=_int_list(a.pillars, "--pillars"),
              pad_layers=_int_list(a.pads, "--pads"), gap_um=_floats(a.gaps, "--gaps"),
              angles_deg=_floats(a.angles, "--angles"), angle_layers=a.angle_layers, gap_layers=a.gap_layers,
              pillar_reps=a.reps)
    # v1.6: the new rows (ledges, Arc stroke, wall ladder by layers, tall gap comb); --v15 = the 1.5 coupon
    kw.update(v16_rows=not getattr(a, "v15", False), ledge_um=_floats(getattr(a, "ledges", None), "--ledges"),
              tall_gap_um=_floats(getattr(a, "tall_gaps", None), "--tall-gaps"))
    for flag, key in (("--ledges", "ledge_um"), ("--tall-gaps", "tall_gap_um")):
        if kw[key] is not None and any(g <= 0 for g in kw[key]):
            raise CliError(f"{flag}: positive µm values")
    # coupon revision 2 (--revision 2): its own rows' options; revision 1 (the default) passes nothing new
    rev2 = getattr(a, "revision", None) == 2
    r2 = dict(stroke_um=_floats(getattr(a, "strokes", None), "--strokes"),
              sweep_steps_um=_floats(getattr(a, "steps", None), "--steps"), sweep_rows=getattr(a, "sweep_rows", None))
    if not rev2:
        given = [f for f, k in (("--strokes", "stroke_um"), ("--steps", "sweep_steps_um"), ("--sweep-rows", "sweep_rows"))
                 if r2[k] is not None]
        if given:
            raise CliError(f"{', '.join(given)}: options of coupon revision 2 (add --revision 2)")
    else:
        if kw["angles_deg"] is not None:
            raise CliError("--angles: revision 2 sweeps lean steps per layer, not angles (use --steps, µm per layer)")
        for flag, key in (("--strokes", "stroke_um"), ("--steps", "sweep_steps_um")):
            if r2[key] is not None and any(g <= 0 for g in r2[key]):
                raise CliError(f"{flag}: positive µm values")
        if r2["sweep_rows"] is not None and r2["sweep_rows"] < 1:
            raise CliError(f"--sweep-rows must be ≥ 1 (got {r2['sweep_rows']})")
        kw.update(revision=2, **r2)
    if kw["gap_um"] is not None and any(g <= 0 for g in kw["gap_um"]):
        raise CliError("--gaps: positive µm values")
    if kw["angles_deg"] is not None and any(not 0 < x <= 90 for x in kw["angles_deg"]):
        raise CliError("--angles: degrees from the substrate in (0, 90]")
    for flag, v in (("--angle-layers", a.angle_layers), ("--gap-layers", a.gap_layers), ("--reps", a.reps)):
        if v is not None and v < 1:
            raise CliError(f"{flag} must be ≥ 1 (got {v})")
    prof = profile_from_args(a)
    out = _out_target(a)
    plan, feats = coupon(prof, name=a.name or "Calibration_Coupon", **kw)
    if getattr(a, "order", None):
        plan.order = a.order
    _start_options(plan, a)
    run_all_checks(plan)
    crit = prof.critical_angle_deg
    expected = lambda f: f.code in ("ANGLE", "STEP") and f.severity == Severity.FAIL and str(f.message).startswith(
        ("A", "X") if rev2 else "A")                      # revision 2: its lean-step columns (X…) past the limit
    extras = {f"{plan.name}_measurements.csv": sheet_csv(feats), f"{plan.name}_map.png": map_png(plan, feats)}
    rc = write_outputs(plan, a, out, extras=extras, expected_fail=expected)
    print(f"coupon: {len(feats) - 1} features to measure — fill {plan.name}_measurements.csv (SEM / Keyence), then "
          f"`{_prog()} calibrate-fit {plan.name}_measurements.csv --base {prof.nozzle_um} --id <name> --out "
          f"my_nozzles.json`; angle columns below your {crit:g}° critical angle (or past the lean step) FAIL by design")
    if kw["v16_rows"]:                                    # v1.6
        from .calibration import v16_row
        row = lambda k: [f for f in feats if v16_row(f.id, f.group) == k]
        val = lambda k: "/".join(f"{f.value:g}" for f in row(k) if k != "E" or f.id.endswith("w"))
        lad = "/".join(str(f.n) for f in row("S"))
        tg = next((f.n for f in row("T")), 0)
        print(f"v1.6 rows: ledges {val('E')} µm on walls and pillars; Arc stroke row ArcR {val('R')} µm; wall "
              f"ladder by layers {lad}; tall gap comb {val('T')} µm at {tg} layers — calibrate-fit writes the "
              "Arc stroke, the largest ledge that stood, the width table and the tall clearance, each marked measured "
              "(--v15: the coupon without these rows)")
    if rev2:                                              # coupon revision 2
        from .calibration import rev2_row, step_id_parts
        cs = [f for f in feats if rev2_row(f.id, f.group) == "C"]
        xs = [f for f in feats if rev2_row(f.id, f.group) == "X"]
        rows = sorted({step_id_parts(f.id)[0] for f in xs})
        st = "; ".join(f"row {r}: " + "/".join(f"{step_id_parts(f.id)[1]:g}" for f in xs
                                               if step_id_parts(f.id)[0] == r and step_id_parts(f.id)[1] > 0)
                       for r in rows)
        print(f"revision 2: short strokes {'/'.join(f'{f.value:g}' for f in cs)} µm at {cs[0].n if cs else 0} layers; "
              f"lean steps (µm per layer) {st}, each row with its vertical column X<row>s0; lines "
              f"{next((f.n for f in feats if f.group == 'line'), 0)} layers — calibrate-fit gives the shortest stroke "
              "whose ends stayed level, each row's growth and the angle of every step at it")
    return rc


def cmd_calibrate_fit(a: argparse.Namespace) -> int:
    """v0.5.2: a filled measurement sheet → the fitted values + a preset table with one measured entry."""
    from .calibration import LAYER_FROM, JointSheetError, fit, preset_table
    src = Path(a.sheet)
    if not src.is_file():
        raise CliError(f"{src}: no such file")
    try:
        res = fit(src)
    except JointSheetError:                             # v1.0: the joint coupon has its own fit —
        # v1.3 (H2): calibrate-fit runs it (never as a calibration coupon), the pin-hinge row's fit included
        print(f"{src}: this is a joint-coupon sheet — fitting it as `{_prog()} gen joint-coupon --fit` does")
        a.fit = str(src)
        if getattr(a, "nozzle", None) is None:
            a.nozzle = None
        return _joint_fit(a)
    except (KeyError, ValueError) as e:
        raise CliError(f"{src}: not a measurement sheet ({e})") from e
    for line in res.lines():
        print(line)
    if a.out:
        if a.layer_from not in LAYER_FROM:
            raise CliError(f"--layer-from: one of {', '.join(LAYER_FROM)}")
        try:
            table = preset_table(res, a.base, preset_id=a.id, ink=a.ink or "", layer_from=a.layer_from)
        except KeyError as e:
            raise CliError(str(e)) from e
        outp = Path(a.out)
        if outp.exists() and not a.overwrite:
            raise CliError(f"{outp} exists (add --overwrite)")
        from .model import saved_preset_table                 # 1.9: readable by 1.8.3 too
        outp.write_bytes(json.dumps(saved_preset_table(table), indent=1, ensure_ascii=False).encode("utf-8"))
        e = table["presets"][a.id]
        print(f"wrote {outp}: preset {a.id!r} — layer height {e.get('layer_height_um')} µm (from {a.layer_from}), "
              f"walls {e.get('path_layer_um', '—')}, fills {e.get('fill_layer_um', '—')} µm per layer; bead width "
              f"{e.get('line_width_um')} µm; clearance {e.get('clearance_um')} µm; critical angle "
              f"{e.get('critical_angle_deg', '—')}°, lean step {e.get('max_lean_step_um', '—')} µm per drop")
        if res.has_v16():                                 # v1.6: the new rows' fields, when the sheet has them
            print(f"v1.6 rows: Arc stroke {e.get('arc_stroke_um', '—')} µm; largest ledge that stood "
                  f"{e.get('flat_ledge_um', '—')} µm; clearance {e.get('clearance_um')} µm at "
                  f"{e.get('clearance_layers', '—')} layers; bead width by layers "
                  f"{e.get('line_width_by_layers', '—')}")
        print(f"use it: set AJSLICE_NOZZLES={outp.resolve()} (the whole table, with your entry), then --nozzle {a.id}; "
              "the critical angle in it is a starting value — confirm it (--crit)")
    return 0


def cmd_gen(a: argparse.Namespace) -> int:
    from .generators import pad_2d, pillar_grid, wavy_wall
    _check_name(a)
    validate_run_args(a)
    if a.shape == "grid":
        angles, dxs = _floats(a.angles, "--angles"), _floats(a.dx, "--dx")
        if (angles is None) == (dxs is None):
            raise CliError("grid: give exactly one of --angles or --dx")
        for flag, v in (("--layers", a.layers), ("--rows", a.rows)):
            if v < 1:
                raise CliError(f"{flag} must be ≥ 1 (got {v})")
        _positive("--cell", a.cell)
    else:
        _positive("--dia", a.dia)
        for flag, attr in (("--step", "step"), ("--spacing", "spacing"), ("--xstep", "xstep")):
            if hasattr(a, attr):
                _positive(flag, getattr(a, attr))
        pitch = _pad_pitch_arg(a) if a.shape == "pad" else None          # v1.0 B2
        n_layers = _gen_layers(a, 8 if a.shape == "pad" else 20)        # v1.1 A5: --layers = --passes
    prof = profile_from_args(a)
    out = _out_target(a)
    if a.shape == "pad":
        try:
            plan = pad_2d(a.dia, None, prof, pitch=pitch, step_deg=a.step, name=a.name, layers=n_layers,
                          rotate_deg=a.rotate)                                    # v1.0 B2: --pitch; v1.1 A5: --rotate
        except ValueError as exc:
            raise CliError(str(exc)) from None
        _print_pad_pitch(plan)
        _print_layers(plan)
    elif a.shape == "wavy":
        try:
            plan = wavy_wall(a.dia, None, prof, y_spacing_mm=a.spacing / 1000.0, x_step_mm=a.xstep / 1000.0,
                             name=a.name, trim=a.trim, layers=n_layers, rotate_deg=a.rotate,
                             phase_deg=a.phase)                                   # v1.0 B2: --trim; v1.1 A5
        except ValueError as exc:
            raise CliError(str(exc)) from None
        _print_layers(plan)
    else:
        radii = _floats(a.radii, "--radii")
        if radii is not None:
            radii = [r / 1000.0 for r in radii]
        plan = pillar_grid(prof, a.layers, a.cell / 1000.0, a.rows,
                           col_dx_mm=None if dxs is None else [d / 1000.0 for d in dxs],
                           col_angles_deg=angles, col_radius_mm=radii, name=a.name or "PILLAR_GRID")
        if a.cal_box:
            plan.cal_box_mm = 10.0
        if a.passes:
            plan.passes = a.passes                 # pad / wavy: the generator turns --passes / --layers into layers
    plan.order = getattr(a, "order", None) or "rows"
    _start_options(plan, a)
    if getattr(a, "base_pad", None):                  # v1.2: a circular 2D pad under the study
        from .generators import add_base_pad
        try:
            info = add_base_pad(plan, prof, layers=a.base_pad)
        except ValueError as exc:
            raise CliError(str(exc)) from None
        print(f"base pad: Ø {info['diameter_um']:.0f} µm, {info['layers']} layer(s); the design starts on layer "
              f"{info['layers']}")
    run_all_checks(plan)
    return write_outputs(plan, a, out)


PROGRESS_EVERY_S = 2.0      # per-layer progress lines on stderr at most this often (stage lines always)


class _StderrProgress:
    """`progress=` callback for the CLI: one stderr line per stage event, per-layer lines throttled.
    Silent when the `ajslice.progress` logger already prints the same lines (-v)."""

    def __init__(self) -> None:
        import time as _t
        self._t = _t
        self._last = -1e9
        self.n = 0

    def __call__(self, ev) -> None:
        if logging.getLogger("ajslice.progress").isEnabledFor(logging.INFO):
            return
        from .pipeline import _fmt_s
        now = self._t.perf_counter()
        if ev.k is not None and now - self._last < PROGRESS_EVERY_S:
            return                                   # per-layer line: throttled (the stage's result line follows)
        self._last = now
        self.n += 1
        eta = "" if ev.eta_s is None or ev.stage == "done" else f", ETA {_fmt_s(ev.eta_s)}"
        print(f"[{ev.stage}] {ev.message} ({_fmt_s(ev.elapsed_s)}{eta})", file=sys.stderr, flush=True)


def estimate_lines(est, label: str = "estimate") -> list[str]:
    """Human lines for a `progress.SliceEstimate` (stderr for `slice`, stdout for `estimate`)."""
    from .pipeline import _fmt_s
    t = "not timed" if est.est_seconds is None else f"~{_fmt_s(est.est_seconds)}"
    out = [f"{label}: {est.n_layers:,} layers, height {est.height_mm * 1000:.1f} µm, scale x{est.scale:.6g} of "
           f"the mesh as loaded, est. time {t} ({est.workers} worker(s); timed {est.sample_layers} sample "
           f"layer(s)){' — NEEDS CONFIRMATION' if est.needs_confirmation else ''}"]
    out += [f"  {label} note: {n}" for n in est.notes]
    return out


def print_time_lines(pt0, pts, label: str = "as loaded") -> list[str]:
    """v0.4 (S5): the deposition time as given / loaded and at the suggestion."""
    from .pipeline import _fmt_h

    def one(pt) -> str:
        if pt is None or pt.seconds is None:
            return "n/a"
        return f"~{_fmt_h(pt.seconds)} (x{pt.scale:.6g}, {pt.n_layers:,} layers, {pt.length_mm:,.0f} mm of path)"
    out = [f"print time {label}: {one(pt0)}"]
    if pts is not None:
        out.append(f"print time at the suggestion: {one(pts)}")
    out.append("  print time = deposited path length / scan speed, estimated from sampled layers; shutter cycles "
               "ignored [ASSUMED] (ours)")
    return out


def suggestion_lines(sug) -> list[str]:
    if sug.scale is None:
        return [f"suggested scale: none — {sug.notes[-1] if sug.notes else 'no scale reaches the target'}",
                f"  method: {sug.method}"]
    # P-F2: the exact float (repr round-trips) — `--scale <that>` reproduces the --auto-scale plan byte for byte
    kept = " — the model already prints as loaded, kept at x1" if sug.scale == 1.0 else ""
    return [f"suggested scale: x{sug.scale:.6g} (exact {sug.scale!r}) → height {sug.height_mm * 1000:.1f} µm, "
            f"{sug.n_layers:,} layers (--scale {sug.scale!r}){kept}", f"  method: {sug.method}"]


def _confirm_limit_text(est) -> str:
    from .pipeline import _fmt_s
    from .progress import LAYER_CONFIRM, SECONDS_CONFIRM
    why = []
    if est.n_layers > LAYER_CONFIRM:
        why.append(f"{est.n_layers:,} layers > {LAYER_CONFIRM:,}")
    if est.est_seconds is not None and est.est_seconds > SECONDS_CONFIRM:
        why.append(f"~{_fmt_s(est.est_seconds)} > {_fmt_s(SECONDS_CONFIRM)}")
    return " and ".join(why)


def _derived_name(stl_path: Path) -> str:
    """Command name from the file stem (pipeline.safe_command_name), checked before slicing."""
    from .pipeline import safe_command_name
    name = safe_command_name(stl_path.stem)
    probs = validate_name(name)
    if probs:
        raise CliError(f"cannot derive a legal command name from file name '{stl_path.name}' (got '{name}': "
                       + "; ".join(probs) + ") — pass --name")
    return name


def _slice_settings(a: argparse.Namespace) -> dict:
    """The `slice_stl` settings of a run other than its size, progress and workers — shared by the as-loaded slice
    and the turned ones (v1.6), so both slice the same way."""
    return dict(name=a.name, z0_mm=None if a.z0 is None else a.z0 / 1000.0, center_xy=not a.no_center, fill=a.fill,
                passes=(getattr(a, "passes", None) or 1), cal_box_mm=10.0 if getattr(a, "cal_box", False) else None,
                square_fillets=not getattr(a, "keep_fillets", False), thin=getattr(a, "thin", "widen"),
                growth=getattr(a, "growth", "auto"), order=getattr(a, "order", "nearest"),
                edge=getattr(a, "edge", "auto"),
                **({"deposit_support": True} if getattr(a, "deposit_support", False) else {}),   # off: as before
                **({"deposit_support_fast": True} if getattr(a, "deposit_support_fast", False) else {}))


def _sliced(a: argparse.Namespace, stl_path: Path, prof: ProcessProfile, workers: Optional[int]):
    """Estimate (stderr), the confirmation limit (exit 2 unless --yes), --auto-scale, then the one pipeline.
    Returns (SliceResult, estimate dict for summary.json).  Shared by `slice` and `explain` (v0.4)."""
    from .io.stl import load_mesh
    from .pipeline import estimate_slice, slice_stl, suggest_scale
    mesh = load_mesh(stl_path)                    # ValueError for unreadable / empty → exit 2 (main)
    target = None if a.height is None else a.height / 1000.0
    scale = a.scale
    est_extra = {}
    z_scale = None
    thin = getattr(a, "thin", "widen")
    fscale, fz, fit_d = _fit(a, mesh, prof)
    if fit_d is not None:
        scale, z_scale = fscale, fz
        est_extra["fit"] = fit_d
    if a.auto_scale:
        if target is not None or scale is not None:
            print("--auto-scale ignored: --height/--scale/size-to-fit given", file=sys.stderr)
        else:
            sug = suggest_scale(mesh, prof)
            for line in suggestion_lines(sug):
                print(line, file=sys.stderr)
            if sug.scale is None:
                raise CliError("--auto-scale: no uniform scale reaches the survive fraction — pass --height or "
                               "--scale")
            scale = sug.scale
            est_extra["auto_scale"] = {"scale": sug.scale, "height_um": round(sug.height_mm * 1000.0, 3),
                                       "n_layers": sug.n_layers, "method": sug.method}
    try:
        est = estimate_slice(mesh, prof, target_height_mm=target, scale=scale, workers=workers, z_scale=z_scale,
                             thin=thin)
    except ValueError:
        raise
    except Exception as exc:                      # the estimate is advice: fall back to the layer-count limit
        from .pipeline import _scale_factor, layer_count
        from .progress import SliceEstimate
        f = _scale_factor(mesh, target, scale)
        h = float(mesh.extents[2]) * _scale_factor(mesh, target, scale, z_scale)
        n = layer_count(mesh, prof, target_height_mm=target, scale=scale, z_scale=z_scale)
        est = SliceEstimate(n_layers=n, height_mm=h, scale=f, est_seconds=None, needs_confirmation=n > LAYER_CONFIRM,
                            notes=[f"time estimate failed ({exc.__class__.__name__}: {exc}); layer count only"])
    for line in estimate_lines(est):
        print(line, file=sys.stderr)
    if est.needs_confirmation and not a.yes:
        hint = ""
        if not a.auto_scale and target is None and scale is None and fit_d is None:
            try:
                sug = suggest_scale(mesh, prof)
                if sug.scale is not None and sug.scale < 1.0:     # P-F3: a ×1 suggestion is no way out
                    hint = (f"; or scale down: --auto-scale (x{sug.scale:.6g} → {sug.height_mm * 1000:.1f} µm, "
                            f"{sug.n_layers:,} layers)")
            except Exception:                          # the hint is optional
                hint = ""
        raise CliError(f"this slice is above the confirmation limit ({_confirm_limit_text(est)}); nothing was "
                       f"sliced or written — pass --yes to slice anyway{hint or ', or scale down (--height / --scale / --auto-scale)'}")
    del mesh
    progress = _StderrProgress()
    try:
        res = slice_stl(stl_path, prof, target_height_mm=target, scale=scale, progress=progress, workers=workers,
                        z_scale=z_scale, **_slice_settings(a))
        _start_options(res.plan, a)
    except ImportError as e:
        raise CliError(f"slice: slicer module not available ({e})") from e
    actual = res.timings.get("total")
    est_extra.update({k: v for k, v in asdict(est).items()} | {
        "actual_seconds": None if actual is None else round(float(actual), 3),
        "ratio_estimate_to_actual": (None if not actual or est.est_seconds is None
                                     else round(float(est.est_seconds) / float(actual), 3))})
    return res, est_extra


def print_time_line(res) -> Optional[str]:
    """One stdout line with the S5 metric (v0.4)."""
    pt = res.summary().get("print_time") or {}
    if pt.get("seconds") is None:
        return None
    line = (f"print time (ours): {pt['text']}; {pt['passes']} pass(es), arcs {pt['arc_length_mm']:,.1f} mm + "
            f"polylines {pt['polyline_length_mm']:,.1f} mm")
    if pt.get("total_text"):                     # v0.7 travel, v0.8 the shutter-time baseline
        return line + f"; total {pt['total_text']} — Z moves ignored"
    return line + " — shutter cycles, travel and Z moves ignored"


# =========================================================================== v1.6 (D8) — BEGIN
# suggest turning the model (`ajslice.orient`): `estimate` prints one line, `slice --orient best` slices the turned model
ORIENT_HELP = ("as-loaded (default): the model the way up it is in the file; best: turned first when another way up "
               "prints better — fewer FAIL layers, then fewer WARN layers, checked by a real slice at the same size "
               "(the scale factor is kept, so a part lying down is less tall). The model file is never changed.")


def _orient_best(a: argparse.Namespace, stl_path: Path, prof: ProcessProfile, workers: Optional[int], res0,
                 est_extra: dict):
    """`slice --orient best`: score the ways up, slice the best one or two with this run's own settings at the
    as-loaded run's scale, keep the best result (or the as-loaded one) and say which turn in the summary and the
    .lsp header (`orient.header_line`)."""
    from .io.stl import load_mesh
    from .orient import AS_LOADED, checked_from, header_line, suggest
    from .pipeline import slice_stl
    from .progress import LAYER_CONFIRM
    mesh = load_mesh(stl_path)
    s = float(est_extra.get("scale") or 1.0)
    settings = _slice_settings(a)

    def one(pose):
        print(f"orient: slicing the model {pose.text()} to check it (same size, x{s:.6g})", file=sys.stderr)
        return checked_from(pose, slice_stl(stl_path, prof, target_height_mm=None, scale=s,
                                            progress=_StderrProgress(), workers=workers, pose=pose, **settings))
    sug = suggest(mesh, prof, scale=s, slice_fn=one, as_loaded=checked_from(AS_LOADED, res0),
                  layer_limit=None if a.yes else LAYER_CONFIRM)
    del mesh
    for n in sug.notes:
        print(f"  orient note: {n}", file=sys.stderr)
    for c in sug.checked:
        if c is not sug.best:
            c.result = None                          # only the result written is kept
    est_extra["orient"] = sug.as_dict()
    if sug.best is None:
        print(f"orientation: no better way up found — sliced as loaded ({sug.reason})")
        res0.notes.append(header_line(AS_LOADED))
        res0.plan.extra_header.append(header_line(AS_LOADED))
        return res0
    print(f"orientation: {sug.best.pose.text()} before slicing — {sug.counts_text()} (ours); the model file is "
          "unchanged")
    return sug.best.result


def _estimate_orient(a: argparse.Namespace, mesh, prof: ProcessProfile, est, workers: Optional[int],
                     z_scale: Optional[float]):
    """`estimate`: the one orientation line (+ its reason), and with --orient best the estimate of the turned model.
    Slices only below the confirmation limit (above it the line is the mesh score, marked not checked)."""
    from .orient import slice_counts, suggest
    from .pipeline import estimate_slice
    from .progress import LAYER_CONFIRM
    if z_scale is not None:
        print("Way up not checked: --separate-height gives Z its own scale (turning keeps one uniform scale)")
        return None
    kw = dict(workers=workers, thin=getattr(a, "thin", "widen"), square_fillets=not getattr(a, "keep_fillets", False),
              growth=getattr(a, "growth", "auto"), order=getattr(a, "order", "nearest"),
              edge=getattr(a, "edge", "auto"))
    count = slice_counts(mesh, prof, est.scale, **kw)

    def one(pose):
        print(f"orient: slicing the model {pose.text()} to check it", file=sys.stderr)
        return count(pose)
    sug = suggest(mesh, prof, scale=est.scale, slice_fn=one, confirm=not est.needs_confirmation,
                  layer_limit=LAYER_CONFIRM,
                  not_confirmed_reason=f"above the confirmation limit, {_confirm_limit_text(est)}")
    print(sug.line())
    if sug.reason:
        print(f"  orientation: {sug.reason}")
    for n in sug.notes:
        print(f"  orientation note: {n}")
    if getattr(a, "orient", "as-loaded") == "best":
        if sug.pose is None:
            print("estimate --orient best: no better way up found — the estimate above is as loaded")
        else:
            est_t = estimate_slice(sug.pose.apply(mesh), prof, scale=est.scale, workers=workers,
                                   thin=getattr(a, "thin", "widen"))
            print(estimate_lines(est_t, f"estimate {sug.pose.text()}")[0])         # its notes are the ones above
    return sug
# =========================================================================== v1.6 (D8) — END


def cmd_slice(a: argparse.Namespace) -> int:
    """STL → `pipeline.slice_stl` (the one shared pipeline) → outputs.

    Every input is checked first (name, file, height/scale, bands, output folder); the pipeline's
    ValueError (unreadable / empty mesh, bad scale) and a broken preset table are one `error:` line
    (exit 2, via main); nothing is written unless the slice succeeded and the outputs are planned.
    v0.3: the estimate is printed before slicing; above the confirmation limits the run stops (exit 2)
    unless --yes; --auto-scale; --workers; progress on stderr.  v0.4: a print-time line (ours)."""
    _check_name(a)
    stl_path = Path(a.stl)
    _check_mesh_file(stl_path)
    validate_scale_args(a)
    validate_run_args(a)
    _check_deposit_flags(a)
    workers = _workers_arg(a)
    if not a.name:
        _derived_name(stl_path)
    prof = profile_from_args(a)
    out = _out_target(a)
    best = getattr(a, "orient", "as-loaded") == "best"
    if best and getattr(a, "separate_height", False) and _fit_box(a) is not None:
        raise CliError("--orient best turns the model at one uniform scale; it does not combine with "
                       "--separate-height")
    res, est_extra = _sliced(a, stl_path, prof, workers)
    if best:                                     # v1.6 (D8): only on the flag, never by itself
        res = _orient_best(a, stl_path, prof, workers, res, est_extra)
        _start_options(res.plan, a)
    if a.name:
        res.plan.name = a.name
    else:
        probs = validate_name(res.plan.name)
        if probs:
            raise CliError(f"the command name derived from '{stl_path.name}' is not legal ({'; '.join(probs)}) "
                           "— pass --name")
        print(f"command name {res.plan.name} from file name '{stl_path.name}'"
              + ("" if res.plan.name == stl_path.stem else
                 " (letters/digits/_ only, accents folded, a leading digit gets the M_ prefix; --name to choose)"))
    if res.overhang is not None:
        try:
            print(res.overhang.summary())
        except Exception:
            pass
    for r in res.repairs:
        print(f"mesh repair: {r}", file=sys.stderr)
    line = print_time_line(res)
    if line:
        print(line)
    from .services.plain import strut_drop_lines, strut_drop_time_note    # v1.1 (S2): slow down where one drop is a strut
    tn = strut_drop_time_note(res.plan.flags) if line else None
    if tn:
        print(f"  {tn}")
    for s in strut_drop_lines(res.plan.flags):
        print(s)
    a._estimate = est_extra
    return write_outputs(res.plan, a, out, result=res, inputs=[stl_path])


# --------------------------------------------------------------------------- #
# v0.4: explain — why a layer is flagged (SliceResult.explain_layer)
# --------------------------------------------------------------------------- #
def _layer_list(spec: Optional[list[str]]) -> Optional[list[int]]:
    if not spec:
        return None
    out: list[int] = []
    for part in spec:
        for tok in str(part).replace(";", ",").split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "-" in tok[1:]:
                lo, hi = tok.split("-", 1) if not tok.startswith("-") else (tok, tok)
                try:
                    a0, a1 = int(lo), int(hi)
                except ValueError:
                    raise CliError(f"--k: '{tok}' is not a layer number or range (e.g. 34, 30-36)") from None
                out += list(range(min(a0, a1), max(a0, a1) + 1))
            else:
                try:
                    out.append(int(tok))
                except ValueError:
                    raise CliError(f"--k: '{tok}' is not a layer number (e.g. 34, 30-36)") from None
    return out


def _geom_xy_um(g) -> Optional[list]:
    """Polygon(s) → [[[x, y] µm, …] ring, …] per polygon (exterior first) for --geometry."""
    if g is None or g.is_empty:
        return None
    import shapely
    polys = []
    for q in shapely.get_parts(g):
        if q.geom_type != "Polygon":
            continue
        rings = [q.exterior, *q.interiors]
        polys.append([[[round(x * 1000.0, 3), round(y * 1000.0, 3)] for x, y in r.coords] for r in rings])
    return polys


def explain_dict(ex, geometry: bool = False) -> dict:
    """JSON form of an `explain.LayerExplain` (µm; ∞ → null; polygons only with geometry=True)."""
    import math as _m

    def num(v, nd=3):
        return None if v is None or not _m.isfinite(float(v)) else round(float(v), nd)
    d = {"k": ex.k, "z_um": round(ex.z_mm * 1000.0, 3), "severity": ex.severity, "codes": list(ex.codes),
         "text": ex.text, "other": list(ex.other), "allowed_step_um": num(ex.allowed_step_um, 4),
         "layer_height_um": num(ex.layer_height_um, 4), "overhang_edge_fraction": num(ex.overhang_edge_fraction, 6),
         "spots": [{"xy_um": [round(s.xy_mm[0] * 1000.0, 2), round(s.xy_mm[1] * 1000.0, 2)],
                    "protrusion_um": num(s.protrusion_um), "beyond_allowed_um": num(s.beyond_allowed_um),
                    "slope_deg": num(s.slope_deg, 2), "edge_len_um": num(s.edge_len_um, 2), "area_um2": num(s.area_um2, 2),
                    **({"polygon_um": _geom_xy_um(s.polygon)} if geometry else {})} for s in ex.spots]}
    if geometry:
        d["section_um"] = _geom_xy_um(ex.section)
        d["below_um"] = _geom_xy_um(ex.below)
    return d


def explain_lines(ex) -> list[str]:
    """Human lines for one layer (the `explain` command)."""
    import math as _m
    head = (f"layer {ex.k} (z = {ex.z_mm * 1000:.1f} µm): {ex.severity.upper()}"
            + (f" — {', '.join(ex.codes)}" if ex.codes else ""))
    out = [head, f"  {ex.text}"]
    for i, s in enumerate(ex.spots[:10]):
        prot = "nothing below" if not _m.isfinite(s.protrusion_um) else f"{s.protrusion_um:.2f} µm"
        out.append(f"  spot {i + 1}: at ({s.xy_mm[0] * 1000:.1f}, {s.xy_mm[1] * 1000:.1f}) µm, reaches {prot} "
                   + ("" if not _m.isfinite(s.protrusion_um) else
                      f"(beyond the allowed {ex.allowed_step_um:.2f} µm by {s.beyond_allowed_um:.2f} µm, "
                      f"slope {s.slope_deg:.1f}°) ")
                   + f"along {s.edge_len_um:.1f} µm of outline, {s.area_um2:.1f} µm²")
    if len(ex.spots) > 10:
        out.append(f"  … {len(ex.spots) - 10} more spot(s)")
    out += [f"  {line}" for line in ex.other]
    return out


def _check_multi_stems(name: str, stems: list) -> None:
    """Each multi-material file's stem is the command typed in AutoCAD (`<name>_S<i>`, `<name>_R<i>`): an illegal one
    is refused before slicing, with the reason and a --name that makes every stem legal."""
    from .pipeline import safe_command_name
    for st in stems:
        probs = validate_name(st)
        if probs:
            longest = max(len(x) - len(name) for x in stems)
            legal = safe_command_name(name)[: max(1, 48 - longest)]
            raise CliError("output name " + "; ".join(probs) + f" — each file's name is the command typed in "
                           f"AutoCAD; try --name {legal}")


def _multi_value_args(p: argparse.ArgumentParser) -> None:
    """`multi --crit / --arc-diameter / --layer`: the names and meaning of `slice`'s, each one every ink's value; a
    value not given is each ink's own preset value (as before).  SUPPRESS: not given, the recorded arguments are as
    before."""
    g = p.add_argument_group("process values (every ink; omitted values come from each ink's preset)")
    g.add_argument("--arc-diameter", "--droplet", dest="droplet", type=float, metavar="UM", default=argparse.SUPPRESS,
                   help="arc diameter µm of every ink: the circle the toolpath draws for one drop, an Arc of half this "
                        "radius (USER value; --droplet is its old name)")
    g.add_argument("--layer", "--dz", dest="layer", type=float, default=argparse.SUPPRESS,
                   help="layer height µm of every ink — USER ESTIMATE, always labelled [ASSUMED]; --dz is an alias")
    g.add_argument("--crit", type=float, default=argparse.SUPPRESS,
                   help="critical angle of every ink from the substrate, deg (90 = vertical; USER value)")


def _multi_slice_args(p: argparse.ArgumentParser) -> None:
    """`multi --passes / --order / --growth / --edge / --alternate-starts / --lead-in`, as `slice` takes them, for
    every file: the app's multi-material sheet slices with the window's settings, and its command line names them.
    SUPPRESS: not given, the defaults and the recorded arguments are as before."""
    p.add_argument("--passes", type=int, default=argparse.SUPPRESS, help="override repeat passes (as `slice`)")
    p.add_argument("--order", choices=("nearest", "chain", "rows"), default=argparse.SUPPRESS,
                   help="print order within a layer, as `slice --order` (default nearest)")
    _start_args(p)
    p.add_argument("--growth", choices=("auto", "match", "off"), default=argparse.SUPPRESS,
                   help="extra or fewer passes for features that build less or more per pass, as `slice --growth` "
                        "(default auto)")
    p.add_argument("--edge", choices=("auto", "inset", "contour"), default=argparse.SUPPRESS,
                   help="where a fill section's outline bead sits, as `slice --edge` (default auto)")


def _multi_values(a: argparse.Namespace) -> dict:
    """The values `multi` was given for every ink ({} when none): checked as `slice` checks them."""
    from . import multimat as MM
    typed = dict(critical_angle_deg=getattr(a, "crit", None), arc_diameter_um=getattr(a, "droplet", None),
                 layer_height_um=getattr(a, "layer", None))
    for k, v in typed.items():
        if v is not None and k != "critical_angle_deg" and v <= 0:
            raise CliError(f"{'arc diameter (arc_diameter_um)' if k == 'arc_diameter_um' else k} must be > 0 "
                           f"(got {v:g})")
    crit = typed["critical_angle_deg"]
    if crit is not None and not 0 < crit <= 90:
        raise CliError(f"--crit must be in (0, 90] degrees from the substrate (got {crit:g})")
    try:
        return MM.user_values(typed)
    except MM.SegmentError as e:
        raise CliError(str(e)) from e


def cmd_multi(a: argparse.Namespace) -> int:
    """AJ-MM1 (method 2): one solid model printed as segments of different inks by height
    (`ajslice.multimat`).  AJ-MM2 (method 1): by body — `--list-bodies`, or `--bodies` / `--default` / `--move`
    (`ajslice.multimat_bodies`).  Every input is checked first; nothing is written unless every part sliced.
    `--crit` / `--arc-diameter` / `--layer` (1.9): every ink's value, as `slice` takes them; not given, each ink's
    preset value (the files as before)."""
    from . import multimat as MM
    from .io.stl import load_mesh
    _check_name(a)
    values = _multi_values(a)
    if getattr(a, "passes", None) is not None and a.passes < 1:
        raise CliError(f"--passes must be ≥ 1 (got {a.passes})")
    stl_path = Path(a.stl)
    _check_mesh_file(stl_path)
    _positive("--height", a.height)
    _positive("--scale", a.scale)
    if a.height is not None and a.scale is not None:
        raise CliError("give --height or --scale, not both")
    workers = _workers_arg(a)
    name = a.name or _derived_name(stl_path)
    by_body = bool(a.list_bodies or a.bodies is not None or a.default or a.move)
    if by_body == bool(a.segments):
        raise CliError("give --segments (by height) or --bodies / --default / --move / --list-bodies (by body), "
                       "one of the two")
    if by_body:
        # AJ-MM2 (method 1, by body): the bodies' table and picture, or one .lsp per ink run in order
        from . import multimat_bodies as MB
        out = _out_target(a)
        target = None if a.height is None else a.height / 1000.0
        loaded = MB.load_bodies(stl_path, target_height_mm=target, scale=a.scale, center_xy=not a.no_center)
        bodies = loaded[1]
        table = MB.bodies_table(bodies)
        if a.list_bodies:
            out.mkdir(parents=True, exist_ok=True)
            md = out / f"{name}_bodies.md"
            empty = [b.number for b in bodies if MB.is_empty(b)]
            empty_line = (MB.empty_shells_line(empty) + ".\n") if empty else ""
            md.write_text(f"# {name} — bodies of {stl_path.name}\n\n" + (f"**{a.demo_note}**\n\n" if a.demo_note else "")
                          + f"{loaded[0][1]}\n\n" + table + "\n"
                          + (MB.ORDER_TEXT if empty else "Numbered by the centre of each body (z, then y, then x)")
                          + "; sizes and volumes (ours) from the mesh.\n" + empty_line, encoding="utf-8")
            png = MB.bodies_picture(bodies, out / f"{name}_bodies.png", title=f"{stl_path.name}: {len(bodies)} bodies"
                                    + (f" — {a.demo_note}" if a.demo_note else ""))
            js = out / f"{name}_bodies.json"
            js.write_text(json.dumps({"source": stl_path.name, "scale_note": loaded[0][1],
                                      "bodies": [b.as_dict() for b in bodies]}, indent=2, ensure_ascii=False),
                          encoding="utf-8")
            print(table, end="")
            if empty_line:
                print(empty_line, end="")
            files = [md, png, js]
            files.append(write_provenance(out, f"{name}_bodies", a, [stl_path], files))
            print(f"{name}: {len(bodies)} bodies, {len(files)} file(s) in {out}{os.sep}")
            return 0
        try:
            o = MB.plan_by_body(stl_path, a.bodies, a.default, a.move or (), name=name, settings=_slice_settings(a),
                                workers=workers, progress=_StderrProgress(), loaded=loaded, values=values or None)
        except (MB.BodyError, MM.SegmentError) as e:
            raise CliError(str(e)) from e
        _check_multi_stems(name, [r.name for r in o.runs_res])
        for n in o.notes:
            print(n)
        if getattr(a, "reference_set", False):   # one reference set per run file, after the checks
            from . import refset
            refset.attach_print([rr.plan for rr in o.runs_res], [f"{rr.name}.lsp" for rr in o.runs_res],
                                f"{name}_reference.csv")
        for rr in o.runs_res:                       # the print order's start switches (off: as before)
            _start_options(rr.plan, a)
        files = o.write(out, demo_note=a.demo_note or "")
        files.append(write_provenance(out, f"{name}_multimat", a, [stl_path], files))
        for rr in o.runs_res:
            f_, w_ = MM._flag_counts(rr.own)
            print(f"{rr.name}: run {rr.run.index} {rr.run.ink}, "
                  + ", ".join(f"body {b} layers {k0 + 1}-{k1}" for b, k0, k1 in rr.run.blocks)
                  + f", {rr.run.z_lo_um:.4g}–{rr.run.z_hi_um:.4g} µm, file layers {rr.k_first}-"
                  f"{rr.k_first + rr.plan.n_layers - 1} (ours) | FAIL {f_} WARN {w_}"
                  + (f" ({len(rr.replaced)} replaced by the joint checks)" if rr.replaced else ""))
        sc = o.sched
        print(f"one run per ink: {sc['runs']} run(s), ink changes {sc['ink_changes']}")
        print(f"{name}: {len(o.runs_res)} run file(s), {len(files)} file(s) in {out}{os.sep} | FAIL {o.fails} (ours)")
        return 1 if o.fails else 0
    try:
        specs = MM.parse_segments(a.segments)
        profiles = [MM.resolve_profile(s.profile_ref, values) for s in specs]
    except MM.SegmentError as e:
        raise CliError(f"--segments: {e}") from e
    for s, (prof, _e) in zip(specs, profiles):
        for line in preset_notices(prof, "multi"):
            print(f"{s.profile_ref}: {line}", file=sys.stderr)
    out = _out_target(a)
    target = None if a.height is None else a.height / 1000.0
    prepared = MM.prepared_model(load_mesh(stl_path), target_height_mm=target, scale=a.scale,
                                 center_xy=not a.no_center)
    height_um = float(prepared[0].extents[2]) * 1000.0
    try:
        segs, notes = MM.plan_segments(specs, height_um, profiles)
    except MM.SegmentError as e:
        raise CliError(f"--segments: {e}") from e
    _check_multi_stems(name, [f"{name}_{s.label}" for s in segs])
    n_all = sum(s.n_layers for s in segs)
    if n_all > LAYER_CONFIRM and not a.yes:
        raise CliError(f"{n_all:,} layers > {LAYER_CONFIRM:,} (the confirmation limit); nothing was sliced or "
                       "written — pass --yes to slice anyway, or scale down (--height / --scale)")
    for s in segs:
        print(f"{s.label} {s.spec.profile_ref}: {s.n_layers} layers × {s.layer_height_um:g} µm, "
              f"{s.z_start_um:g}–{s.z_end_um:g} µm (ours)")
    for n in notes:
        print(n)
    results = MM.slice_segments(stl_path, segs, name=name, target_height_mm=target, scale=a.scale,
                                center_xy=not a.no_center, settings=_slice_settings(a), workers=workers,
                                progress=_StderrProgress(), prepared=prepared)
    itfs = MM.check_interfaces(results)
    if getattr(a, "reference_set", False):       # one reference set per segment file, after the checks
        from . import refset
        refset.attach_print([r.plan for r in results], [f"{r.name}.lsp" for r in results], f"{name}_reference.csv")
    for r in results:                                # the print order's start switches (off: as before)
        _start_options(r.plan, a)
    files = MM.write_outputs(out, name, stl_path.name, results, itfs, notes, height_um,
                             demo_note=a.demo_note or "")
    files.append(write_provenance(out, f"{name}_multimat", a, [stl_path], files))
    fails = 0
    for r in results:
        f_, w_ = MM._flag_counts(r.plan.flags)
        fails += f_
        print(f"{r.name}: {r.segment.spec.profile_ref}, {r.plan.n_layers} layers, predicted features "
              f"{r.plan.predicted_features()} | FAIL {f_} WARN {w_}")
    for i in itfs:
        fails += sum(1 for f in i.findings if f.severity.value == "fail")
        print(f"interface {i.lower}→{i.upper} at {i.z_um:g} µm: {i.worst.upper()} | nothing under "
              f"{i.unsupported_area_um2:.0f} µm² of {i.upper_area_um2:.0f} µm² (ours)")
    print(f"{name}: {len(results)} segment file(s), {len(files)} file(s) in {out}{os.sep}")
    return 1 if fails else 0



def cmd_explain(a: argparse.Namespace) -> int:
    """Slice (the one pipeline, same flags and confirmation as `slice`; nothing written) and explain layers:
    --k K (repeatable; lists and ranges like 30-36), else the first layer of every failure range (≤ --max).
    The layer index is --k, not --layer: --layer is the layer HEIGHT in every command (the brief's
    `explain --layer K` would have made `--layer 2` mean two different things)."""
    stl_path = Path(a.stl)
    _check_mesh_file(stl_path)
    validate_scale_args(a)
    workers = _workers_arg(a)
    want = _layer_list(a.k)
    if a.max < 1:
        raise CliError(f"--max must be ≥ 1 (got {a.max})")
    prof = profile_from_args(a)
    a.name = a.name if getattr(a, "name", None) else None
    res, _ = _sliced(a, stl_path, prof, workers)
    n = res.plan.n_layers
    if want is None:
        want = [r.k0 for r in res.failure_ranges("warn")][: a.max]
        if not want:
            print(f"explain: {stl_path.name} | {n:,} layers, none flagged (WARN / FAIL) — pass --k K to "
                  "explain a layer anyway")
    bad = [k for k in want if not 0 <= k < n]
    if bad:
        raise CliError(f"--k {bad[0]} is not a layer of this slice (0–{n - 1})")
    exs = [res.explain_layer(k) for k in want]
    for ex in exs:
        for line in explain_lines(ex):
            print(line)
    if a.json:
        print(json.dumps({"stl": stl_path.name, "layers": n, "scale_note": res.scale_note,
                          "layer_status_counts": res.layer_status_counts(),
                          "explain": [explain_dict(ex, geometry=a.geometry) for ex in exs]},
                         indent=2, ensure_ascii=False))
    c = res.layer_status_counts()
    print(f"explain: {stl_path.name} | {n:,} layers: {c['fail']} fail, {c['warn']} warn, {c['ok'] + c['info']} ok | "
          f"explained {len(exs)} layer(s)")
    return 0


def cmd_review(a: argparse.Namespace) -> int:
    """v1.6: slice (the one pipeline, same flags and confirmation as `slice`; nothing written) and print the
    review counters as one line: layers F / W / ok, drops off the material, columns that start wider than the one
    below, deposit ÷ design area (`ajslice.review`). --juts adds the one-layer juts of 1–3 steps; --json the
    numbers."""
    from .review import review, review_line
    stl_path = Path(a.stl)
    _check_mesh_file(stl_path)
    validate_scale_args(a)
    workers = _workers_arg(a)
    prof = profile_from_args(a)
    a.name = a.name if getattr(a, "name", None) else None
    from .slicepair import without_print_time
    with without_print_time():                         # the review shows no print time; its notes never read one
        res, _ = _sliced(a, stl_path, prof, workers)
    r = review(res, juts=bool(a.juts))
    if a.json:
        print(json.dumps({"stl": stl_path.name, **r}, indent=2, ensure_ascii=False))
    print(review_line(stl_path.name, r))
    return 0


def _workers_arg(a: argparse.Namespace) -> Optional[int]:
    w = getattr(a, "workers", None)
    if w is not None and w < 1:
        raise CliError(f"--workers must be ≥ 1 (got {w})")
    return w


def cmd_estimate(a: argparse.Namespace) -> int:
    """The estimate and the scale suggestion, without slicing (nothing is written)."""
    stl_path = Path(a.stl)
    _check_mesh_file(stl_path)
    validate_scale_args(a)
    workers = _workers_arg(a)
    if not 0.0 < a.survive <= 1.0:
        raise CliError(f"--survive must be in (0, 1] (got {a.survive:g})")
    prof = profile_from_args(a)
    from .io.stl import load_mesh
    from .pipeline import estimate_slice, suggest_scale
    mesh = load_mesh(stl_path)
    target = None if a.height is None else a.height / 1000.0
    ext = [float(v) for v in mesh.extents]
    print(f"estimate: {stl_path.name} | {len(mesh.faces):,} faces, extents {ext[0]:.4g} x {ext[1]:.4g} x "
          f"{ext[2]:.4g} (file units = mm), watertight {bool(mesh.is_watertight)} | nozzle {prof.nozzle_um}, "
          f"arc diameter {prof.arc_diameter_um:g} µm, bead width {_bead_text(prof)}, "
          f"min trace {prof.min_trace_um:g} µm, "
          f"layer {prof.layer_height_um:g} µm [ASSUMED]")
    scale, z_scale, fit_d = _fit(a, mesh, prof, out=sys.stdout)
    scale = a.scale if fit_d is None else scale
    thin = getattr(a, "thin", "widen")
    est = estimate_slice(mesh, prof, target_height_mm=target, scale=scale, workers=workers, z_scale=z_scale, thin=thin)
    label = ("size-to-fit" if fit_d is not None else
             "as given" if (target is not None or a.scale is not None) else "as loaded (no scaling)")
    for line in estimate_lines(est, f"estimate {label}"):
        print(line)
    sug = suggest_scale(mesh, prof, survive_fraction=a.survive)
    for line in suggestion_lines(sug):
        print(line)
    est_s = None
    if sug.scale is not None and (abs(sug.scale - est.scale) > 1e-9 * max(1.0, sug.scale)):
        est_s = estimate_slice(mesh, prof, scale=sug.scale, workers=workers)
        for line in estimate_lines(est_s, "estimate at the suggested scale"):
            print(line)
    from .pipeline import estimate_print_time
    pt0 = estimate_print_time(mesh, prof, target_height_mm=target, scale=scale, z_scale=z_scale, thin=thin)
    pts = None if sug.scale is None else estimate_print_time(mesh, prof, scale=sug.scale)
    for line in print_time_lines(pt0, pts, label):
        print(line)
    osug = _estimate_orient(a, mesh, prof, est, workers, z_scale)          # v1.6 (D8): the one line
    if a.json:
        same = sug.scale is not None and est_s is None          # the suggestion IS the size estimated above
        d = {"estimate": asdict(est), "suggestion": {k: v for k, v in asdict(sug).items() if k != "report"},
             "estimate_at_suggested_scale": asdict(est_s) if est_s is not None else (asdict(est) if same else None),
             "print_time": {"basis": "deposited path length / scan speed, estimated from sampled layers; shutter "
                                     "cycles ignored [ASSUMED] (ours)",
                            "as_given" if (target is not None or a.scale is not None or fit_d is not None)
                            else "as_loaded": pt0.as_dict(),
                            "at_suggestion": None if pts is None else pts.as_dict()}}
        if sug.report is not None:
            d["suggestion"]["report"] = sug.report.as_dict()
        if fit_d is not None:
            d["fit"] = fit_d
        d["orient"] = None if osug is None else osug.as_dict()
        print(json.dumps(d, indent=2, default=str, ensure_ascii=False))
    nxt = (f"slice {stl_path} --scale {sug.scale!r} …" if sug.scale is not None else f"slice {stl_path} --height …")
    print(f"estimate: {est.n_layers:,} layers{' — needs confirmation (--yes)' if est.needs_confirmation else ''} | "
          f"next: python3 -m ajslice.cli {nxt} | predicted features n/a")
    return 0


def cmd_min_scale(a: argparse.Namespace) -> int:
    """Smallest uniform scale at which ≥ --survive of the contour area survives the min trace."""
    try:
        from .slicer.scale import min_printable_scale
    except ImportError as e:
        raise CliError(f"min-scale: ajslice.slicer.scale is not available in this build ({e})") from e
    stl_path = Path(a.stl)
    _check_mesh_file(stl_path)
    if not 0.0 < a.survive <= 1.0:
        raise CliError(f"--survive must be in (0, 1] (got {a.survive:g})")
    prof = profile_from_args(a)
    from .io.stl import load_mesh, repair_if_needed
    mesh, repairs = repair_if_needed(load_mesh(stl_path))
    for r in repairs:
        print(f"mesh repair: {r}", file=sys.stderr)
    rep = min_printable_scale(mesh, prof, survive_fraction=a.survive)
    print(f"min-scale: {stl_path.name} | nozzle {prof.nozzle_um}, arc diameter {prof.arc_diameter_um:g} µm, "
          f"min trace {prof.min_trace_um:g} µm, layer {prof.layer_height_um:g} µm [ASSUMED] | "
          f"target ≥ {rep.survive_fraction:.0%} of contour area survives "
          "(scale is relative to the mesh as loaded — same meaning as slice --scale)")
    if rep.curve:
        print("  scale        surviving contour area")
        for s, frac in rep.curve:
            print(f"  {s:<12.6g} {frac:7.1%}")
    for n in rep.notes:
        print(f"  note: {n}")
    if rep.scale is None:
        print(f"min-scale: no scale in the probed range reaches {rep.survive_fraction:.0%} | predicted features n/a")
        return 1
    h = "" if rep.height_mm is None else f" → height {rep.height_mm * 1000.0:g} µm"
    print(f"min-scale: scale {rep.scale:.6g}{h} | next: python3 -m ajslice.cli slice {stl_path} "
          f"--scale {rep.scale:.6g} … | predicted features n/a")
    return 0


def cmd_prg_check(a: argparse.Namespace) -> int:
    """Acceptance test after VMTools: PRG features == the .lsp header's predicted count
    (+1 with --cal-box-kept)."""
    from collections import Counter

    from .io.prg import compare_prediction, expected_features, parse_prg
    if a.cal_box_kept and a.expect is None:
        raise CliError("--cal-box-kept adjusts --expect; give --expect N (the header's predicted count)")
    prg = Path(a.prg)
    if not prg.is_file():
        raise FileNotFoundError(f"no such .prg: {prg}")
    write = bool(a.out and a.name)
    if write:
        _check_name(a)
        check_out_dir(Path(a.out), a.overwrite)
    st = parse_prg(prg)
    print(st.summary())
    if st.header.get("Pitch") is not None:
        print(f"  header: Pitch {st.header.get('Pitch')} | Length {st.header.get('Length')} | "
              f"source {st.header.get('Source File', '?')}")
    if st.pillars:
        print(f"  pillars: {st.n_pillars} single-centre, arcs/pillar {dict(Counter(st.pillars.values()))}")
    print(f"  arcs per feature: {dict(st.arcs_per_feature.most_common(5))} | "
          f"sweep angles: {dict(st.angles_rad.most_common(4))}")
    for pr in st.problems:
        print(f"  PROBLEM: {pr}")
    if write:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        jp = out / f"{a.name}_prgstats.json"
        jp.write_text(json.dumps(st.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        write_provenance(out, a.name, a, [prg], [jp])
        print(f"  wrote {jp}")
    rc = 0
    expect = None
    if a.expect is not None:
        expect = expected_features(a.expect, a.cal_box_kept)
        verdict = compare_prediction(a.expect, st, cal_box_kept=a.cal_box_kept)
        print("  " + verdict)
        rc = 0 if verdict.startswith("OK") else 1
    print(f"{prg.name}: features {st.n_features} | predicted features "
          + ("n/a" if expect is None else f"{a.expect}" + (f" + 1 CALIB_BOX = {expect}" if a.cal_box_kept else "")))
    return rc


# --------------------------------------------------------------------------- #
# v1.0 (core 2D): gen pad --pitch, gen wavy --trim, coverage
# --------------------------------------------------------------------------- #
def _pad_pitch_arg(a: argparse.Namespace):
    """--pitch: auto (dense, default) | group (100 µm) | a positive number of µm per turn → pad_2d's `pitch`."""
    v = str(getattr(a, "pitch", "auto") or "auto").strip().lower()
    if v in ("auto", "group"):
        return v
    try:
        um = float(v)
    except ValueError:
        raise CliError(f"--pitch: auto, group or µm per turn (got {a.pitch!r})") from None
    _positive("--pitch", um)
    return um / 1000.0


def _print_pad_pitch(plan: BuildPlan) -> None:
    from .generators import pitch_text
    info = getattr(plan, "pad_pitch_info", None)
    if info:
        print(f"pad: {pitch_text(info)}")


def _gen_layers(a: argparse.Namespace, default: int) -> int:
    """v1.1 A5: `gen pad / wavy --layers N` is `--passes N` (the layer count); both given → they must agree."""
    lay, pas = getattr(a, "layers", None), getattr(a, "passes", None)
    if lay is not None and lay < 1:
        raise CliError(f"--layers must be ≥ 1 (got {lay})")
    if lay is not None and pas is not None and lay != pas:
        raise CliError(f"--layers {lay} and --passes {pas} are the same setting (the layer count) — give one")
    return int(lay if lay is not None else pas if pas is not None else default)


def _print_layers(plan: BuildPlan) -> None:
    """v1.1 A5: the layer count, the height it makes and the per-layer rotation (the header says the same)."""
    n = int(getattr(plan, "layer_count", 0) or 0)
    if n < 1:
        return
    h = float(plan.profile.layer_height_um)
    line = next((ln for ln in plan.extra_header if ln.startswith("layers:")), f"layers: {n}")
    print(f"{line} — ≈ {n * h:g} µm tall at {h:g} µm per layer [ASSUMED]")


def coverage_lines(plan: BuildPlan, ks: Optional[list] = None) -> list[str]:
    """Human lines for `ajslice coverage`: one per layer looked at, then the FILL_GAP findings."""
    from .preview.coverage import COVERAGE_BASIS, coverage_summary, is_dense, layer_coverage
    out = []
    if ks:
        for k in ks:
            c = layer_coverage(plan, k)
            out.append(f"layer {k}: coverage {c.coverage:.1%}, largest gap {c.largest_gap_um:.0f} µm, gap area "
                       f"{c.gap_area_um2:,.0f} µm², spill {c.spill.area * 1e6:,.0f} µm²"
                       + (" — dense" if is_dense(c) else ""))
        return out + [f"  basis: {COVERAGE_BASIS}"]
    s = coverage_summary(plan)
    if not s["layers_checked"]:
        return ["coverage: no filled layer (no fill path and no design area) — pass --k K to look at a layer anyway"]
    out.append(f"coverage: {s['layers_checked']} of {s['filled_layers']} filled layer(s) checked"
               + (" (evenly sampled)" if s["sampled"] else "") + f"; mean {s['mean_coverage']:.1%}, worst "
               f"{s['min_coverage']:.1%} at layer {s['worst_layer']}, largest gap {s['largest_gap_um']:.0f} µm")
    if s["fill_gap"]:
        ks_ = ", ".join(str(f["k"]) for f in s["fill_gap"][:12]) + (" …" if len(s["fill_gap"]) > 12 else "")
        out.append(f"FILL_GAP (coverage finding, not a flag): filled sections keep gaps on layer(s) {ks_}")
    else:
        out.append("FILL_GAP: none — every filled section checked is covered (gaps below (L/4)² ignored)")
    return out + [f"  basis: {s['basis']}"]


def cmd_coverage(a: argparse.Namespace) -> int:
    """v1.0: slice (as `explain`: the one pipeline, nothing written but the optional PNG) and report what the layers
    DEPOSIT against their sections (preview.coverage): coverage %, the largest gap, FILL_GAP findings."""
    from .preview.coverage import coverage_png, coverage_summary
    stl_path = Path(a.stl)
    _check_mesh_file(stl_path)
    validate_scale_args(a)
    workers = _workers_arg(a)
    want = _layer_list(a.k)
    prof = profile_from_args(a)
    a.name = a.name if getattr(a, "name", None) else None
    if a.png and Path(a.png).exists() and not a.overwrite:
        raise CliError(f"{a.png} exists (add --overwrite)")
    res, _ = _sliced(a, stl_path, prof, workers)
    n = res.plan.n_layers
    bad = [k for k in (want or []) if not 0 <= k < n]
    if bad:
        raise CliError(f"--k {bad[0]} is not a layer of this slice (0–{n - 1})")
    for line in coverage_lines(res.plan, want):
        print(line)
    if a.json:
        print(json.dumps({"stl": stl_path.name, "layers": n, "coverage": coverage_summary(res.plan, want)},
                         indent=2, ensure_ascii=False))
    if a.png:
        s = coverage_summary(res.plan, want)
        k = (want[0] if want else s.get("worst_layer"))
        if k is None:
            raise CliError("--png: no filled layer to draw — pass --k K")
        Path(a.png).write_bytes(coverage_png(res.plan, int(k)))
        print(f"coverage picture: {a.png} (layer {k})")
    return 0


def _coverage_parser(sub) -> None:
    p = sub.add_parser("coverage", help="slice (nothing written) and show what each filled layer deposits vs its "
                                        "section: coverage %%, largest gap, FILL_GAP (v1.0)")
    p.add_argument("stl")
    p.add_argument("--k", "--at", dest="k", action="append", default=None, metavar="K",
                   help="layer index(es): K, a list 3,8,12 or a range 30-36 (repeatable); default: the filled layers "
                        "(evenly sampled, at most 24)")
    p.add_argument("--json", action="store_true", help="also print the coverage block as JSON (µm)")
    p.add_argument("--png", metavar="FILE", help="write a picture of one layer (--k, else the worst one)")
    p.add_argument("--overwrite", action="store_true", help="replace an existing --png file")
    p.add_argument("--height", type=float, help="scale model to this height µm")
    p.add_argument("--scale", type=float, help="uniform scale factor (alternative to --height)")
    p.add_argument("--z0", type=float, default=None, help="first slice height µm (default: mesh base)")
    p.add_argument("--fill", default="auto", choices=("auto", "raster", "spiral", "none"))
    p.add_argument("--no-center", action="store_true", dest="no_center")
    p.add_argument("--passes", type=int, help="override repeat passes")
    p.add_argument("--yes", action="store_true", help="slice even above the confirmation limits")
    p.add_argument("--auto-scale", action="store_true", dest="auto_scale",
                   help="no --height/--scale: use the suggested scale")
    p.add_argument("--name", help="command name (only labels the slice)")
    _v03_args(p)
    _fit_args(p)
    _profile_args(p)
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_coverage)


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #
def _fit_args(p: argparse.ArgumentParser) -> None:
    """v0.6 size-to-fit + thin features."""
    g = p.add_argument_group("size-to-fit (v0.6) — the largest scale at which the model fits every limit given; "
                             "replaces --height / --scale")
    g.add_argument("--max-height", type=float, dest="max_height", metavar="UM", help="no taller than this (µm)")
    g.add_argument("--max-width", type=float, dest="max_width", metavar="UM", help="no wider (X) than this (µm)")
    g.add_argument("--max-depth", type=float, dest="max_depth", metavar="UM", help="no deeper (Y) than this (µm)")
    g.add_argument("--separate-height", action="store_true", dest="separate_height",
                   help="flat parts: X / Y fit the width / depth limits with one factor, Z gets its own (exactly "
                        "--max-height when given) — default: one uniform factor")
    p.add_argument("--thin", choices=("widen", "drop"), default="widen",
                   help="features thinner than the min trace: widen = print each as ONE trace along its centreline, "
                        "keeping the pattern, and check the gaps it narrows (default, v0.6); drop = leave them out "
                        "(v0.1–v0.5)")
    _v07_args(p)


def _start_args(p) -> None:
    """--alternate-starts / --lead-in, next to --order (`lisp.order`; both off by default)."""
    # default=SUPPRESS: off, the namespace (and the provenance file's "args") holds neither key, as before
    p.add_argument("--alternate-starts", action="store_true", dest="alternate_starts", default=argparse.SUPPRESS,
                   help="alternate starts (off by default) [VERIFY by a print]: on every second layer each open path "
                        "is printed from its other end and each closed path from the vertex half its length round, so "
                        "the start and stop of a stroke do not build up at the same ends; the same paths and "
                        "features; copy passes are then drawn out one after another")
    from .lisp.order import LEAD_IN_DEPOSITS
    p.add_argument("--lead-in", action="store_true", dest="lead_in", default=argparse.SUPPRESS,
                   help=f"lead-in on closed paths (off by default) [VERIFY by a print]: each closed path starts "
                        f"{LEAD_IN_DEPOSITS:g} deposit sizes before its seam, on its own path, so the shutter opens "
                        "away from where it closes; that stretch prints twice; open paths have none")


def _start_options(plan: BuildPlan, a: argparse.Namespace) -> None:
    """--alternate-starts / --lead-in onto the plan; off, the plan keeps its defaults and nothing changes."""
    if getattr(a, "alternate_starts", False):
        plan.alternate_starts = True
    if getattr(a, "lead_in", False):
        plan.lead_in = True


def _v07_args(p: argparse.ArgumentParser) -> None:
    """v0.7 (the NMC coupon, 2026-10-28; builds ordered for build speed)."""
    p.add_argument("--order", choices=("nearest", "chain", "rows"), default="nearest",
                   help="print order within a layer: nearest = nearest feature next from the same corner every layer "
                        "(default); chain = each layer starts where the last ended (least travel; the last feature of "
                        "a layer is printed again first); rows = v0.1–v0.6 (pillars boustrophedon, then paths)")
    _start_args(p)
    p.add_argument("--growth", choices=("auto", "match", "off"), default="auto",
                   help="walls / fills / pillars that build less (or more) per pass than the layer height get extra "
                        "(or fewer) passes: auto = when the preset has measured rates (300-NMC; default), match = "
                        "always, off = one pass per layer (v0.6)")
    # v0.8: fill outlines follow the design
    p.add_argument("--edge", choices=("auto", "inset", "contour"), default="auto",
                   help="where a fill section's outline bead sits: auto = inset, the bead's outer edge on the design "
                        "contour (default; since 1.6, D2, every body); inset = the same; contour = the bead centred on "
                        "the contour (full coverage: the print one line wider)")


def _v03_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--workers", type=int, default=None,
                   help="worker processes for the long per-layer stages (default min(4, CPUs − 1); 1 = serial; "
                        "same result either way)")
    p.add_argument("--keep-fillets", action="store_true", dest="keep_fillets",
                   help="print 3D edge fillets / chamfers as designed (default since v0.4.2: square them off to a "
                        "sharp edge; 2D fillets of vertical edges are never changed)")


# --------------------------------------------------------------------------- #
# v1.0 (abstraction): gen joint-coupon
# --------------------------------------------------------------------------- #
def cmd_gen_joint_coupon(a: argparse.Namespace) -> int:
    """v1.0: the joint coupon (.lsp) + its measurement sheet (CSV) + its feature map (PNG); preset 300-LFP unless
    --nozzle is given."""
    from .joint_coupon import DEFAULT_ANGLES, DEFAULT_GAPS_UM, DEFAULT_STRUTS, joint_coupon, joint_map_png, \
        joint_sheet_csv
    if getattr(a, "fit", None):
        return _joint_fit(a)
    _check_name(a)
    validate_run_args(a)
    angles = _floats(a.angles, "--angles") or list(DEFAULT_ANGLES)
    gaps = _floats(a.gaps, "--gaps") or list(DEFAULT_GAPS_UM)
    struts = _int_list(a.struts, "--struts") or list(DEFAULT_STRUTS)
    if any(not 0 < x <= 90 for x in angles):
        raise CliError("--angles: degrees from the substrate in (0, 90]")
    if any(g <= 0 for g in gaps):
        raise CliError("--gaps: positive µm values")
    if a.tongue_layers is not None and a.tongue_layers < 1:
        raise CliError(f"--tongue-layers must be ≥ 1 (got {a.tongue_layers})")
    if a.nozzle is None and "300-LFP" in NOZZLE_PRESETS:
        a.nozzle = "300-LFP"                     # the joint coupon's default preset (docs/PLAN_v1.0.md §2)
    prof = profile_from_args(a)
    out = _out_target(a)
    pin_kw = {}                                        # v1.3 (H2): the pin-hinge row
    if getattr(a, "pin_gaps", None) is not None:
        if str(a.pin_gaps).strip().lower() in ("none", "off", "0", ""):
            pin_kw["pin_gaps_um"] = ()
        else:
            pg = _floats(a.pin_gaps, "--pin-gaps")
            if any(g <= 0 for g in pg):
                raise CliError("--pin-gaps: positive µm values (or none)")
            pin_kw["pin_gaps_um"] = pg
    if getattr(a, "pin_layers", None) is not None:
        if a.pin_layers < 1:
            raise CliError(f"--pin-layers must be ≥ 1 (got {a.pin_layers})")
        pin_kw["pin_layers"] = a.pin_layers
    plan, feats = joint_coupon(prof, angles_deg=angles, gaps_um=gaps, struts=struts, name=a.name or "Joint_Coupon",
                               layout=a.layout, tongue_layers=a.tongue_layers or 10,
                               order=getattr(a, "order", None), **pin_kw)          # the time counted in the print order
    if getattr(a, "order", None):
        plan.order = a.order
    _start_options(plan, a)
    run_all_checks(plan)
    extras = {f"{plan.name}_joint_measurements.csv": joint_sheet_csv(feats),
              f"{plan.name}_joint_map.png": joint_map_png(plan, feats)}
    rc = write_outputs(plan, a, out, extras=extras)
    n_j = sum(1 for f in feats if f.group == "joint")
    n_c = sum(1 for f in feats if f.group == "control")
    n_p = sum(1 for f in feats if f.group == "pin")
    print(f"joint coupon ({a.layout}): {n_j} chevron joints + {n_c} control gaps"
          + (f" + {n_p} pins in rings" if n_p else "") + f" — print it with your ink, fill "
          f"{plan.name}_joint_measurements.csv (gap open / arch stood / released"
          + (" / turns" if n_p else "") + f"); {plan.scale_note}")
    return rc


def _joint_fit(a: argparse.Namespace) -> int:
    """v1.0: `gen joint-coupon --fit SHEET` — the filled joint measurement sheet → the fitted joint gap and
    arch span (+ --out preset table JSON), as `calibrate-fit` does for the calibration coupon."""
    from .joint_coupon import fit_joint_report, joint_preset_table
    src = Path(a.fit)
    if not src.is_file():
        raise CliError(f"{src}: no such file")
    try:
        vals, notes = fit_joint_report(src.read_text(encoding="utf-8"))
    except (KeyError, ValueError) as e:
        raise CliError(f"{src}: not a joint measurement sheet ({e})") from e
    for k, label in (("joint_min_gap_um", "joint gap (smallest open)"), ("joint_max_span_um", "arch span (widest standing)"),
                     ("joint_fit_um", "pin fit (smallest that turns)")):          # v1.3 (H2)
        v = vals.get(k)
        print(f"{label}: {v:g} µm (measured)" if v is not None else f"{label}: not found on the sheet")
    for n in notes:
        print(f"  {n}")
    if a.out:
        outp = Path(a.out)
        if outp.suffix.lower() != ".json":
            raise CliError(f"--out with --fit: the preset table JSON to write (got {outp})")
        if outp.exists() and not a.overwrite:
            raise CliError(f"{outp} exists (add --overwrite)")
        base = a.base if a.base is not None else (getattr(a, "nozzle", None) or "300-LFP")
        try:
            table = joint_preset_table(vals, base, preset_id=a.id, ink=a.ink or "")
        except KeyError as e:
            raise CliError(str(e)) from e
        from .model import saved_preset_table                 # 1.9: readable by 1.8.3 too
        outp.write_bytes(json.dumps(saved_preset_table(table), indent=1, ensure_ascii=False).encode("utf-8"))
        e = table["presets"][a.id]
        print(f"wrote {outp}: preset {a.id!r} (from {base}) — joint gap {e.get('joint_min_gap_um', '—')} µm, arch span "
              f"{e.get('joint_max_span_um', '—')} µm, pin fit {e.get('joint_fit_um', '—')} µm")
        print(f"use it: set AJSLICE_NOZZLES={outp.resolve()} (the whole table, with your entry), then --nozzle {a.id}; "
              "the optimizer's joints (G5) use its gap, arch span and pin fit")
    return 0


def _joint_coupon_parser(gs) -> None:
    jc = gs.add_parser("joint-coupon", help="joint coupon: chevron joints over arch angle × gap × strut thickness + "
                                            "plain gaps (+ measurement sheet CSV + feature map PNG) (v1.0)")
    jc.add_argument("--angles", help="arch angles, degrees from the substrate (55,60,70,80)")
    jc.add_argument("--gaps", help="edge gaps tongue ↔ strut, µm (40,60,80,100,120)")
    jc.add_argument("--struts", help="strut thickness in traces (1,2,3)")
    jc.add_argument("--layout", choices=("sweep", "grid"), default="sweep",
                    help="sweep = one factor at a time around the middle joint (≈ 1 h, default); grid = every "
                         "combination (several hours)")
    jc.add_argument("--tongue-layers", type=int, dest="tongue_layers", help="layers of each tongue (10)")
    jc.add_argument("--pin-gaps", dest="pin_gaps", help="pin row: fits in µm (40,50,60,70,80,90,100), or none")
    jc.add_argument("--pin-layers", type=int, dest="pin_layers", help="pin row: layers of each pin and ring (10)")
    jc.add_argument("--order", choices=("nearest", "chain", "rows"), default="nearest",
                    help="print order within a layer (nearest, default)")
    _start_args(jc)
    fg = jc.add_argument_group("fit (instead of making the coupon)")
    fg.add_argument("--fit", metavar="SHEET", help="the filled <name>_joint_measurements.csv → the fitted joint gap and "
                                                   "arch span (+ --out preset table JSON)")
    fg.add_argument("--base", type=_nozzle_key, default=None, help="with --fit: preset the measured entry starts from "
                                                                   "(--nozzle, else 300-LFP)")
    fg.add_argument("--id", default="300-LFP-joints", help="with --fit: id of the measured preset")
    fg.add_argument("--ink", help="with --fit: ink name recorded in the preset's notes")
    _profile_args(jc); _output_args(jc); _band_args(jc)
    jc.set_defaults(func=cmd_gen_joint_coupon)


# --------------------------------------------------------------------------- #
# v1.1 Phase 2: gen lattice — parametric lattices + electrode metrics (ajslice.lattice, docs/LATTICE.md)
# --------------------------------------------------------------------------- #
def _lattice_summary(plan: BuildPlan, metrics: dict) -> dict:
    """<name>_lattice.json: the lattice as built (no geometry), its electrode metrics and its flags (µm / mm² / mm³)."""
    from .rules.constraints import summarize as _summ
    info = dict(getattr(plan, "lattice_info", {}) or {})
    fp = info.pop("footprint", None)
    info.pop("metrics", None)
    info["footprint_bounds_mm"] = list(fp.bounds) if fp is not None and not fp.is_empty else None
    return {"name": plan.name, "lattice": info, "electrode_metrics": {k: v for k, v in metrics.items()},
            "flags": _summ(plan.flags), "n_layers": plan.n_layers, "n_columns": len(plan.columns),
            "n_paths": len(plan.paths), "predicted_features": plan.predicted_features(),
            "support_check": getattr(plan, "lattice_support", None),
            "header": list(plan.extra_header), "basis": "(ours) — ajslice's own numbers from the plan's layer sections "
                                                        "and the layer-height estimate [ASSUMED]"}


def cmd_gen_lattice(a: argparse.Namespace) -> int:
    """v1.1: `gen lattice --kind K --cell UM --nx N --ny N …` → .lsp + <name>_lattice.json (+ the usual outputs)."""
    from .electrode import electrode_metrics, metrics_lines
    from .lattice import lattice
    _check_name(a)
    validate_run_args(a)
    if a.passes:
        raise CliError("--passes does not apply to a lattice (each layer is drawn): use --nz, --layers or --height")
    ink = {k: v for k, v in (("dried_density_g_cm3", a.ink_density), ("solids_fraction", a.ink_solids),
                              ("active_fraction", a.ink_active), ("name", a.ink_name)) if v is not None}
    opts = {k: v for k, v in (("cell", a.cell_type), ("pillar_drops", a.pillar_drops), ("rods_layers", a.rods_layers),
                              ("offset", a.offset), ("layers", a.layers), ("pad_layers", a.pad_layers),
                              ("cap_layers", a.cap_layers)) if v is not None}
    if a.pad_pitch is not None:
        opts["pad_pitch"] = _pad_pitch_arg(argparse.Namespace(pitch=a.pad_pitch))
    if a.base_pad and "pad_layers" not in opts:      # v1.2: --base-pad N = --pad --pad-layers N
        opts["pad_layers"] = int(a.base_pad)
    prof = profile_from_args(a)
    out = _out_target(a)
    shape = a.grid or {"pillar_strut": "hex", "truss": "square", "logpile": "square", "cellular": "hex"}[a.kind]
    try:
        plan = lattice(a.kind, prof, cell_um=a.cell, nx=a.nx, ny=a.ny, nz=a.nz, height_um=a.height,
                       strut_angle_deg=a.angle, strut_drops=a.strut_drops, node=a.node, base_pad=a.pad or bool(a.base_pad), cap=a.cap,
                       trim_dia_um=a.trim, wall_um=a.wall, cell_shape=shape, name=a.name, **opts)
        m = electrode_metrics(plan, prof, ink=ink or None)
    except ValueError as exc:
        raise CliError(str(exc)) from None
    plan.order = a.order
    _start_options(plan, a)
    for line in plan.extra_header:
        print(line)
    for line in metrics_lines(m):
        print(f"electrode: {line}")
    pt = (getattr(plan, "lattice_info", None) or {}).get("print_time") or {}
    if pt.get("warn"):
        print(f"WARNING: {pt['warn']}", file=sys.stderr)
    extras = {f"{plan.name}_lattice.json": json.dumps(_lattice_summary(plan, m), indent=2, default=str,
                                                      ensure_ascii=False)}
    return write_outputs(plan, a, out, extras=extras)


def _lattice_parser(gs) -> None:
    from .lattice import (CELL_ALIASES, CELL_SHAPES, CELL_TYPES, LATTICE_LABELS, LOGPILE_OFFSETS, NODE_STYLES,
                          OFFERED_KINDS)
    lp = gs.add_parser("lattice", help="parametric lattice: pillar-strut micro-lattice, truss or cellular walls; "
                                       "every strut ≥ the critical angle, checked to 0 FAIL (v1.1)")
    lp.add_argument("--kind", required=True, choices=OFFERED_KINDS,
                    help="; ".join(f"{k} = {LATTICE_LABELS[k]}" for k in OFFERED_KINDS))
    lp.add_argument("--cell", type=float, required=True, metavar="UM",
                    help="cell size µm (pillar pitch / truss cell / rod pitch / wall cell)")
    lp.add_argument("--nx", type=int, default=10, help="cells along x (10)")
    lp.add_argument("--ny", type=int, default=10, help="cells along y (10)")
    lp.add_argument("--nz", type=int, default=1, help="tiers (pillar_strut / truss) (1)")
    lp.add_argument("--height", type=float, metavar="UM", help="lattice height µm (without pad / cap)")
    lp.add_argument("--angle", type=float, metavar="DEG",
                    help="smallest strut angle from the substrate (default: the critical angle; never below it)")
    lp.add_argument("--strut-drops", type=int, default=1, dest="strut_drops", help="strut diameter in drops (1-3)")
    lp.add_argument("--pillar-drops", type=int, dest="pillar_drops", help="pillar diameter in drops (pillar_strut)")
    lp.add_argument("--node", choices=NODE_STYLES, default="plain", help="node style (plain)")
    # v1.2 (items 4 / 5): node first for both strut families, diamond for the truss; the old truss "bcc" = node
    lp.add_argument("--cell-type", dest="cell_type",
                    choices=sorted({c for v in CELL_TYPES.values() for c in v}
                                   | {c for v in CELL_ALIASES.values() for c in v}),
                    help="pillar_strut: " + " | ".join(CELL_TYPES["pillar_strut"]) + "; truss: "
                         + " | ".join(CELL_TYPES["truss"]) + " (default: node; bcc = node; diamond needs --grid square)")
    lp.add_argument("--grid", choices=sorted({c for v in CELL_SHAPES.values() for c in v}),
                    help="cell_shape: hex | square (struts), hex | square | triangle (cellular)")
    # log-pile is not offered since v1.1; its two options stay hidden for the library
    lp.add_argument("--rods-layers", type=int, dest="rods_layers", help=argparse.SUPPRESS)
    lp.add_argument("--offset", choices=LOGPILE_OFFSETS, help=argparse.SUPPRESS)
    lp.add_argument("--wall", type=float, metavar="UM", help="wall thickness µm (cellular; default one printed line)")
    lp.add_argument("--layers", type=int, help="cellular: layer count (20)")
    lp.add_argument("--pad", action="store_true", help="a dense spiral base pad under the lattice (rotated layers)")
    lp.add_argument("--base-pad", type=int, nargs="?", const=4, default=None, dest="base_pad", metavar="N",
                    help="the same as --pad --pad-layers N (v1.2, as on every parametric study)")
    lp.add_argument("--pad-layers", type=int, dest="pad_layers", help="base pad layers (4)")
    lp.add_argument("--pad-pitch", dest="pad_pitch", metavar="auto|group|UM", help="base pad spiral pitch (auto)")
    lp.add_argument("--cap", action="store_true", help="a top plate grown at the strut angle, then dense layers")
    lp.add_argument("--cap-layers", type=int, dest="cap_layers", help="dense cap layers (4)")
    lp.add_argument("--trim", type=float, metavar="UM", help="cut to an electrode circle of this diameter µm")
    ig = lp.add_argument_group("ink (electrode metrics: the areal loading needs both; nothing is assumed)")
    ig.add_argument("--ink-density", type=float, dest="ink_density", metavar="G_CM3",
                    help="dried-solids density g/cm³")
    ig.add_argument("--ink-solids", type=float, dest="ink_solids", metavar="FRACTION",
                    help="solid share of the printed, dried volume (0-1)")
    ig.add_argument("--ink-active", type=float, dest="ink_active", metavar="FRACTION",
                    help="active-material mass fraction of the solids (0-1, optional)")
    ig.add_argument("--ink-name", dest="ink_name", help="ink name for the summary")
    lp.add_argument("--order", choices=("rows", "nearest", "chain"), default="rows",
                    help="print order within a layer (rows, default)")
    _start_args(lp)
    _profile_args(lp); _output_args(lp); _band_args(lp)
    lp.set_defaults(func=cmd_gen_lattice)

# --------------------------------------------------------------------------- #
# v1.0: `optimize` — redesign an unprintable STL into printable candidates (ajslice.optimize)
# --------------------------------------------------------------------------- #
class _OptimizeProgress:
    """stderr lines for the optimizer: every stage change, the rest at most every OPT_PROGRESS_EVERY_S."""
    OPT_PROGRESS_EVERY_S = 3.0

    def __init__(self) -> None:
        import time as _t
        self._t = _t
        self._last = -1e9
        self._stage = None

    def __call__(self, ev) -> None:
        now = self._t.perf_counter()
        if ev.stage == self._stage and now - self._last < self.OPT_PROGRESS_EVERY_S and ev.stage != "done":
            return
        self._stage, self._last = ev.stage, now
        pct = "" if ev.fraction is None else f"{100 * ev.fraction:3.0f} % "
        print(f"[optimize] {pct}{ev.message}", file=sys.stderr, flush=True)


class _EarlyWriter:
    """`optimize(on_design=)` for the command line's --write-as-scored (off by default) — each design is written as it
    is scored, into
    ``<out>/scored_so_far/<n>_<name>/`` (a copy: the run's own design is not touched), and one stderr line says so.
    When the run returns (finished or stopped early) the ranked folders are written as always and this folder is
    removed; it stays only when the process is killed."""
    DIR = "scored_so_far"

    def __init__(self, out: Path, overwrite: bool) -> None:
        self.root = Path(out) / self.DIR
        self.overwrite = overwrite
        self.n = 0

    def __call__(self, cand, info: dict) -> None:
        from .optimize.candidates import _slug, keep_stl_verdict, pass_stl_verdict, save_candidate
        from .pipeline import safe_command_name
        self.n += 1
        c = _handover_copy(cand, safe_command_name(f"{info.get('base') or 'Optimized'}_scored{self.n}"))
        folder = self.root / f"{self.n}_{_slug(cand.name)}"
        keep_stl_verdict(c)                            # its STL check's verdict, kept with the content it checked …
        try:
            save_candidate(c, folder, overwrite=True)
        except Exception as exc:                       # a design that cannot be written now is still in the run
            print(f"[optimize] scored design {self.n} ({cand.name}) not written now: {exc}", file=sys.stderr,
                  flush=True)
            return
        finally:                                       # … goes to the run's own design: its final save reuses it only
            pass_stl_verdict(c, cand)                  # for the very same content (else it checks as always)
        print(f"[optimize] scored design {self.n} ({cand.name}) written to {folder}{os.sep} — not final: the ranked "
              "folders replace it when the run ends", file=sys.stderr, flush=True)

    def clear(self) -> None:
        import shutil
        if self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)


class _SecondStop(BaseException):
    """A second Ctrl-C / stop signal while a stopped run writes its designs (`_StoppedWriting`)."""


class _StoppedWriting:
    """The writing of a stopped run's designs (only then): says what it does on stderr, and makes a second Ctrl-C or
    stop signal safe — the design being written is finished or its folder removed, and the summary lists exactly the
    designs fully written.  While a design is saved the second stop interrupts it; between designs it ends the loop."""

    def __init__(self, n_scored: int, n_write: int) -> None:
        self.n = n_write
        self.hit = False
        self.active = False
        self.old: dict = {}
        self.cur = None                                # (i, name, folder) of the design being written
        self.cut = None                                # (i, name) of the design a second stop interrupted
        print(f"[optimize] stopped: {n_scored} design{'s' if n_scored != 1 else ''} scored by then; writing "
              f"{n_write} of them now — each is checked to reopen as designed before it is written, which can take "
              "a few minutes (Ctrl-C again stops the writing safely)", file=sys.stderr, flush=True)

    def __enter__(self):
        import signal
        import threading
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
                if sig is not None:
                    try:
                        self.old[sig] = signal.signal(sig, self._stop)
                    except (ValueError, OSError):
                        pass
        return self

    def __exit__(self, et, ev, tb) -> bool:
        import signal
        self.active = False
        for sig, h in self.old.items():
            signal.signal(sig, h)
        if et is not None and issubclass(et, _SecondStop):
            if self.cur is not None:                   # the design being written: not finished, its folder goes
                shutil.rmtree(self.cur[2], ignore_errors=True)
                self.cut = self.cur[:2]
            return True
        return False

    def _stop(self, signum, frame) -> None:
        if self.hit:
            return                                     # (already stopping: the summary is being written)
        self.hit = True
        if self.active:
            raise _SecondStop()

    def begin(self, i: int, name: str, folder) -> None:
        self.cur = (i, name, folder)
        print(f"[optimize] writing design {i} of {self.n}: {name} — checking that it reopens as designed",
              file=sys.stderr, flush=True)
        self.active = True

    def end(self) -> None:
        self.active = False

    def done(self, i: int, name: str, how: str) -> None:
        self.cur = None
        print(f"[optimize] design {i} of {self.n} {how}: {name}", file=sys.stderr, flush=True)


def _handover_copy(cand, plan_name: str):
    """A copy of a scored design that `save_candidate` may change (its plan's name and header, its stack's meta)
    without touching the run's own design."""
    import copy
    c = copy.copy(cand)
    c.stack = copy.copy(cand.stack)
    c.stack.meta = dict(cand.stack.meta or {})
    c.result = copy.copy(cand.result)
    c.result.plan = copy.copy(cand.result.plan)
    c.result.plan.extra_header = list(cand.result.plan.extra_header or [])
    c.result.plan.name = plan_name
    c.mesh = None
    return c


def _stop_on_signals(token):
    """Ctrl-C and a stop signal (SIGTERM: a job limit) cancel the run's token instead of killing it, so the
    designs scored by then are written; a second Ctrl-C ends the program as before."""
    import contextlib
    import signal
    import threading

    @contextlib.contextmanager
    def block():
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        old = {}

        def stop(signum, frame):
            if token.cancelled:
                raise KeyboardInterrupt
            print("[optimize] stopping: the designs scored so far are kept", file=sys.stderr, flush=True)
            token.cancel()
        for sig in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
            if sig is not None:
                try:
                    old[sig] = signal.signal(sig, stop)
                except (ValueError, OSError):
                    pass
        try:
            yield
        finally:
            for sig, h in old.items():
                signal.signal(sig, h)
    return block()


def _pct(v) -> str:
    return "—" if v is None else f"{100 * float(v):.0f} %"


def _deviation_text(m) -> str:
    """v1.6.0: the deviation the ranking uses, in one line — "largest jut 12 µm · printed outside 3 % ·
    unprinted 1 % (ours)"; "" when the design was not measured."""
    from .optimize.metrics import deviation_of
    dv = deviation_of(m) if m is not None else None
    if not dv:
        return ""

    def pct(x) -> str:
        v = 100.0 * float(x)
        return "under 1 %" if 0.0 < v < 0.5 else f"{v:.0f} %"   # v1.6.0 (UI-32): never "<" in rich text
    try:
        return (f"largest jut {float(dv['largest_jut_um']):,.0f} µm · printed outside {pct(dv['printed_outside'])} · "
                f"unprinted {pct(dv['left_unprinted'])} (ours)")
    except (KeyError, TypeError, ValueError):
        return ""


def optimize_table(cands, original: Optional[dict] = None) -> list[str]:
    """The summary table `ajslice optimize` prints (plain labels, µm / mm³ / time)."""
    import math
    from .pipeline import _fmt_h
    rows = [("#", "candidate", "printable", "volume match (IoU)", "material", "outline top/front/side", "mean dist",
             "added", "print time")]
    for i, c in enumerate(cands, 1):
        m = c.metrics
        s = m.silhouette_iou or {}
        rows.append((str(i), c.name, "yes" if m.fail_layers == 0 else f"no ({m.fail_layers} FAIL layers)",
                     _pct(m.volume_iou), f"×{float(m.volume_ratio):.2f}",
                     "/".join(_pct(s.get(k)).replace(" %", "") for k in ("top", "front", "side"))
                     + " %", f"{m.mean_dist_um:.0f} µm" if m.mean_dist_um is not None and math.isfinite(m.mean_dist_um)
                     else "—", f"+{m.added_mm3:.3g} mm³" + (f" / −{m.removed_mm3:.3g}" if m.removed_mm3 > 1e-12 else ""),
                     ("~" + _fmt_h(m.print_time_s)) if m.print_time_s else "—"))
    w = [max(len(r[j]) for r in rows) for j in range(len(rows[0]))]
    out = []
    if original:
        out.append(f"original at this size: {original.get('fail_layers', 0)} FAIL / {original.get('warn_layers', 0)} "
                   "WARN layers" + (" — " + " ".join(original.get("reasons") or [])[:300] if original.get("reasons")
                                    else ""))
    out += ["  ".join(r[j].ljust(w[j]) for j in range(len(r))).rstrip() for r in rows]
    return out


def cmd_optimize(a: argparse.Namespace) -> int:
    """ajslice optimize model.stl --intent solid|preserve [--height UM] [--max-width UM] [--preset 300-LFP]
    [--allow-removal] --out DIR → one folder per candidate (STL, plan.json, .lsp, summary.json) + a table."""
    from .io.stl import load_mesh
    from .optimize.candidates import _slug, candidate_record, cli_suggestions, cli_text, optimize, save_candidate
    from .optimize.contracts import DEFAULT_MAX_WIDTH_MM, DEFAULT_PRESET, DEFAULT_TARGET_HEIGHT_MM
    path = Path(a.stl)
    _check_mesh_file(path)
    for flag, v in (("--height", a.height), ("--max-width", a.max_width)):
        _positive(flag, v)
    if not 1 <= int(a.candidates) <= 3:
        raise CliError(f"--candidates must be 1, 2 or 3 (got {a.candidates})")
    _check_deposit_flags(a)
    if a.name:
        _check_name(a)
    out = Path(a.out)
    check_out_dir(out, a.overwrite)
    preset = a.preset if a.preset is not None else DEFAULT_PRESET
    ov = {k: v for k, v in (("critical_angle_deg", a.crit), ("layer_height_um", a.layer),
                            ("arc_diameter_um", getattr(a, "droplet", None))) if v is not None}
    if getattr(a, "deposit_from_bead_width", False):
        ov["deposit_from_bead_width"] = True
    if getattr(a, "width_by_layers_in_checks", False):
        ov["width_by_layers_in_checks"] = True
    _growth_margin(a, ov)
    if not getattr(a, "short_stroke_check", True):
        ov["short_stroke_check"] = False
    if "critical_angle_deg" in ov and not 0 < ov["critical_angle_deg"] <= 90:
        raise CliError(f"--crit must be in (0, 90] degrees from the substrate (got {ov['critical_angle_deg']:g})")
    if "layer_height_um" in ov and ov["layer_height_um"] <= 0:
        raise CliError(f"--layer must be > 0 (got {ov['layer_height_um']:g})")
    if "arc_diameter_um" in ov and ov["arc_diameter_um"] <= 0:
        raise CliError(f"--arc-diameter must be > 0 (got {ov['arc_diameter_um']:g})")
    try:
        prof = ProcessProfile.from_nozzle(preset, **ov)
    except KeyError as e:
        raise CliError(str(e).strip("'\"")) from e
    for line in preset_notices(prof):
        print(line, file=sys.stderr)
    # v1.1 A2 (one active profile): the profile the diagnosis, the optimizer, the repair and the export all use
    print(f"profile: preset {preset} ({prof.preset_label or preset}) — arc diameter {prof.arc_diameter_um:g} µm, "
          f"layer {prof.layer_height_um:g} µm [ASSUMED], critical {prof.critical_angle_deg:g}°"
          + (f" (your values: {', '.join(sorted(ov))})" if ov else ""), file=sys.stderr)
    h = DEFAULT_TARGET_HEIGHT_MM if a.height is None else a.height / 1000.0
    wmax = DEFAULT_MAX_WIDTH_MM if a.max_width is None else a.max_width / 1000.0
    mesh = load_mesh(path)
    # v1.1 F9: optimize() gets what the app's worker passes — the mesh as `load_mesh` reads it (the app's
    # loader is the same call) and the file's stem as the name (the app: the model's file name without its extension);
    # the plan and file names are safe_command_name(name) in both (checked here, as before)
    name = a.name or (_derived_name(path) and path.stem)
    print(f"optimizing {path.name} for '{a.intent}' at ≈{h * 1000:g} µm tall, ≤ {wmax * 1000:g} µm wide on "
          f"{prof.preset_label or preset}" + (" (removing material allowed)" if a.allow_removal else "")
          + ("" if getattr(a, "allow_loss", True) else " (no element may be lost)"),
          file=sys.stderr)
    # v1.1 fix round 2 (F4): --no-time-limit = the app's "Run it without the time limit" (chain_budget_s=None; the
    # memory budget still holds)
    extra = {"chain_budget_s": None} if getattr(a, "no_time_limit", False) else {}
    if getattr(a, "infill", None):                     # v1.2 (A2): + one Fill-with-lattice candidate
        from .optimize.infill import parse_infill_spec
        try:
            extra["infill"] = parse_infill_spec(a.infill)
        except ValueError as exc:
            raise CliError(f"--infill: {exc}") from None
    budget = getattr(a, "budget", None) or "time"
    if budget != "time":                               # --budget work (no clock decides the designs)
        extra["budget"] = budget
    # Ctrl-C or a stop signal ends the run with the designs scored by then ("stopped early": they are kept in memory
    # and written as the ranked folders); with --write-as-scored each design is also written as it is scored
    # (`scored_so_far/`, removed when the run returns) — about one extra save per design
    early = _EarlyWriter(out, a.overwrite)
    from .progress import CancelToken
    token = CancelToken()
    import inspect
    try:                                               # (an optimize() that does not take them gets neither)
        params = inspect.signature(optimize).parameters
    except (TypeError, ValueError):
        params = {}
    if "on_design" in params and getattr(a, "write_as_scored", False):
        extra["on_design"] = early
    if "cancel" in params:
        extra["cancel"] = token
    if not getattr(a, "allow_loss", True) and "allow_loss" in params:   # 1.9 (D1f): on unless asked off
        extra["allow_loss"] = False
    with _stop_on_signals(token):
        try:
            cands = optimize(mesh, prof, intent=a.intent, target_height_mm=h, max_width_mm=wmax,
                             allow_removal=bool(a.allow_removal), progress=_OptimizeProgress(),
                             max_candidates=a.candidates, name=name, **extra)
        except Cancelled as exc:
            early.clear()
            un = str(getattr(exc, "elements_unchecked", "") or "")   # v1.8 (E5c): why none could be scored, when known
            raise CliError("stopped before any design was scored; nothing was written" + (f". {un}" if un else "")) \
                from None
    early.clear()
    stopped = bool(getattr(cands, "stopped_early", False))
    failed = list(getattr(cands, "failed_routes", None) or [])
    if failed:
        from .optimize.candidates import failed_routes_text
        print("note: " + failed_routes_text(failed), file=sys.stderr)
    diag = getattr(cands, "diagnosis", None)
    reasons = [{"code": r.code, "layers": [int(r.k0), int(r.k1)], "severity": r.severity,
                "plain": r.detail.get("plain")} for r in (diag.reasons if diag is not None else [])]
    # v1.1 F9: the notes and the suggestions name the command line's flags, never the app's controls
    run_notes = [cli_text(n) for n in getattr(cands, "notes", []) or []]
    if not cands:
        # say WHY, from the diagnosis (the DETAIL sentence with the heights first), never a generic line; v1.1:
        # the optimizer's own sentence first (why no redesign reached 0 FAIL, and what would work)
        orig0 = getattr(cands, "original", None) or {}
        why = str(getattr(cands, "why_cli", "") or getattr(cands, "why", "") or "")   # v1.1 F1: names --allow-removal
        lines = [r["plain"] for r in reasons if r["code"] == "DETAIL" and r["plain"]] \
            + [r["plain"] for r in reasons if r["code"] != "DETAIL" and r["plain"]]
        print("no candidate: " + (why or (lines[0] if lines else "no operator in this build changes this design")),
              file=sys.stderr)
        for line in (lines if why else lines[1:])[:3]:
            print("  " + line, file=sys.stderr)
        for n in run_notes:
            if n != why:
                print("  " + n, file=sys.stderr)
        out.mkdir(parents=True, exist_ok=True)
        summary = {"source": path.name, "intent": a.intent, "target_height_um": h * 1000.0,
                   "max_width_um": wmax * 1000.0, "preset": prof.preset_label or str(preset),
                   "profile": _optimize_profile_record(prof, preset),
                   "allow_removal": bool(a.allow_removal), "original": orig0, "reasons": reasons, "notes": run_notes,
                   "why": why, "suggestions": cli_suggestions(getattr(cands, "suggestions", []) or []),
                   "candidates": []}
        if stopped:                                    # only when the run was stopped / a route failed
            summary["stopped_early"] = True
        if failed:
            summary["failed_routes"] = failed
        if getattr(cands, "network", None):           # 1.9 (row D1d): only when a thin-bar network was found
            summary["network"] = cands.network
        (out / "optimize_summary.json").write_text(json.dumps(summary, indent=2, default=str, ensure_ascii=False),
                                                   encoding="utf-8")
        # v1.6 (D7): a design that already prints is not a failure — exit 0
        if getattr(cands, "check_defects", None) or getattr(cands, "elements_unchecked", ""):
            return 1                                   # v1.8 (E5c): a defect of the program lost a design — never 0
        return 0 if isinstance(orig0, dict) and "fail_layers" in orig0 and not orig0.get("fail_layers") else 1
    from .optimize.candidates import PlanReopenRefused
    from .optimize.stack import ExportRefused
    records = []
    refused = []
    no_stl = []
    # a stopped run: what happens is said, and a second stop during the writing is safe (`_StoppedWriting`)
    guard = _StoppedWriting(int(getattr(cands, "n_scored", len(cands))), len(cands)) if stopped else None
    import contextlib
    with (guard if guard is not None else contextlib.nullcontext()):
        for i, c in enumerate(cands, 1):
            if guard is not None and guard.hit:
                break
            folder = out / f"{i}_{_slug(c.name)}"
            rec = candidate_record(c)
            rec["rank"] = i
            try:
                if guard is not None:
                    guard.begin(i, c.name, folder)
                paths = save_candidate(c, folder, overwrite=a.overwrite)
            except (ExportRefused, PlanReopenRefused) as exc:   # v1.1 (after F3): one refused design never stops
                if guard is not None:                      # (… the others)
                    guard.end()
                rec["files"] = {}
                rec["refused"] = str(exc)
                refused.append(i)
                print(f"error: candidate #{i} ({c.name}): {exc}", file=sys.stderr)
                try:
                    folder.rmdir()                         # nothing was written in it (the plan is checked first)
                except OSError:
                    pass
            else:
                if guard is not None:
                    guard.end()
                rec["files"] = {k: str(Path(v).relative_to(out)) for k, v in paths.items()}
                if "stl" not in paths:                     # v1.6 (D4): written without its STL, said in one line
                    why = str((c.stack.meta or {}).get("stl_refused") or "its STL check refused it")
                    rec["stl_refused"] = why
                    no_stl.append(i)
                    print(f"note: candidate #{i} ({c.name}): written without its STL (the .lsp, plan and summary are "
                          f"there) — {why}", file=sys.stderr)
            records.append(rec)
            if guard is not None:
                guard.done(i, c.name, "not written" if i in refused else
                           "written without its STL" if i in no_stl else "written")
    interrupted = None                                 # a second stop during the writing (a stopped run only)
    if guard is not None and guard.hit and len(records) < len(cands):
        interrupted = (f"the writing was stopped by a second stop: {len(records) - len(refused)} of {len(cands)} "
                       "designs written (only those are listed here)"
                       + (f"; design {guard.cut[0]} ({guard.cut[1]}) was not finished and its folder was removed"
                          if guard.cut else ""))
    dep = _deposit_support_records(cands, fast=getattr(a, "deposit_support_fast", False)) \
        if getattr(a, "deposit_support", False) else None
    if dep is not None:
        for rec, d in zip(records, dep):
            rec["deposit_support"] = d
    original = (cands[0].stack.meta or {}).get("original_result_summary")
    summary = {"source": path.name, "intent": a.intent, "target_height_um": h * 1000.0, "max_width_um": wmax * 1000.0,
               "preset": prof.preset_label or str(preset), "profile": _optimize_profile_record(prof, preset),
               "allow_removal": bool(a.allow_removal),
               "original": original, "reasons": reasons, "notes": run_notes, "candidates": records,
               **({"allow_loss": False} if not getattr(a, "allow_loss", True) else {}),
               **({"lost_offered": True} if getattr(cands, "lost_offered", False) else {}),
               "ranking": ("solid: printable (0 FAIL layers) first, then the design elements kept, how close what "
                           "prints stays to the model (since 1.6), volume IoU, silhouette IoU, print time; preserve: "
                           "bodies kept first, then FAIL layers (an opening, symmetry or detail lost counts 2.5 layers "
                           "worse), then the same scores")}
    if stopped:                                        # only when the run was stopped / a route failed
        summary["stopped_early"] = True
    if failed:
        summary["failed_routes"] = failed
    if getattr(cands, "network", None):               # 1.9 (row D1d): only when a thin-bar network was found
        summary["network"] = cands.network
    if interrupted:
        summary["notes"] = list(run_notes) + [interrupted]
        summary["writing_interrupted"] = True
    (out / "optimize_summary.json").write_text(json.dumps(summary, indent=2, default=str, ensure_ascii=False),
                                               encoding="utf-8")
    if interrupted:
        print(f"[optimize] {interrupted}; optimize_summary.json in {out}{os.sep} lists them", file=sys.stderr,
              flush=True)
        return 2
    for line in optimize_table(cands, original):
        print(line)
    for i, c in enumerate(cands, 1):                   # every element a candidate loses, said plainly
        dv = _deviation_text(c.metrics)                  # v1.6.0: what ranks the designs
        if dv:
            print(f"  #{i} how close it stays: {dv}")
        for ll in _design_link_lines(c):                # v1.7: a jointed design's links, and their warnings
            print(f"  #{i} {ll}")
        lost_l = records[i - 1].get("lost_lines") or []     # 1.9 (D1a): each lost element, and why it may be
        for ll in lost_l:                                  # lost (no design that prints keeps it)
            print(f"  #{i} {ll}")
        lost_t = {str(e.get("text")) for e in records[i - 1].get("elements_lost") or []}
        for r in records[i - 1].get("element_losses") or []:
            if r not in lost_t:
                print(f"  #{i} {r}")
        if dep is not None and dep[i - 1].get("checked"):
            d = dep[i - 1]
            print(f"  #{i} as printed: {d['over_nothing']} piece(s) start over nothing, {d['mostly_over_nothing']} "
                  f"mostly over nothing (warnings)")
            for w in d["warnings"]:
                print(f"  #{i} warning: {w}")
    for n in run_notes:
        print(f"  note: {n}")
    n_ok = len(cands) - len(refused)
    if stopped:
        print(f"{getattr(cands, 'notes', [''])[0]} — the folders hold the designs scored by then")
    print(f"wrote {n_ok} candidate folder(s) + optimize_summary.json in {out}{os.sep} (the source STL is "
          "unchanged)" + (f"; not written: #{', #'.join(map(str, refused))} (see the error lines)" if refused else "")
          + (f"; without an STL: #{', #'.join(map(str, no_stl))} (see the note lines)" if no_stl else ""))
    if 1 in refused:
        return 1
    return 0 if cands[0].metrics is not None and cands[0].metrics.fail_layers == 0 else 1


def _design_link_lines(c) -> list[str]:
    """v1.7: the console lines of a jointed or separate-parts design's links — the pane's short line each, and
    under it the pin's fit warning when the preset's estimate calls it tight ([] for a design without links)."""
    from .optimize.joints import link_lines
    out = []
    try:
        lines = link_lines(c)
    except Exception:                                  # pragma: no cover - a summary line never stops the run
        return []
    for ll in lines:
        out.append(str(ll.get("line") or ""))
        if ll.get("more"):                             # (a line is never cut off)
            out.append(f"  … (link {ll.get('link')}): {ll['more']}")
        if ll.get("parts"):                            # v1.7: from the link's record
            out.append(f"  parts (link {ll.get('link')}): {ll['parts']}")
        w = ll.get("warning")
        if isinstance(w, dict) and w.get("text"):
            out.append(f"  warning (link {ll.get('link')}): {w['text']}")
        why = str(ll.get("why") or "").strip()
        if why and why != str(ll.get("line") or "").strip():
            # Tartnik 1.7a: the record's words in full — where a part prints, the
            # turn axes, why no slotted form, the pin's size and height — as the summary's link text holds them
            out.append(f"  record (link {ll.get('link')}): {why}")
    return out


def _optimize_profile_record(prof, preset) -> dict:
    """The active profile of an optimize run (v1.1 A2): preset + the values every stage used."""
    return record_dict({"preset": str(preset), "label": prof.preset_label or str(preset),
                        "arc_diameter_um": float(prof.arc_diameter_um), "layer_height_um": float(prof.layer_height_um),
                        "critical_angle_deg": float(prof.critical_angle_deg), "min_trace_um": float(prof.min_trace_um),
                        "line_width_um": round(float(prof.line_width_mm) * 1000.0, 3)})


#: the help of --deposit-support (slice, optimize)
REFERENCE_SET_HELP = ("add a reference set beside the part in every file written: one vertical pillar (P_REF) and "
                      "one one-trace wall (W_REF) on the file's own layers, on their own layer REF_SET, outside "
                      "the design at a clearance from it; counted in the features and the time, never judged by "
                      "the checks; writes <name>_reference.csv to measure them (default off)")
DEPOSIT_SUPPORT_HELP = ("also warn where a printed piece starts over nothing or mostly over nothing, judged on what "
                        "prints (beads and drops), not on the sliced sections — a warning only (default off)")
#: the help of --deposit-support-fast (slice, optimize; 1.9)
DEPOSIT_FAST_HELP = ("with --deposit-support: draw that check's beads and drops with finer round ends (8 segments per "
                     "quarter circle instead of the deposit model's 4) — several times faster on long beads; a "
                     "piece's area can differ slightly from the deposit model's, so a share near the 50 %% line can "
                     "fall on the other side (default off)")


def _check_deposit_flags(a: argparse.Namespace) -> None:
    """--deposit-support-fast changes how the deposit check builds its beads: it needs the check."""
    if getattr(a, "deposit_support_fast", False) and not getattr(a, "deposit_support", False):
        raise CliError("--deposit-support-fast goes with --deposit-support (it sets how that check draws its beads)")


def _deposit_support_records(cands, fast: bool = False) -> list:
    """--deposit-support of `optimize`: the deposit check on each design's own slice, as a list of records (one per
    design: counts and the warning lines).  The designs are not changed.  ``fast``: --deposit-support-fast (1.9)."""
    from .slicer.deposit_support import check_deposit_support
    out = []
    for c in cands:
        res = getattr(c, "result", None)
        if res is None:
            out.append({"checked": False})
            continue
        rep = check_deposit_support(res.plan, fast=fast)
        out.append({"checked": True, "over_nothing": rep.n_nothing, "mostly_over_nothing": rep.n_mostly,
                    "threshold_share": rep.threshold, "layers": rep.layers(),
                    "warnings": [f.message() for f in rep.findings]})
    return out


def _optimize_parser(sub) -> None:
    from .optimize.contracts import DEFAULT_PRESET, INTENT_LABELS
    p = sub.add_parser("optimize", help="redesign an unprintable STL into 2-3 printable candidates (v1.0 optimizer)")
    p.add_argument("stl")
    p.add_argument("--intent", required=True, choices=("solid", "preserve"),
                   help="; ".join(f"{k} = {v}" for k, v in INTENT_LABELS.items()))
    p.add_argument("--height", type=float, help="target height µm (default 500 — a rule of thumb)")
    p.add_argument("--max-width", type=float, dest="max_width", help="largest XY width µm (default 8000)")
    p.add_argument("--preset", type=_nozzle_key, choices=list(NOZZLE_PRESETS) or None,
                   help=f"preset row from config/nozzles.json (default {DEFAULT_PRESET})")
    p.add_argument("--crit", type=float, help="critical angle from the substrate, deg (default: the preset's)")
    p.add_argument("--layer", "--dz", dest="layer", type=float,
                   help="layer height µm — USER ESTIMATE [ASSUMED] (default: the preset's)")
    p.add_argument("--arc-diameter", "--droplet", dest="droplet", type=float, metavar="UM",
                   help="arc diameter µm: the circle the toolpath draws for one drop (default: the preset's; --droplet "
                        "is its old name)")
    p.add_argument("--deposit-from-bead-width", action="store_true", dest="deposit_from_bead_width",
                   help="size the deposit uses (thin wall, pillar cutoff, fallback line width) from the bead width "
                        "instead of the arc diameter (off by default)")
    p.add_argument("--width-by-layers-in-checks", action="store_true", dest="width_by_layers_in_checks",
                   help="the clearance checks grow the clearance by the bead width at each layer's stack height "
                        "instead of the whole part's height (off by default)")
    p.add_argument("--growth-margin", type=float, dest="growth_margin", metavar="FRACTION", help=GROWTH_MARGIN_HELP)
    p.add_argument("--no-short-stroke-check", action="store_false", dest="short_stroke_check",
                   help="no SHORT warning for a one-trace stroke shorter than a few bead widths printed on many "
                        "layers in a row (on by default)")
    p.add_argument("--allow-removal", action="store_true", dest="allow_removal",
                   help="also offer cutting away what cannot be built (off: details are redesigned, never removed)")
    p.add_argument("--keep-every-element", action="store_false", dest="allow_loss",
                   help="never offer a design that loses a design element (a hole, bore, opening or room), even when "
                        "no design that keeps them all prints. Default: when none does, the designs that print and "
                        "lose the fewest elements are offered, each naming what it loses, and a repair may close a "
                        "gap inside one body (never between bodies) — the app's \"Allow elements that cannot print to "
                        "be lost\" (on)")
    p.add_argument("--candidates", type=int, default=3, help="how many candidates to write (1-3, default 3)")
    p.add_argument("--no-time-limit", action="store_true", dest="no_time_limit",
                   help="no time budget for any redesign chain (the memory budget still holds); may take minutes")
    p.add_argument("--write-as-scored", action="store_true", dest="write_as_scored",
                   help="also write each design to <out>/scored_so_far/ as soon as it is scored (removed when the run "
                        "ends). Costs about one extra save per design. It protects the designs scored so far against "
                        "a killed process or a machine that goes down; Ctrl-C or a stop signal keeps them without it")
    p.add_argument("--budget", choices=("time", "work"), default="time",
                   help="how the redesign limits are measured: time (CPU seconds, the default) or work (the same on "
                        "every machine: the designs do not depend on its speed or load)")
    p.add_argument("--infill", metavar="CELL:DENSITY",
                   help="also offer the design filled with a lattice inside a 2-line skin, e.g. node:15 (cells: node, "
                        "diamond, x; density in %%) — v1.2")
    p.add_argument("--deposit-support", action="store_true", dest="deposit_support", default=argparse.SUPPRESS,
                   help=DEPOSIT_SUPPORT_HELP + "; for each design written, said under the table and in "
                        "optimize_summary.json (the designs are not changed)")
    p.add_argument("--deposit-support-fast", action="store_true", dest="deposit_support_fast",
                   default=argparse.SUPPRESS, help=DEPOSIT_FAST_HELP)
    p.add_argument("--out", required=True, help="output folder: one sub-folder per candidate")
    p.add_argument("--overwrite", action="store_true",
                   help="allow writing into a non-empty --out (same-name files are replaced)")
    p.add_argument("--name", help="command / file stem (default from the STL name)")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_optimize)


# --------------------------------------------------------------------------- #
# v1.1 Phase 2: calibrate-images — calibration from photos (docs/CALIBRATION_IMAGES.md)
# --------------------------------------------------------------------------- #
def cmd_calibrate_images(a: argparse.Namespace) -> int:
    """Images → the coupon's measurement sheet (measurements.csv) + overlays + provenance.json; then
    `calibrate-fit OUT/measurements.csv` (or `gen joint-coupon --fit` for a joint sheet) runs unchanged."""
    from .calib_images import calibrate_images, classify_images, load_feature_map, mapping_rows
    from .calib_images.scale import IMAGE_SUFFIXES
    if getattr(a, "overlay", None):
        return _calibrate_overlay(a)                     # the as-printed overlay: any print against its design
    if getattr(a, "one", None):
        return _calibrate_one(a)                         # v1.2: ONE whole-coupon colour-map image
    if getattr(a, "height_data", None) and not a.images:
        return _calibrate_height_export(a)               # a height export read on its own, with its own scale
    if not a.images:
        raise CliError("give images (or --one IMAGE --z-range LO,HI for one whole-coupon colour-map image, or "
                       "--height-data FILE for a height export on its own)")
    paths = []
    for s in a.images:
        q = Path(s)
        if q.is_dir():
            paths += sorted(x for x in q.iterdir() if x.suffix.lower() in IMAGE_SUFFIXES and x.is_file())
        elif q.is_file():
            paths.append(q)
        else:
            raise CliError(f"{q}: no such image or folder")
    if not paths:
        raise CliError("no images given")
    out = Path(a.out)
    for q in paths:                                     # raw data is read only: never write into an image folder
        if out.resolve() == q.parent.resolve() or q.parent.resolve() in out.resolve().parents:
            raise CliError(f"--out {out} is inside the image folder {q.parent} — choose a processed folder beside it")
    if a.coupon and a.design:
        raise CliError("give --coupon COUPON.lsp or --design auto|joint, not both")
    specs: dict = {}
    if a.anchors:
        try:
            specs = json.loads(Path(a.anchors).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise CliError(f"--anchors {a.anchors}: {e}") from e
    tilt = bool(getattr(a, "tilt", False))
    if (getattr(a, "picks", None) or getattr(a, "detect", False)) and not tilt:
        raise CliError("--picks and --detect go with --tilt (tilt views)")
    try:
        if tilt or any(isinstance(v, dict) and v.get("view") == "tilt" for v in specs.values()):
            from .calib_images.tilt import tilt_feature_map
            fm = tilt_feature_map(a.coupon or a.design or "auto")      # a coupon, or any .lsp's drop columns
        else:
            fm = load_feature_map(a.coupon or a.design or "auto")
    except (OSError, ValueError, KeyError) as e:
        raise CliError(f"feature map: {e}") from e
    if tilt:
        if a.picks:
            from .calib_images.tilt import read_picks
            try:
                read_picks(a.picks)
            except (OSError, ValueError) as e:
                raise CliError(f"--picks {a.picks}: {e}") from e
        for q in paths:                                 # every image a tilt view; the picks file names its images
            sp = specs.setdefault(q.name, dict(specs.get(q.stem) or specs.get("*") or {}))
            sp["view"] = "tilt"
            if a.picks:
                sp.setdefault("picks", str(Path(a.picks).resolve()))
            if a.detect:
                sp["detect"] = True
    if a.bar_um:
        for q in paths:                                 # one scale-bar length for every image without its own scale
            sp = specs.setdefault(q.name, dict(specs.get(q.stem) or specs.get("*") or {}))
            sp.setdefault("scale", {}).setdefault("bar", {"length_um": float(a.bar_um)})
    try:
        res = calibrate_images(paths, fm, specs, out, scale_mode=a.scale, overwrite=a.overwrite,
                               sheet="joint" if fm.kind == "joint" else "coupon")
    except FileExistsError as e:
        raise CliError(f"{e} (add --overwrite)") from e
    ms = [m for r in res["results"] for m in r.measurements]
    acc = sum(1 for m in ms if m.is_accepted)
    low = sum(1 for m in ms if m.value is not None and not m.is_accepted)
    for r in res["results"]:
        print(f"{r.image.name}: {r.view}, {len(r.measurements)} measure(s)"
              + (f", {r.scale.um_per_px:.4g} µm/px ({r.scale.source})" if r.scale else ", no scale")
              + (f" — {'; '.join(r.notes)}" if r.notes else ""))
    print(f"{len(ms)} measurements (ours): {acc} accepted, {low} below confidence 0.5 (shown in the notes, not in "
          f"'measured'), {len(ms) - acc - low} not measurable")
    if a.classify:
        rows = mapping_rows(classify_images(paths[0].parent, fm))
        (out / "proposed_image_mapping.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False),
                                                         encoding="utf-8")
        print(f"wrote {out / 'proposed_image_mapping.json'} (a proposal — confirm which image shows which feature)")
    if res.get("tilt_features"):
        print(f"wrote {res['tilt_projection']} (the projection solved per image) and {res['tilt_features']} (every "
              "column's rise and lean with its spread)")
    if fm.kind == "columns":
        print(f"wrote {res['csv']}, {len(res['overlays'])} overlay(s), {res['provenance']}; this design is not a "
              "calibration coupon: its rows are a per-feature table, not input to calibrate-fit")
        return 0
    fit_cmd = (f"{_prog()} gen joint-coupon --fit {res['csv']}" if fm.kind == "joint"
               else f"{_prog()} calibrate-fit {res['csv']}")
    print(f"wrote {res['csv']}, {len(res['overlays'])} overlay(s), {res['provenance']}; review the sheet, then `{fit_cmd}`")
    return 0


def _calibrate_height_export(a: argparse.Namespace) -> int:
    """`calibrate-images --height-data FILE [--pitch-um P] --coupon C.lsp --out DIR`: a height export read on its own,
    with its own scale (the pitch from its header, or --pitch-um; never guessed)."""
    from .calib_images import load_feature_map
    from .calib_images.heightdata import calibrate_height_export
    src = Path(a.height_data)
    if not src.is_file():
        raise CliError(f"{src}: no such height export")
    if a.coupon and a.design:
        raise CliError("give --coupon COUPON.lsp or --design auto, not both")
    out = Path(a.out)
    if out.resolve() == src.resolve().parent or src.resolve().parent in out.resolve().parents:
        raise CliError(f"--out {out} is inside the export's folder {src.parent} — choose a processed folder beside it")
    try:
        fm = load_feature_map(a.coupon or a.design or "auto")
        res = calibrate_height_export(src, fm, out, pitch_um=getattr(a, "pitch_um", None), overwrite=a.overwrite)
    except FileExistsError as e:
        raise CliError(f"{e} (add --overwrite)") from e
    except (OSError, ValueError, KeyError) as e:
        raise CliError(str(e)) from e
    hm = res["height_map"]
    print(f"{src.name}: height data read on its own, {hm.z_um.shape[1]} × {hm.z_um.shape[0]} samples, "
          f"{hm.pitch_um[0]:.6g} µm per sample" + ("; MIRRORED (measured on the mirrored copy)" if res["mirrored"] else ""))
    for n in res["notes"]:
        print(f"  {n}")
    ms = res["measurements"]
    print(f"{len(ms)} measurements (ours): {sum(1 for m in ms if m.is_accepted)} accepted")
    if res["csv"] is None:
        raise CliError("the design was not found on the height map — " + "; ".join(res["notes"][-2:]))
    print(f"wrote {res['csv']}, {len(res['overlays'])} overlay(s), {res['provenance']}; review the sheet, then "
          f"`{_prog()} calibrate-fit {res['csv']}`")
    return 0


def _calibrate_one(a: argparse.Namespace) -> int:
    """`calibrate-images --one IMAGE --z-range LO,HI [--height-data FILE] --out DIR` (v1.2)."""
    from .calib_images import calibrate_one_image, load_feature_map
    img = Path(a.one)
    if not img.is_file():
        raise CliError(f"{img}: no such image")
    if a.images:
        raise CliError("--one takes one image: give it as --one IMAGE and no other images")
    z = None
    if a.z_range:
        try:
            z = tuple(float(x) for x in a.z_range.replace(";", ",").split(","))
            assert len(z) == 2 and z[1] > z[0]
        except (ValueError, AssertionError):
            raise CliError(f"--z-range {a.z_range!r}: two numbers, bottom,top (µm), e.g. 0,340") from None
    if z is None and not a.height_data:
        raise CliError("--one needs the colour bar's range (--z-range LO,HI, typed from the bar's labels) or a height "
                       "export (--height-data FILE)")
    if a.coupon and a.design:
        raise CliError("give --coupon COUPON.lsp or --design auto, not both")
    out = Path(a.out)
    try:
        fm = load_feature_map(a.coupon or a.design or "auto")
        res = calibrate_one_image(img, None, z_range_um=z, height_data=a.height_data, um_per_px=a.um_per_px,
                                  out_dir=out, overwrite=a.overwrite, feature_map=fm)
    except FileExistsError as e:
        raise CliError(f"{e} (add --overwrite)") from e
    except (OSError, ValueError, KeyError) as e:
        raise CliError(str(e)) from e
    sc = res["scale"]
    print(f"{img.name}: one whole-coupon image; "
          + (f"{sc.um_per_px:.4g} µm/px ({res['scale_source']})" if sc else "no scale")
          + (f"; rotation {res['rotation_deg']:+.2f}°" if res["rotation_deg"] is not None else "")
          + ("; MIRRORED (measured on the mirrored copy)" if res["mirrored"] else "")
          + (f"; heights from {res['heights_from']}" if res["heights_from"] else "; no heights"))
    for n in res["notes"]:
        print(f"  {n}")
    ms = res["measurements"]
    acc = sum(1 for m in ms if m.is_accepted)
    print(f"{len(ms)} measurements (ours): {acc} accepted, {len(res['low_confidence'])} low-confidence (listed for an "
          "optional zoomed image, not in 'measured')")
    for r in res["low_confidence"][:12]:
        print(f"  low: {r['feature_id']} {r['measure']} (confidence {r['confidence']:.2f}) — {r['zoom']}")
    if res["csv"]:
        print(f"wrote {res['csv']}, {len(res['overlays'])} overlay(s), {res['provenance']}; review the sheet, then "
              f"`{_prog()} calibrate-fit {res['csv']}`")
        return 0
    raise CliError("the coupon was not found in the image — " + "; ".join(res["notes"]))


def _calibrate_overlay(a: argparse.Namespace) -> int:
    """`calibrate-images --overlay IMAGE --plan DESIGN.lsp [--um-per-px X | --bar-um L] --out DIR`: a top view of
    any print registered on its design by the design's own spacing; the differences per feature (found / missing,
    offset, width against the drawn bead and the arc diameter, trail along a lean), extras, an overlay picture."""
    from .calib_images.overlay import as_printed_overlay, summary_lines, write_overlay
    img = Path(a.overlay)
    if not img.is_file():
        raise CliError(f"{img}: no such image")
    if a.images or getattr(a, "one", None):
        raise CliError("--overlay takes one image: give it as --overlay IMAGE and no other images")
    given = [x for x in (a.plan, a.coupon, a.design) if x]
    if len(given) != 1:
        raise CliError("--overlay needs the design that was printed: --plan DESIGN.lsp (any .lsp the program wrote, "
                       "or a feature-map .json), or --coupon COUPON.lsp, or --design auto|joint — one of them")
    if a.um_per_px is not None and a.bar_um is not None:
        raise CliError("give --um-per-px or --bar-um, not both")
    if a.max_rotation is not None and not 0 <= a.max_rotation <= 180:
        raise CliError(f"--max-rotation {a.max_rotation:g}: between 0 and 180 degrees")
    if a.copies is not None and a.copies < 1:
        raise CliError("--copies: at least 1")
    out = Path(a.out)
    o, ip = out.resolve(), img.resolve().parent
    if o == ip or ip in o.parents:
        raise CliError(f"--out {out} is inside the image folder {img.parent} — choose a processed folder beside it")
    try:
        res = as_printed_overlay(img, given[0], profile=a.nozzle, um_per_px=a.um_per_px, bar_um=a.bar_um,
                                 max_rotation_deg=180.0 if a.max_rotation is None else a.max_rotation,
                                 max_copies=4 if a.copies is None else a.copies)
    except (OSError, ValueError, KeyError) as e:
        raise CliError(str(e)) from e
    for line in summary_lines(res):
        print(line)
    if not res.registered:
        raise CliError("the design was not found in the image — nothing was written")
    try:
        paths = write_overlay(res, out, overwrite=a.overwrite)
    except FileExistsError as e:
        raise CliError(f"{e} (add --overwrite)") from e
    except ValueError as e:
        raise CliError(str(e)) from e
    print(f"wrote {paths['png']}, {paths['csv']}, {paths['summary']}, {paths['provenance']}")
    return 0


def _calibrate_images_parser(sub) -> None:
    p = sub.add_parser("calibrate-images", help="photos (optical / Keyence / SEM) of a printed coupon → its filled "
                                                "measurement sheet + overlays + provenance (v1.1)")
    p.add_argument("images", nargs="*", help="image files or folders (read only; never modified)")
    p.add_argument("--one", metavar="IMAGE", help="v1.2: calibrate from ONE whole-coupon Keyence colour-map image "
                                                  "(needs --z-range, or --height-data); widths, gaps and pads from the "
                                                  "image, heights from the colour bar or the export")
    p.add_argument("--z-range", metavar="LO,HI", dest="z_range",
                   help="with --one: the colour bar's bottom and top labels in µm, e.g. 0,340 (typed: no OCR)")
    p.add_argument("--height-data", metavar="FILE", dest="height_data",
                   help="with --one: the Keyence height export (.csv / .tsv / .xlsx, a grid of z in µm); replaces the "
                        "colour reading. Alone (no image): the export read with its own scale (the pitch from its "
                        "header, or --pitch-um) and measured on the design")
    p.add_argument("--pitch-um", type=float, dest="pitch_um",
                   help="with --height-data alone: the export's sample pitch (µm per sample) when its header does not "
                        "give it (a scale is never guessed)")
    p.add_argument("--um-per-px", type=float, dest="um_per_px",
                   help="with --one: µm per pixel if you know it (else the image's metadata, else the coupon's own "
                        "layout gives it)")
    p.add_argument("--overlay", metavar="IMAGE",
                   help="a top view of ANY print against the design that was printed (--plan): registered by the "
                        "design's own spacing; the differences per feature (found / missing, offset, width against "
                        "the drawn bead, trail along a lean), extras, an overlay picture")
    p.add_argument("--plan", metavar="DESIGN",
                   help="with --overlay: the design that was printed — a .lsp the program wrote (or a feature-map "
                        ".json)")
    p.add_argument("--nozzle", type=_nozzle_key, default=None, choices=list(NOZZLE_PRESETS) or None,
                   help="with --overlay: the preset whose bead width by layers the listing compares with (default: "
                        "the preset the .lsp names)")
    p.add_argument("--max-rotation", type=float, dest="max_rotation", metavar="DEG",
                   help="with --overlay: search the image's rotation within ± this many degrees (default 180)")
    p.add_argument("--copies", type=int, metavar="N",
                   help="with --overlay: look for at most this many copies of the design in the image (default 4)")
    p.add_argument("--coupon", help="the coupon .lsp that was printed (its feature map)")
    p.add_argument("--design", choices=("auto", "joint"),
                   help="no .lsp: today's coupon layout (auto) or the joint coupon (joint)")
    p.add_argument("--scale", choices=("auto", "bar", "pitch", "meta"), default="auto",
                   help="µm per pixel from the scale bar (two clicks + its length, in --anchors or --bar-um), the "
                        "coupon's own known spacing (pitch), or SEM metadata (meta); auto = meta, else the spec's")
    p.add_argument("--anchors", help="JSON: per image file name the view, scale bar, anchors, features, height-map "
                                     "range (docs/CALIBRATION_IMAGES.md §3)")
    p.add_argument("--bar-um", type=float, dest="bar_um",
                   help="the scale bar's length (µm) for every image without its own scale (the bar is found)")
    p.add_argument("--classify", action="store_true",
                   help="also write a proposed image → feature mapping (proposed_image_mapping.json) to --out")
    p.add_argument("--tilt", action="store_true",
                   help="the images are tilt views (seen from above at a tilt): each column's rise and lean with a "
                        "spread, the tilt solved from the design's grid (--coupon: a coupon or any .lsp with drop "
                        "columns); points from --picks, or detected from three base anchors in --anchors")
    p.add_argument("--picks", metavar="CSV",
                   help="with --tilt: picked points, one row per column: feature id (or column + row), base x y, tip "
                        "x y in pixels; an image column says which image")
    p.add_argument("--detect", action="store_true",
                   help="with --tilt: also find bases and tips on the images (beside the picks: how far apart they are)")
    p.add_argument("--out", required=True, help="output folder (a processed folder; never the image folder)")
    p.add_argument("--overwrite", action="store_true", help="replace an existing measurements.csv in --out")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_calibrate_images)


# --------------------------------------------------------------------------- #
# v1.1 Phase 4: batch — slice / optimize a folder or list of STLs (docs/BATCH.md)
# --------------------------------------------------------------------------- #
def cmd_batch(a: argparse.Namespace) -> int:
    """Every file its own job (a subprocess of this CLI), one at a time by default; resumable; batch_summary.csv +
    .html in --out; per-file outputs only with --export.  Exit 0 = every file ran with no FAIL verdict, 1 = a file
    did not run (error / timeout / crash) or a verdict is FAIL, 2 = bad input or cancelled."""
    from .batch import BatchError, BatchSpec, collect_inputs, report_lines, run_batch
    nozzle = a.nozzle if a.nozzle is not None else a.preset_alias
    if a.nozzle is not None and a.preset_alias is not None and a.nozzle != a.preset_alias:
        raise CliError(f"--nozzle {a.nozzle} and --preset {a.preset_alias}: give one preset")
    if getattr(a, "deposit_from_bead_width", False):
        raise CliError("batch does not pass --deposit-from-bead-width on to its jobs: run slice or optimize with it "
                       "for each file")
    if getattr(a, "width_by_layers_in_checks", False):
        raise CliError("batch does not pass --width-by-layers-in-checks on to its jobs: run slice or optimize with it "
                       "for each file")
    if getattr(a, "growth_margin", None):
        raise CliError("batch does not pass --growth-margin on to its jobs: run slice or optimize with it for each file")
    if not getattr(a, "short_stroke_check", True):
        raise CliError("batch does not pass --no-short-stroke-check on to its jobs: run slice or optimize with it for "
                       "each file")
    prof = {"nozzle": nozzle}
    for dest in ("droplet", "layer", "crit", "min_trace", "clearance", "leaning_clearance", "pillar_max", "speed",
                 "focus", "sweep", "pillar_drop", "wall_layer", "fill_layer", "lean_step", "rapid", "shutter_s"):
        v = getattr(a, dest, None)
        if v is not None:
            prof[dest] = v
    size = {k: getattr(a, k) for k in ("max_width", "max_height", "max_depth", "height", "scale")
            if getattr(a, k) is not None}
    if a.separate_height:
        size["separate_height"] = True
    if a.auto_scale:
        size["auto_scale"] = True
    spec = BatchSpec(mode=a.mode, intent=a.intent, profile=prof, size=size, export=bool(a.export),
                     timeout_s=(None if a.timeout == 0 else a.timeout), jobs=a.jobs)
    try:
        inputs, notes = collect_inputs(a.inputs)
    except BatchError as e:
        raise CliError(str(e)) from e

    def show(ev: dict) -> None:
        k, i, n = ev.get("kind"), ev.get("index"), ev.get("total")
        name = Path(ev.get("file") or "").name
        if k == "start":
            print(f"batch: {n} file(s); {ev.get('message')}", file=sys.stderr)
            for note in ev.get("notes") or []:
                print(f"  note: {note}", file=sys.stderr)
        elif k == "skip":
            print(f"[{i}/{n}] {name}: {ev.get('status')} — {ev.get('message')}")
        elif k == "job_start":
            print(f"[{i}/{n}] {name}: running …", file=sys.stderr, flush=True)
        elif k == "job_progress" and a.verbose:
            print(f"[{i}/{n}] {name}: {ev.get('message')}", file=sys.stderr, flush=True)
        elif k == "job_done":
            print(f"[{i}/{n}] {name}: {ev.get('status')} — {ev.get('message')} ({ev.get('seconds', 0):.0f} s)",
                  flush=True)

    for note in notes:
        print(f"note: {note}", file=sys.stderr)
    try:
        rep = run_batch(spec, inputs, Path(a.out), given=a.inputs, force=bool(a.force), progress=show)
    except BatchError as e:
        raise CliError(str(e)) from e
    for line in report_lines(rep):
        print(line)
    if rep.cancelled:
        print("error: cancelled — the finished files are kept; run the same command again to resume",
              file=sys.stderr)
        return 2
    jobs = rep.state["jobs"].values()
    bad = [j for j in jobs if j.get("status") in ("error", "timeout", "crashed")]
    fails = [j for j in jobs if str((j.get("result") or {}).get("verdict", "")).startswith("FAIL")]
    return 1 if bad or fails else 0


def _batch_parser(sub) -> None:
    from .batch import DEFAULT_TIMEOUT_S
    p = sub.add_parser("batch", help="slice or optimize a folder / list of STLs with one profile and size: each file "
                                     "in its own process, resumable, batch_summary.csv + .html (v1.1)")
    p.add_argument("inputs", nargs="+", help="STL (mesh) files and/or folders (a folder: its mesh files, not its "
                                             "sub-folders); never written to")
    p.add_argument("--mode", choices=("slice", "optimize"), default="slice", help="slice (default) or optimize")
    p.add_argument("--intent", default=None,
                   help="optimize: the intent, as `optimize --intent` takes it (this build: solid | preserve)")
    p.add_argument("--preset", type=_nozzle_key, dest="preset_alias", default=None,
                   help="the same as --nozzle (the optimizer's name for it)")
    _profile_args(p)
    g = p.add_argument_group("size (the same for every file)")
    g.add_argument("--max-width", type=float, dest="max_width", metavar="UM", help="no wider (X) than this (µm)")
    g.add_argument("--max-depth", type=float, dest="max_depth", metavar="UM", help="no deeper (Y) than this (µm)")
    g.add_argument("--max-height", type=float, dest="max_height", metavar="UM",
                   help="no taller than this (µm); optimize: its target height")
    g.add_argument("--separate-height", action="store_true", dest="separate_height",
                   help="slice: flat parts get their own Z factor (as `slice`)")
    g.add_argument("--auto-scale", action="store_true", dest="auto_scale",
                   help="slice: the suggested (minimum printable) scale of each file")
    g.add_argument("--height", type=float, help="slice: scale each model to this height µm; optimize: target height")
    g.add_argument("--scale", type=float, help="slice: uniform scale factor")
    p.add_argument("--export", action="store_true",
                   help="also keep each file's usual outputs (+ its pending print record) in <out>/<file>/ — "
                        "without it nothing per file is written")
    p.add_argument("--force", action="store_true", help="run every file again (default: skip the finished ones)")
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, metavar="S",
                   help=f"per-job time limit, s (default {DEFAULT_TIMEOUT_S:g} [ASSUMED]; 0 = none)")
    p.add_argument("--jobs", type=int, default=1, help="jobs at a time (default 1: the optimizer uses the CPUs)")
    p.add_argument("--out", required=True, help="output folder: batch_state.json, batch_summary.csv / .html "
                                                "(never an input folder)")
    p.add_argument("-v", "--verbose", action="store_true", help="also print each job's progress lines")
    p.set_defaults(func=cmd_batch)


# --------------------------------------------------------------------------- #
# v1.1 Phase 4: records — append a print to the registry/prints.csv (docs/RECORDS.md)
# --------------------------------------------------------------------------- #
def cmd_records_log(a: argparse.Namespace) -> int:
    """Show the row, ask y/N on stdin, append ONE row (never edits a row).  Exit 0 appended, 1 declined, 2 bad
    input."""
    from . import records as R
    try:
        rec = R.load_pending(a.from_)
        R.apply_sets(rec, a.set or [])
        outcome = R.load_outcome(a.outcome) if a.outcome else None
        ink_ids = R.read_ink_ids(a.inks) if a.inks else None
        if rec.get("logged"):
            last = rec["logged"][-1]
            print(f"note: this export was logged before as {last.get('print_id')} ({last.get('at')}); this adds "
                  "another print of it", file=sys.stderr)
        exp_date = (rec.get("created") or "")[:10]
        if rec["row"].get("date") == exp_date and exp_date != datetime.now().astimezone().date().isoformat():
            print(f"note: date {exp_date} is the export date — if the print was on another day, add --set "
                  "date=YYYY-MM-DD (the print_id follows the date)", file=sys.stderr)
        res = R.append_print(Path(a.csv), rec, confirm=True, outcome=outcome, ink_ids=ink_ids)
    except R.RecordError as e:
        raise CliError(str(e)) from e
    if res is None:
        print("not logged — nothing written")
        return 1
    R.mark_logged(rec, res)
    print(f"logged {res.print_id} → {res.csv_path} (row {res.rows_before + 1}; the {res.rows_before} row(s) before "
          "it are unchanged)" + (f"; outcome {res.outcome_path}" if res.outcome_path else ""))
    return 0


def cmd_records_list(a: argparse.Namespace) -> int:
    from . import records as R
    try:
        rows = R.read_prints(Path(a.csv))
    except R.RecordError as e:
        raise CliError(str(e)) from e
    if a.json:
        print(json.dumps(rows, indent=1, ensure_ascii=False))
        return 0
    if not rows:
        print(f"{a.csv}: no prints logged yet (header only)")
        return 0
    cols = ("print_id", "date", "lab_name", "ink_id", "nozzle_diameter_um", "layers", "lisp_script")
    w = {c: max(len(c), *(len(r.get(c, "")) for r in rows)) for c in cols}
    print("  ".join(c.ljust(w[c]) for c in cols) + "  focusing ratio (computed)")
    for r in rows:
        fr = R.focusing_ratio(r)
        print("  ".join((r.get(c) or "—").ljust(w[c]) for c in cols) + "  " + ("—" if fr is None else f"{fr:.3g}"))
    print(f"{len(rows)} print(s)")
    return 0


def _records_parser(sub) -> None:
    r = sub.add_parser("records", help="print records: append a print to registry/prints.csv (after you confirm) or "
                                       "list them (v1.1)")
    rs = r.add_subparsers(dest="records_cmd", required=True)
    lg = rs.add_parser("log", help="log a print from its export's <name>.print_record.json: shows the row, asks y/N, "
                                   "appends one row (existing rows are never edited)")
    lg.add_argument("--csv", required=True, help="your registry/prints.csv (the header must match exactly)")
    lg.add_argument("--from", dest="from_", required=True, metavar="RECORD",
                    help="the <name>.print_record.json written next to the exported .lsp")
    lg.add_argument("--set", action="append", metavar="FIELD=VALUE",
                    help="a value from this print (repeatable), e.g. --set sheath_flow_sccm=40 --set ink_id=LFP-INK-8-"
                         "2026-09-20 --set date=2026-11-05; empty fields stay empty; notes=… is your note")
    lg.add_argument("--outcome", metavar="JSON",
                    help="the print's outcome (features pass / fail, image paths, photo calibration, notes) → "
                         "<print_id>.outcome.json next to the export, summarised in the row's notes")
    lg.add_argument("--inks", metavar="CSV", help="inks.csv to check ink_id against (default: next to --csv)")
    lg.add_argument("-v", "--verbose", action="store_true")
    lg.set_defaults(func=cmd_records_log)
    ls = rs.add_parser("list", help="list the logged prints (with the focusing ratio computed from the flows)")
    ls.add_argument("--csv", required=True, help="registry/prints.csv")
    ls.add_argument("--json", action="store_true", help="print the rows as JSON")
    ls.add_argument("-v", "--verbose", action="store_true")
    ls.set_defaults(func=cmd_records_list)


def build_parser(prog: Optional[str] = None) -> argparse.ArgumentParser:
    """`prog` defaults to 'ajslice' under the console script, else 'python3 -m ajslice.cli'."""
    ap = argparse.ArgumentParser(prog=prog or _prog(), description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("params", help="print the ProcessProfile as JSON")
    _profile_args(p)
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_params)

    g = sub.add_parser("gen", help="parametric structures → .lsp (+bands/run sheet/json)")
    gs = g.add_subparsers(dest="shape", required=True)
    pad = gs.add_parser("pad", help="2D circular pad: outline + spiral fill")
    pad.add_argument("--dia", type=float, required=True, help="diameter mm")
    pad.add_argument("--pitch", default="auto", metavar="auto|group|UM",
                     help="spiral pitch: auto = dense in the coverage model (default, v1.0): rotated layers (v1.1 "
                          "default) are each a 1-layer bead, so the 1-layer bead x (1 - overlap); with --rotate 0 the "
                          "bead at --layers stacked copies; group = 100 µm/rev (the group's pad PRG, v0.1–v0.8); or "
                          "µm/rev")
    pad.add_argument("--step", type=float, default=3.0, help="spiral segment deg (3)")
    from .generators import PAD_ROTATE_DEFAULT_DEG as _PAD_ROTATE_DEG      # v1.1 A5
    pad.add_argument("--layers", type=int, default=None,
                     help="layer count (v1.1; the same as --passes; default 8) — the header and the console say how "
                          "tall that is at the layer height")
    pad.add_argument("--rotate", type=float, default=_PAD_ROTATE_DEG, metavar="DEG",
                     help="rotate layer n's spiral and outline start by n x DEG, so the shutter on/off points never "
                          "stack (default the golden angle %.1f [ASSUMED]); 0 = v1.0 (one layer + copy "
                          "passes in place, the group's Pad_2D_4mm_x8)" % _PAD_ROTATE_DEG)
    wavy = gs.add_parser("wavy", help="wavy wall: semicircle-chain rows in a circle")
    wavy.add_argument("--dia", type=float, required=True, help="diameter mm")
    wavy.add_argument("--spacing", type=float, default=175.0, help="row spacing µm (175)")
    wavy.add_argument("--xstep", type=float, default=100.0, help="semicircle x-step µm (100)")
    wavy.add_argument("--trim", action=argparse.BooleanOptionalAction, default=True,
                      help="cut every row at the electrode circle inset by half a line width, like AutoCAD's trim "
                           "(default, v1.0); --no-trim = the v0.1–v0.8 rows (the colleague's PRG)")
    wavy.add_argument("--layers", type=int, default=None, help="layer count (v1.1; the same as --passes; default 20)")
    wavy.add_argument("--rotate", type=float, default=0.0, metavar="DEG",
                      help="turn layer n's rows by n x DEG about the centre (default 0: the wall stacks on its own "
                           "path; any other value moves the wall layer by layer — a trial, v1.1)")
    wavy.add_argument("--phase", type=float, default=0.0, metavar="DEG",
                      help="slide layer n's waves along their rows by n x DEG of the wave period (default 0; needs "
                           "--trim; moves the wall layer by layer — a trial, v1.1)")
    grid = gs.add_parser("grid", help="pillar grid: one Arc per layer, k global")
    grid.add_argument("--angles", help="per-column lean angles deg from the substrate, e.g. 90,80,70,60,50")
    grid.add_argument("--dx", help="per-column drift µm/layer (alternative to --angles)")
    grid.add_argument("--radii", help="per-column arc radius µm (default half the arc diameter)")
    grid.add_argument("--rows", type=int, default=4)
    grid.add_argument("--cell", type=float, default=500.0, help="cell pitch µm (500)")
    grid.add_argument("--layers", type=int, default=200)
    grid.add_argument("--cal-box", action="store_true", dest="cal_box", help="add the 10 mm cal square")
    for sp in (wavy, grid):                            # v1.2: base pad under every parametric study
        sp.add_argument("--base-pad", type=int, nargs="?", const=4, default=None, dest="base_pad", metavar="N",
                        help="a circular 2D pad of N layers (4) under the design; the design starts on layer N")
    for sp in (pad, wavy, grid):
        sp.add_argument("--reference-set", action="store_true", dest="reference_set", default=argparse.SUPPRESS,
                        help=REFERENCE_SET_HELP)
        sp.add_argument("--order", choices=("rows", "nearest", "chain"), default="rows",
                        help="print order within a layer: rows = as the group's known-good files (default); nearest / "
                             "chain = less travel (v0.7)")
        _start_args(sp)
        _profile_args(sp); _output_args(sp); _band_args(sp)
        sp.set_defaults(func=cmd_gen)
    cp = gs.add_parser("coupon", help="calibration coupon for your ink: lines, wall / pillar / pad ladders, gap comb, "
                                      "angle sweep; v1.6: ledges, Arc stroke row, wall ladder by layers, tall gap comb "
                                      "(+ measurement sheet CSV + feature map PNG)")
    cp.add_argument("--walls", help="wall ladder, layers per wall (10,25,50,100)")
    cp.add_argument("--pillars", help="pillar ladder, drops per pillar (25,50,100,200)")
    cp.add_argument("--reps", type=int, help="pillars per drop count (1)")
    cp.add_argument("--pads", help="pad ladder, layers per Ø0.4 mm spiral pad (4,8,16)")
    cp.add_argument("--gaps", help="gap comb, edge gaps µm (30,45,60,70,80,90,105,120)")
    cp.add_argument("--gap-layers", type=int, dest="gap_layers", help="gap comb layers (10)")
    cp.add_argument("--angles", help="angle sweep, degrees from the substrate (80,70,60,55,50,40,30; the pillar with "
                                     "the sweep's height is the 90° reference)")
    cp.add_argument("--angle-layers", type=int, dest="angle_layers", help="angle sweep layers (100)")
    cp.add_argument("--order", choices=("nearest", "chain", "rows"), default="nearest",
                    help="print order within a layer (nearest, default)")
    _start_args(cp)
    # v1.6: the new rows
    cp.add_argument("--ledges", help="ledge row, juts µm (default: 0.84/1.68/2.94/4.2/6.3/8.4 × the allowed step — "
                                     "2,4,7,10,15,20 at 40° and 2 µm layers)")
    cp.add_argument("--tall-gaps", dest="tall_gaps", help="tall gap comb (50 layers), edge gaps µm (default: 1/1.5/2/2.5 "
                                                          "× the clearance — 60,90,120,150 at preset 300)")
    cp.add_argument("--v15", action="store_true", help="the 1.5 coupon: without the v1.6 rows (ledges, Arc stroke, "
                                                       "wall ladder by layers, tall gap comb)")
    # coupon revision 2's options are left out of the namespace unless given (argparse.SUPPRESS), so a coupon made
    # without them records the same arguments in its provenance file as before
    cp.add_argument("--revision", type=int, choices=(1, 2), default=argparse.SUPPRESS,
                    help="coupon revision: 1 = as before (default); 2 = a "
                    "short-stroke ladder (one-trace walls 100-600 µm long), more layers on the lines (3), the shortest "
                    "wall (20) and pillar (50 drops), and the angle sweep as lean steps per layer with a vertical "
                    "column in every row")
    cp.add_argument("--strokes", default=argparse.SUPPRESS,
                    help="revision 2: short-stroke ladder, wall lengths µm (100,150,200,300,400,600)")
    cp.add_argument("--steps", default=argparse.SUPPRESS,
                    help="revision 2: lean steps, µm per layer (default: 0.5/1/1.5/2/3 × the preset's lean limit — "
                         "1.19,2.38,3.58,4.77,7.15 at 40° and 2 µm layers)")
    cp.add_argument("--sweep-rows", type=int, dest="sweep_rows", default=argparse.SUPPRESS,
                    help="revision 2: rows the lean steps are dealt to, each with its own vertical column (2)")
    _profile_args(cp); _output_args(cp); _band_args(cp)
    cp.set_defaults(func=cmd_gen_coupon)
    _joint_coupon_parser(gs)                                                # v1.0 B4
    _lattice_parser(gs)                                                     # v1.1 Phase 2 L
    cf = sub.add_parser("calibrate-fit", help="filled coupon measurement sheet → fitted values (+ --out preset table)")
    cf.add_argument("sheet", help="the filled <name>_measurements.csv")
    cf.add_argument("--base", type=_nozzle_key, default=300, help="preset the measured entry starts from (300)")
    cf.add_argument("--id", default="300-measured", help="id of the measured preset (e.g. 300-LFP-INK-8)")
    cf.add_argument("--ink", help="ink name recorded in the preset's notes")
    cf.add_argument("--layer-from", dest="layer_from", default="pillars",
                    help="layer height from pillars (default since v0.7) | walls | pads; the other two become the "
                         "per-type rates")
    cf.add_argument("--out", help="write the preset table (all presets + yours) to this JSON")
    cf.add_argument("--overwrite", action="store_true")
    cf.set_defaults(func=cmd_calibrate_fit)
    _calibrate_images_parser(sub)                                           # v1.1 Phase 2

    p = sub.add_parser("slice", help="STL (any mesh trimesh reads) → pipeline → .lsp (+bands/run sheet/json)")
    p.add_argument("stl")
    p.add_argument("--height", type=float, help="scale model to this height µm")
    p.add_argument("--scale", type=float, help="uniform scale factor (alternative to --height)")
    p.add_argument("--z0", type=float, default=None, help="first slice height µm (default: mesh base)")
    p.add_argument("--fill", default="auto", choices=("auto", "raster", "spiral", "none"))
    p.add_argument("--no-center", action="store_true", dest="no_center")
    p.add_argument("--cal-box", action="store_true", dest="cal_box", help="add the 10 mm cal square")
    p.add_argument("--reference-set", action="store_true", dest="reference_set", default=argparse.SUPPRESS,
                   help=REFERENCE_SET_HELP)          # (SUPPRESS: off, the recorded arguments are as before)
    _v03_args(p)
    p.add_argument("--yes", action="store_true",
                   help=f"slice even above the confirmation limits ({LAYER_CONFIRM:,} layers or an estimated "
                        f"{SECONDS_CONFIRM:g} s; without --yes the run stops with exit 2 and the estimate)")
    p.add_argument("--auto-scale", action="store_true", dest="auto_scale",
                   help="no --height/--scale: use the suggested scale (minimum printable scale, ≥ 95 %% of the "
                        "contour area survives the min trace)")
    p.add_argument("--orient", choices=("as-loaded", "best"), default="as-loaded", help=ORIENT_HELP)   # v1.6
    p.add_argument("--deposit-support", action="store_true", dest="deposit_support", default=argparse.SUPPRESS,
                   help=DEPOSIT_SUPPORT_HELP)       # (SUPPRESS: off, the run's recorded arguments are as before)
    p.add_argument("--deposit-support-fast", action="store_true", dest="deposit_support_fast",
                   default=argparse.SUPPRESS, help=DEPOSIT_FAST_HELP)
    _fit_args(p)
    _profile_args(p); _output_args(p); _band_args(p)
    p.set_defaults(func=cmd_slice)

    p = sub.add_parser("multi", help="multi-material: by height (--segments; one .lsp per segment, AJ-MM1) or by body "
                                     "(--bodies; one .lsp per ink run in order, AJ-MM2) + run sheet + "
                                     "multimat_summary.json")
    p.add_argument("stl")
    p.add_argument("--segments", default=None,
                   help="BY HEIGHT: from the plate up: <profile>:<layers | <x>um | top>,… — profile = a preset id (e.g. "
                        "300-NMC) or <fitted table.json>#<id>; e.g. 300:20,300-LFP:top")
    p.add_argument("--list-bodies", action="store_true", dest="list_bodies",
                   help="BY BODY: write the bodies' table and a numbered picture (top and side view) and stop")
    p.add_argument("--bodies", default=None,
                   help="BY BODY: <body>:<profile>,… e.g. 1:300-LFP,2:300 (numbers from --list-bodies)")
    p.add_argument("--default", default=None, help="BY BODY: the profile of every body --bodies does not name")
    p.add_argument("--move", action="append", default=None, metavar="N:DX,DY[,DZ]",
                   help="BY BODY: move body N by dx, dy µm on the plate before slicing (repeatable); dz only to set "
                        "it down on the plate")
    p.add_argument("--height", type=float, help="scale model to this height µm")
    p.add_argument("--scale", type=float, help="uniform scale factor (alternative to --height)")
    p.add_argument("--fill", default="auto", choices=("auto", "raster", "spiral", "none"))
    p.add_argument("--no-center", action="store_true", dest="no_center")
    p.add_argument("--cal-box", action="store_true", dest="cal_box", help="add the 10 mm cal square")
    p.add_argument("--reference-set", action="store_true", dest="reference_set", default=argparse.SUPPRESS,
                   help=REFERENCE_SET_HELP)
    p.add_argument("--thin", choices=("widen", "drop"), default="widen", help="as `slice --thin`")
    p.add_argument("--demo-note", dest="demo_note", default="", help="a line printed at the top of the run sheet")
    p.add_argument("--yes", action="store_true", help=f"slice even above {LAYER_CONFIRM:,} layers in all")
    _multi_value_args(p)
    _multi_slice_args(p)
    _v03_args(p); _output_args(p)
    p.set_defaults(func=cmd_multi, z0=None)

    p = sub.add_parser("explain", help="slice (nothing written) and explain why layers are flagged: what sticks out, "
                                       "where, by how much (SliceResult.explain_layer)")
    p.add_argument("stl")
    p.add_argument("--k", "--at", dest="k", action="append", default=None, metavar="K",
                   help="layer index(es) to explain: K, a list 3,8,12 or a range 30-36 (repeatable); default: the "
                        "first layer of every failure range.  (--layer stays the layer HEIGHT, as in every command)")
    p.add_argument("--max", type=int, default=10, help="with no --layer: explain at most this many ranges (10)")
    p.add_argument("--json", action="store_true", help="also print the explanations as JSON (µm)")
    p.add_argument("--geometry", action="store_true", help="with --json: include the section / spot polygons")
    p.add_argument("--height", type=float, help="scale model to this height µm")
    p.add_argument("--scale", type=float, help="uniform scale factor (alternative to --height)")
    p.add_argument("--z0", type=float, default=None, help="first slice height µm (default: mesh base)")
    p.add_argument("--fill", default="auto", choices=("auto", "raster", "spiral", "none"))
    p.add_argument("--no-center", action="store_true", dest="no_center")
    p.add_argument("--passes", type=int, help="override repeat passes")
    p.add_argument("--yes", action="store_true", help="slice even above the confirmation limits")
    p.add_argument("--auto-scale", action="store_true", dest="auto_scale",
                   help="no --height/--scale: use the suggested scale")
    p.add_argument("--name", help="command name (only labels the slice)")
    _v03_args(p)
    _fit_args(p)
    _profile_args(p)
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_explain)

    p = sub.add_parser("review", help="slice (nothing written) and print the review counters in one line: layers "
                                      "F / W / ok, drops off the material, wider column starts, deposit ÷ design area")
    p.add_argument("stl")
    p.add_argument("--juts", action="store_true", help="also count one-layer juts of 1–3 allowed steps (slower)")
    p.add_argument("--json", action="store_true", help="also print the numbers as JSON (µm)")
    p.add_argument("--height", type=float, help="scale model to this height µm")
    p.add_argument("--scale", type=float, help="uniform scale factor (alternative to --height)")
    p.add_argument("--z0", type=float, default=None, help="first slice height µm (default: mesh base)")
    p.add_argument("--fill", default="auto", choices=("auto", "raster", "spiral", "none"))
    p.add_argument("--no-center", action="store_true", dest="no_center")
    p.add_argument("--passes", type=int, help="override repeat passes")
    p.add_argument("--yes", action="store_true", help="slice even above the confirmation limits")
    p.add_argument("--auto-scale", action="store_true", dest="auto_scale",
                   help="no --height/--scale: use the suggested scale")
    p.add_argument("--name", help="command name (only labels the slice)")
    _v03_args(p)
    _fit_args(p)
    _profile_args(p)
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_review)

    _coverage_parser(sub)                                                   # v1.0 B2

    p = sub.add_parser("estimate", help="layers, height and estimated time + the scale suggestion, without slicing")
    p.add_argument("stl")
    p.add_argument("--height", type=float, help="scale model to this height µm")
    p.add_argument("--scale", type=float, help="uniform scale factor (alternative to --height)")
    p.add_argument("--survive", type=float, default=0.95, help="suggestion: surviving contour-area fraction (0.95)")
    p.add_argument("--json", action="store_true", help="also print the estimate and suggestion as JSON")
    p.add_argument("--orient", choices=("as-loaded", "best"), default="as-loaded",                    # v1.6
                   help="the line 'Turned …' or 'No better way up found' is always printed; best also estimates the "
                        "turned model. " + ORIENT_HELP)
    _v03_args(p)
    _fit_args(p)
    _profile_args(p)
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_estimate)

    p = sub.add_parser("min-scale", help="smallest scale at which ≥ --survive of contour area survives the min trace")
    p.add_argument("stl")
    p.add_argument("--survive", type=float, default=0.95, help="surviving contour-area fraction (0.95)")
    _profile_args(p)
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_min_scale)

    p = sub.add_parser("prg-check", help="parse a VMTools .prg and compare with the .lsp header's prediction")
    p.add_argument("prg")
    p.add_argument("--expect", type=int, help="predicted feature count from the .lsp header (geometry only)")
    p.add_argument("--cal-box-kept", action="store_true", dest="cal_box_kept",
                   help="the design has the calibration box (--cal-box): it prints, so expect exactly 1 more feature "
                        "(its text does not print; M7)")
    p.add_argument("--out", default=None, help="with --name: write <name>_prgstats.json here")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--name")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_prg_check)
    _optimize_parser(sub)                        # v1.0: `optimize` — its own block above
    _batch_parser(sub)                           # v1.1 Phase 4: `batch` — its own block above
    _records_parser(sub)                         # v1.1 Phase 4: `records` — its own block above
    _baseline_parser(sub)
    _inks_parser(sub)
    _runs_parser(sub)
    return ap


def _baseline_parser(sub) -> None:
    """`baseline record | diff`: what this version does on a set of models, and what changed between two records
    (ajslice/baseline.py). A developer's regression check; it writes only under its own --out."""
    from .baseline import build_parser as build
    build(sub.add_parser("baseline", help="record what this version does on a set of models, or diff two such "
                                          "records (the regression check between versions)"))


def _inks_parser(sub) -> None:
    """`inks list | show <id>`: the ink records (built-in and the user's), read only (ajslice/inks.py)."""
    from .inks import build_parser as build
    build(sub)


def _runs_parser(sub) -> None:
    """`runs store | list | fit`: a run record per print and a preset fitted over runs (ajslice/runs.py)."""
    from .runs import build_parser as build
    build(sub)


def _break_cancels() -> None:
    """Windows: Ctrl+Break (and the CTRL_BREAK_EVENT a parent sends) cancels like Ctrl+C — stop, write nothing —
    instead of Python's default of ending the process on the spot (a half-written output folder).  No-op elsewhere
    and off the main thread."""
    import signal
    if sys.platform != "win32" or not hasattr(signal, "SIGBREAK"):
        return

    def _raise(signum, frame):
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGBREAK, _raise)
    except ValueError:                                   # not the main thread (embedded use)
        pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    _break_cancels()
    prog = _prog()
    a = build_parser(prog).parse_args(argv)
    a._argv = argv
    a._prog = prog
    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("ajslice").setLevel(logging.INFO if getattr(a, "verbose", False) else logging.WARNING)
    try:
        return int(a.func(a) or 0)
    except CliError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except (Cancelled, KeyboardInterrupt):
        print("error: cancelled — nothing was written", file=sys.stderr)
        return 2
    except PresetTableError as e:                # broken config/nozzles.json or $AJSLICE_NOZZLES
        hint = ("fix that file or unset AJSLICE_NOZZLES" if os.environ.get("AJSLICE_NOZZLES")
                else "the packaged config/nozzles.json is damaged — reinstall ajslice")
        print(f"error: {' '.join(str(e).split())} — {hint}", file=sys.stderr)
        return 2
    except (ValueError, FileNotFoundError, KeyError) as e:   # incl. the pipeline's unreadable-mesh ValueError
        msg = " ".join(str(e).split()) or e.__class__.__name__
        print(f"error: {msg}", file=sys.stderr)
        return 2
    except Exception as e:                       # no traceback for the user; -v shows it
        if getattr(a, "verbose", False):
            raise
        print(f"error: {e.__class__.__name__}: {e} (add -v for the traceback)", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
