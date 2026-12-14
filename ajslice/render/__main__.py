"""
python -m ajslice.render — export a render scene from an STL, and run the Blender build script.

    python -m ajslice.render export model.stl --nozzle 300 --droplet 30 --layer 2 --crit 40 --auto-scale --out DIR
        slices with the ONE pipeline (`pipeline.slice_stl`, the same flags as `ajslice slice`), then writes
        DIR/<name>_scene.json (scene_json.plan_to_scene), DIR/<name>_ghost.stl (the scaled, centred mesh the
        slicer sliced, mm; --no-ghost skips it) and DIR/<name>_scene.provenance.json.  Nothing else (no .lsp).
        Exit 0 when the scene is written — failing layers are what the render shows, not an error; 2 on bad
        input, a refused --out, or a slice above the confirmation limits without --yes (same rule as `slice`).

    python -m ajslice.render render --scene DIR/<name>_scene.json --out DIR [--blender EXE] [build-script flags]
        runs ajslice/render/blender_build.py: with --blender EXE (or $AJSLICE_BLENDER) as
        `EXE --factory-startup -b -P blender_build.py -- <flags>`; otherwise through the `bpy` module of THIS
        Python when it is installed (pip install bpy==5.2.2 — a tiny shim that sets sys.argv the way Blender
        does and runs the script).  Every flag other than --blender goes to the build script unchanged.

Units: µm at the command line (as `ajslice slice`); the scene file is in µm.  The layer height is the user's
estimate and is labelled [ASSUMED] everywhere.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

BUILD_SCRIPT = Path(__file__).resolve().with_name("blender_build.py")

#: runs a -P script through the bpy module exactly as `blender -b -P script -- args` would
BPY_SHIM = ("import runpy, sys\n"
            "script, rest = sys.argv[1], sys.argv[2:]\n"
            "sys.argv = ['blender', '--factory-startup', '-b', '-P', script, '--', *rest]\n"
            "import bpy  # noqa: F401  (the wheel's Blender)\n"
            "runpy.run_path(script, run_name='__main__')\n")


def _prog() -> str:
    return "python3 -m ajslice.render"


# --------------------------------------------------------------------------- #
# export
# --------------------------------------------------------------------------- #
def _export_parser(sub) -> None:
    from ..cli import _profile_args, _v03_args
    p = sub.add_parser("export", help="slice an STL with the pipeline and write <name>_scene.json (+ ghost STL)")
    p.add_argument("stl")
    p.add_argument("--height", type=float, help="scale model to this height µm")
    p.add_argument("--scale", type=float, help="uniform scale factor (alternative to --height)")
    p.add_argument("--auto-scale", action="store_true", dest="auto_scale",
                   help="no --height/--scale: use the suggested scale (pipeline.suggest_scale)")
    p.add_argument("--z0", type=float, default=None, help="first slice height µm (default: mesh base)")
    p.add_argument("--fill", default="auto", choices=("auto", "raster", "spiral", "none"))
    p.add_argument("--no-center", action="store_true", dest="no_center")
    p.add_argument("--passes", type=int, help="override repeat passes")
    p.add_argument("--yes", action="store_true", help="slice even above the confirmation limits (as `slice --yes`)")
    _v03_args(p)
    _profile_args(p)
    g = p.add_argument_group("output")
    g.add_argument("--out", required=True, help="output folder (must be empty unless --overwrite)")
    g.add_argument("--overwrite", action="store_true", help="allow writing into a non-empty --out")
    g.add_argument("--name", help="file stem (default: from the STL name, as `slice`)")
    g.add_argument("--no-ghost", action="store_true", dest="no_ghost", help="do not write the scaled mesh")
    g.add_argument("--no-explain", action="store_true", dest="no_explain",
                   help="do not store explain_layer() text / overhang spots (v0.4 pipeline) in the scene")
    g.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_export)


def _scale_factor(mesh, target_mm: Optional[float], scale: Optional[float]) -> float:
    if scale is not None:
        return float(scale)
    if target_mm is not None:
        return float(target_mm) / float(mesh.extents[2])
    return 1.0


def cmd_export(a: argparse.Namespace) -> int:
    from ..cli import (CliError, _StderrProgress, check_out_dir, estimate_lines, profile_from_args,
                       suggestion_lines, validate_scale_args, write_provenance)
    from ..io.stl import load_mesh
    from ..pipeline import estimate_slice, safe_command_name, slice_stl, suggest_scale
    from ..rules.constraints import validate_name
    from .scene_json import plan_to_scene, validate_scene, write_scene

    stl = Path(a.stl)
    if not stl.is_file():
        raise FileNotFoundError(f"no such mesh file: {stl}")
    if a.name and validate_name(a.name):
        raise CliError("; ".join(validate_name(a.name)))
    validate_scale_args(a)
    if a.passes is not None and a.passes < 1:
        raise CliError(f"--passes must be ≥ 1 (got {a.passes})")
    if a.workers is not None and a.workers < 1:
        raise CliError(f"--workers must be ≥ 1 (got {a.workers})")
    name = a.name or safe_command_name(stl.stem)
    if validate_name(name):
        raise CliError(f"cannot derive a legal name from '{stl.name}' (got '{name}') — pass --name")
    prof = profile_from_args(a)
    out = Path(a.out)
    check_out_dir(out, a.overwrite)
    mesh = load_mesh(stl)
    target = None if a.height is None else a.height / 1000.0
    scale = a.scale
    if a.auto_scale:
        if target is not None or scale is not None:
            print("--auto-scale ignored: --height/--scale given", file=sys.stderr)
        else:
            sug = suggest_scale(mesh, prof)
            for line in suggestion_lines(sug):
                print(line, file=sys.stderr)
            if sug.scale is None:
                raise CliError("--auto-scale: no uniform scale reaches the survive fraction — pass --height or --scale")
            scale = sug.scale
    est = estimate_slice(mesh, prof, target_height_mm=target, scale=scale, workers=a.workers)
    for line in estimate_lines(est):
        print(line, file=sys.stderr)
    if est.needs_confirmation and not a.yes:
        from ..progress import LAYER_CONFIRM, SECONDS_CONFIRM
        why = [f"{est.n_layers:,} layers > {LAYER_CONFIRM:,}"] if est.n_layers > LAYER_CONFIRM else []
        if est.est_seconds is not None and est.est_seconds > SECONDS_CONFIRM:
            why.append(f"an estimated {est.est_seconds:.0f} s > {SECONDS_CONFIRM:g} s")
        raise CliError(f"this slice is above the confirmation limit ({' and '.join(why) or 'estimate'}); nothing "
                       "was sliced or written — pass --yes, or scale down (--height / --scale / --auto-scale)")
    factor = _scale_factor(mesh, target, scale)
    src_ext = [float(v) for v in mesh.extents]
    del mesh
    res = slice_stl(stl, prof, name=name, target_height_mm=target, scale=scale,
                    z0_mm=None if a.z0 is None else a.z0 / 1000.0, center_xy=not a.no_center, fill=a.fill,
                    passes=a.passes or 1, progress=_StderrProgress(), workers=a.workers)
    res.plan.name = name
    ghost = None
    files: list[Path] = []
    out.mkdir(parents=True, exist_ok=True)
    if not a.no_ghost and res.mesh is not None and len(res.mesh.faces):
        gp = out / f"{name}_ghost.stl"
        res.mesh.export(str(gp), file_type="stl")                 # binary STL, mm, the mesh the slicer sliced
        files.append(gp)
        lo, hi = (res.mesh.bounds * 1000.0).tolist()
        ghost = {"stl": gp.name, "units": "mm", "to_um": 1000.0, "faces": int(len(res.mesh.faces)),
                 "bounds_um": {"min": [round(v, 3) for v in lo], "max": [round(v, 3) for v in hi]},
                 "note": "the scaled, centred (and repaired, if needed) mesh the pipeline sliced; base at z = 0"}
    scale_block = {"factor": factor, "basis": "uniform scale relative to the mesh as loaded (file units = mm)",
                   "source_extents_mm": [round(v, 6) for v in src_ext],
                   "height_um": round(src_ext[2] * factor * 1000.0, 3), "auto_scale": bool(a.auto_scale)}
    scene = plan_to_scene(res, ghost=ghost, scale=scale_block, explain=not a.no_explain)
    probs = validate_scene(scene, scene_dir=out)
    if probs:
        for f in files:
            f.unlink(missing_ok=True)
        raise CliError("the exported scene does not validate: " + "; ".join(probs[:5]))
    sp = write_scene(scene, out / f"{name}_scene.json")
    files.append(sp)
    a.cmd = "export"
    files.append(write_provenance(out, f"{name}_scene", a, [stl], files, prof))
    c = scene["status_counts"]
    print(f"scene: {sp} | {scene['n_layers']:,} layers (ok {c['ok'] + c['info']}, warn {c['warn']}, fail {c['fail']}) "
          f"| {scene['n_arcs']:,} arcs, {scene['n_paths']:,} paths, {scene['n_path_points']:,} path points"
          + (f" | ghost {files[0].name}" if ghost else ""))
    for n in scene["notes"]:
        print(f"  note: {n}")
    print(f"next: blender --factory-startup -b -P {BUILD_SCRIPT} -- --scene {sp} --out {out} --preview "
          f"(or: {_prog()} render --scene {sp} --out {out} --preview)")
    return 0


# --------------------------------------------------------------------------- #
# render (Blender binary or the bpy module)
# --------------------------------------------------------------------------- #
def blender_command(rest: Sequence[str], blender: Optional[str] = None) -> list[str]:
    """The command that runs blender_build.py with `rest` after '--'."""
    exe = blender or os.environ.get("AJSLICE_BLENDER")
    if exe:
        return [exe, "--factory-startup", "-b", "-P", str(BUILD_SCRIPT), "--", *rest]
    if importlib.util.find_spec("bpy") is not None:
        return [sys.executable, "-c", BPY_SHIM, str(BUILD_SCRIPT), *rest]
    found = shutil.which("blender")
    if found:
        return [found, "--factory-startup", "-b", "-P", str(BUILD_SCRIPT), "--", *rest]
    raise FileNotFoundError("no Blender found: pass --blender PATH (the blender executable), set AJSLICE_BLENDER, "
                            "or pip install bpy==5.2.2 into this Python")


def cmd_render(a: argparse.Namespace, rest: list[str]) -> int:
    cmd = blender_command(rest, a.blender)
    how = ("the bpy module of " + cmd[0]) if cmd[1:2] == ["-c"] else cmd[0]
    print(f"running {BUILD_SCRIPT.name} through {how} with: {' '.join(rest)}", file=sys.stderr, flush=True)
    return subprocess.call(cmd)


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=_prog(), description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    _export_parser(sub)
    r = sub.add_parser("render", help="run blender_build.py (Blender binary or the bpy module); other flags pass through",
                       add_help=False, allow_abbrev=False)
    r.add_argument("--blender", default=None, help="Blender executable (default: $AJSLICE_BLENDER, else bpy, else PATH)")
    r.set_defaults(func=None)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    import logging
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = build_parser()
    if argv[:1] == ["render"]:
        a, rest = ap.parse_known_args(argv)
        try:
            return cmd_render(a, rest)
        except FileNotFoundError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    a = ap.parse_args(argv)
    a._argv = argv
    a._prog = _prog()
    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("ajslice").setLevel(logging.INFO if getattr(a, "verbose", False) else logging.WARNING)
    from ..cli import CliError
    from ..model import PresetTableError
    from ..progress import Cancelled
    try:
        return int(a.func(a) or 0)
    except CliError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except (Cancelled, KeyboardInterrupt):
        print("error: cancelled — nothing was written", file=sys.stderr)
        return 2
    except (PresetTableError, ValueError, FileNotFoundError, KeyError) as e:
        print(f"error: {' '.join(str(e).split()) or e.__class__.__name__}", file=sys.stderr)
        return 2
    except Exception as e:                                         # -v shows the traceback
        if getattr(a, "verbose", False):
            raise
        print(f"error: {e.__class__.__name__}: {e} (add -v for the traceback)", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
