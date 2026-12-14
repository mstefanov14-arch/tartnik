#!/usr/bin/env python3
"""Create a synthetic 3D micro-pillar STL in memory and slice it to AutoLISP."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import trimesh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ajslice.lisp.emit import emit_lisp
from ajslice.model import ProcessProfile
from ajslice.pipeline import estimate_slice, slice_stl


def main() -> int:
    out_dir = Path(__file__).resolve().parent / "out" / "02_synthetic_lattice"
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Program-made vertical cylinder STL (60 um diameter, 160 um tall, in mm)
    mesh = trimesh.creation.cylinder(radius=0.030, height=0.160, sections=48)
    mesh.apply_translation([0.0, 0.0, 0.080])
    stl_path = out_dir / "SYNTH_pillar_60um.stl"
    mesh.export(stl_path)

    profile = ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    est = estimate_slice(mesh, profile, scale=1.0)
    print(f"Estimated layers: {est.n_layers} | height: {est.height_mm * 1000:.1f} um | est. slice time: {est.est_seconds:.2f} s")

    res = slice_stl(stl_path, profile, name="SYNTH_pillar_60um", scale=1.0)
    lsp = emit_lisp(res.plan, out_dir)
    statuses = [s.severity for s in res.layer_status()]
    print(f"Wrote: {lsp.path}")
    print(f"Layers: {len(statuses)} | OK/INFO: {sum(s in ('ok','info') for s in statuses)} | FAIL: {sum(s == 'fail' for s in statuses)}")
    print(f"Predicted .prg features: {res.plan.predicted_features()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
