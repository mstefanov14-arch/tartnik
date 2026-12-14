#!/usr/bin/env python3
"""Generate a 4 mm wavy-wall circular electrode .lsp with zero external inputs."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ajslice.generators import wavy_wall
from ajslice.lisp.emit import emit_lisp
from ajslice.model import ProcessProfile


def main() -> int:
    out_dir = Path(__file__).resolve().parent / "out" / "01_wavy_electrode"
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    plan = wavy_wall(
        diameter_mm=4.0,
        passes=20,
        profile=profile,
        y_spacing_mm=0.175,
        trim=True,
        name="WavyWall_4mm_x20",
    )
    res = emit_lisp(plan, out_dir)
    print(f"Wrote: {res.path}")
    print(f"Predicted .prg features: {plan.predicted_features()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
