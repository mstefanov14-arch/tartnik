#!/usr/bin/env python3
"""Generate an aerosol-jet calibration coupon (.lsp, CSV measurement template, and map PNG)."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ajslice.calibration import coupon, map_png, sheet_csv
from ajslice.lisp.emit import emit_lisp
from ajslice.model import ProcessProfile


def main() -> int:
    out_dir = Path(__file__).resolve().parent / "out" / "03_calibration_coupon"
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    plan, feats = coupon(profile, name="Calibration_Coupon")
    lsp = emit_lisp(plan, out_dir)
    csv_path = out_dir / "Calibration_Coupon_measurements.csv"
    csv_path.write_text(sheet_csv(feats), encoding="utf-8")
    png_path = out_dir / "Calibration_Coupon_map.png"
    png_path.write_bytes(map_png(plan, feats))

    print(f"lsp: {lsp.path} (predicted features: {plan.predicted_features()})")
    print(f"csv: {csv_path} ({len(feats)} features)")
    print(f"map: {png_path} ({png_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
