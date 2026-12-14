"""Tartnik 1.8 (package C0): the timing ruler `kit/ruler.py` measures without changing anything.

On one tiny synthetic fixture the result with the ruler on equals the result with it off — the same flags, the same
`.lsp` bytes, the same scores of `metrics.compare` — every wrapper is gone when the ruler closes, and the rows it
writes are well formed."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "fixtures" / "synthetic" / "SYNTH_strut_drop_lean45_h100.stl"


@pytest.fixture(scope="module")
def ruler():
    spec = importlib.util.spec_from_file_location("kit_ruler_v18", ROOT / "kit" / "ruler.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _profile():
    from ajslice.model import ProcessProfile
    return ProcessProfile.from_nozzle(300, user_supplied=("critical_angle_deg", "layer_height_um", "arc_diameter_um"),
                                      critical_angle_deg=40.0, layer_height_um=2.0, arc_diameter_um=30.0)


def _run(out: Path):
    """Slice the fixture, write its .lsp, and score its design stack against itself (the optimizer's compare)."""
    from ajslice.io.stl import load_mesh
    from ajslice.lisp.emit import emit_lisp
    from ajslice.optimize.metrics import compare, metrics_dict
    from ajslice.optimize.stack import stack_from_mesh
    from ajslice.pipeline import slice_mesh_obj, slice_sections
    prof = _profile()
    mesh = load_mesh(FIXTURE)
    res = slice_mesh_obj(mesh, prof, name="SYNTH_ruler", workers=1)
    lsp = emit_lisp(res.plan, out, name="SYNTH_ruler").path.read_bytes()
    flags = [(f.severity.value, f.code, f.k, f.message) for f in res.plan.flags]
    st = stack_from_mesh(load_mesh(FIXTURE), prof, name="SYNTH_ruler_st", target_height_mm=0.2)
    r2 = slice_sections(st, prof, name="SYNTH_ruler_st")
    m = compare(st, st, profile=prof, result=r2)
    md = json.dumps(metrics_dict(m), sort_keys=True, default=str)
    flags2 = [(f.severity.value, f.code, f.k) for f in r2.plan.flags]
    return flags, lsp, flags2, md, m


def test_ruler_on_equals_off_and_rows_are_well_formed(ruler, tmp_path):
    import ajslice.optimize.metrics as MT
    import ajslice.pipeline as PL
    import importlib
    CL = importlib.import_module("ajslice.slicer.classify")
    from ajslice.optimize.contracts import Metrics
    from shapely.geometry.base import BaseGeometry
    before = (PL.slice_mesh_obj, CL.classify, MT.compare, BaseGeometry.distance,
              Metrics.__dict__.get("__getattribute__"))
    off = _run(tmp_path / "off")
    meta = dict(run_id="SYNTH_test", model=FIXTURE.name, preset="300", size="x1", kind="slice")
    with ruler.Ruler(tmp_path / "rows", meta) as R:
        assert PL.slice_mesh_obj is not before[0] and CL.classify is not before[1]      # the wrappers are in
        on = _run(tmp_path / "on")
        _ = on[4].mean_dist_um                                                          # a read outside metrics.py
    after = (PL.slice_mesh_obj, CL.classify, MT.compare, BaseGeometry.distance,
             Metrics.__dict__.get("__getattribute__"))
    assert after == before, "every wrapper is taken out when the ruler closes"
    assert on[0] == off[0], "the same flags"
    assert on[1] == off[1], "the same .lsp bytes"
    assert on[2] == off[2] and on[3] == off[3], "the same section slice and the same scores"
    # the rows
    rows = list(csv.DictReader(open(tmp_path / "rows" / "rows.csv", encoding="utf-8")))
    assert rows and set(rows[0]) == set(ruler.ROW_FIELDS)
    by = {r["stage"]: r for r in rows}
    for stage in ("slice: mesh planes", "classify", "support (SUPPORT check)", "check: convergence",
                  "compare (parent)", "compare: surface distance", "LISP writer (emit_lisp)", "run: wall (ruler open)"):
        assert stage in by, stage
    for r in rows:
        assert int(r["calls"]) >= 1 and float(r["seconds"]) >= 0.0 and float(r["self_seconds"]) >= 0.0
        assert float(r["self_seconds"]) <= float(r["seconds"]) + 1e-6
        json.loads(r["extra"])
    assert int(by["slice: mesh planes"]["real_layers"]) == 100         # 200 µm at 2 µm
    assert int(by["slice: mesh planes"]["pieces_max"]) >= 1
    assert R.reads and "mean_dist_um" in R.reads[0]["fields"]
    events = ruler.read_events(tmp_path / "rows")
    assert all({"stage", "s", "self_s", "cand"} <= set(e) for e in events)
