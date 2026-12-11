"""
Blind v0.3 — requirement 5, speed and safety.

* `estimate_slice` returns in seconds for a ~30,000- and a ~60,000-layer job and is within about ×2 of a real
  run (my meshes; the third-party test plate is checked by hand from /tmp — see the report);
* above 3,000 layers or an estimated 2 min the CLI stops with exit 2 and writes nothing unless `--yes`; exactly
  3,000 layers does not ask;
* the exports use every layer: the export bundle's `.lsp` = its header = a CLI run;
* 2026-11-30 (1.8.1): the retired browser app's big-slice dialog and sampled preview (AppTest) were removed
  (D-166 item 2; docs/v1.8/RETIRED_TESTS.md);
* `workers=2` output is byte-identical to `workers=1` on a model big enough to start the pool (checked: the
  summary says 2 workers were used).
"""
from __future__ import annotations

import time

import pytest

from . import test_v03_common as C


def _thin_cyl(h_um: float, name: str):
    return C.write_mesh(C.vertical_cylinder(60.0, h_um, 24), C.SCRATCH / "r5" / f"{name}.stl")


@pytest.mark.parametrize("scale,n_expected", [(100.0, 30_000), (200.0, 60_000)])
def test_estimate_returns_in_seconds_for_a_huge_job(scale, n_expected, capsys):
    from ajslice.pipeline import estimate_slice
    from ajslice.progress import LAYER_CONFIRM
    mesh = C.pillar_field(n=16, h_um=600.0, n_sec=24)            # 256 pillars, 12,800 faces, 0.6 mm tall
    t0 = time.perf_counter()
    est = estimate_slice(mesh, C.profile(), scale=scale, workers=1)
    dt = time.perf_counter() - t0
    with capsys.disabled():
        print(f"\n[r5] estimate_slice for {est.n_layers:,} layers returned in {dt:.2f} s "
              f"(est {est.est_seconds / 3600:.1f} h, {est.sample_layers} samples); {C.loadavg()}")
    assert est.n_layers == n_expected
    assert est.needs_confirmation and est.n_layers > LAYER_CONFIRM
    assert est.est_seconds is not None and est.est_seconds > 120
    # T-c (process rule, design rule; changed 2026-11-14): "returned in ≤ 15 s" became the work it did — it timed a
    # sample of at most its 20 sample layers (estimate_slice's default) and sliced none of the job; the seconds are
    # printed above, not asserted
    assert 0 < est.sample_layers <= 20 < est.n_layers, est.sample_layers


@pytest.mark.parametrize("which", ["bowl", "field"])
def test_estimate_is_within_x2_of_a_real_run(which, capsys):
    from ajslice.pipeline import estimate_slice, slice_mesh_obj
    mesh = C.bowl_wall(h1_um=200.0, h2_um=100.0).mesh if which == "bowl" else C.pillar_field(n=8, h_um=600.0)
    est = estimate_slice(mesh, C.profile(), workers=1)
    l0 = C.loadavg()
    t0, c0 = time.perf_counter(), time.process_time()
    res = slice_mesh_obj(mesh, C.profile(), workers=1)
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    r_wall, r_cpu = est.est_seconds / wall, est.est_seconds / cpu
    with capsys.disabled():
        print(f"\n[r5] {which}: {res.plan.n_layers} layers, estimate {est.est_seconds:.1f} s vs real "
              f"{wall:.1f} s wall / {cpu:.1f} s CPU (ratio {r_wall:.2f} / {r_cpu:.2f}); {l0} → {C.loadavg()}")
    assert 0.5 <= r_cpu <= 2.0 and 0.4 <= r_wall <= 2.0, (r_wall, r_cpu)


def test_cli_stops_above_3000_layers_and_writes_nothing(tmp_path):
    stl = _thin_cyl(6400.0, "BT3_SYNTH_cyl_3200L")              # 3,200 layers, a few seconds of work
    out = tmp_path / "o"
    r = C.cli("slice", stl, *C.PROFILE_ARGS, "--summary-json", "--out", out)
    assert r.rc == 2, r.both[-1500:]
    err = [ln for ln in r.err.splitlines() if ln.startswith("error:")]
    assert len(err) == 1 and "3,200 layers > 3,000" in err[0] and "nothing was sliced or written" in err[0], err
    assert "NEEDS CONFIRMATION" in r.err
    assert not out.exists()
    r = C.cli("slice", stl, *C.PROFILE_ARGS, "--summary-json", "--yes", "--out", out)
    assert r.rc == 0, r.both[-1500:]
    assert C.summary(out, stl.stem)["layers"] == 3200


def test_exactly_3000_layers_does_not_ask(tmp_path):
    stl = _thin_cyl(6000.0, "BT3_SYNTH_cyl_3000L")
    out = tmp_path / "o"
    r = C.cli("slice", stl, *C.PROFILE_ARGS, "--summary-json", "--out", out)
    assert r.rc == 0, r.both[-1500:]
    assert C.summary(out, stl.stem)["layers"] == 3000


def test_cli_stops_above_two_minutes_even_below_3000_layers(tmp_path):
    from ajslice.pipeline import estimate_slice
    from ajslice.progress import SECONDS_CONFIRM
    # 1,950 layers of slow rings (est ~5 min on 2 cloud cores); a faster machine gets finer rings until its own
    # estimate (the CLI's defaults) is well over the limit — the point is the time rule, not this machine's speed
    for n_sec in (128, 384, 1024, 2560):
        case = C.bowl_wall(steep_deg=80.0, h1_um=3800.0, h2_um=100.0, n_sec=n_sec)
        est = estimate_slice(case.mesh, C.profile())
        if est.est_seconds > 1.5 * SECONDS_CONFIRM:
            break
    assert est.n_layers == 1950 and est.est_seconds > SECONDS_CONFIRM, (n_sec, est.est_seconds)
    stl = C.write_mesh(case.mesh, tmp_path / "BT3_SYNTH_bowl_1950L.stl")
    out = tmp_path / "o"
    r = C.cli("slice", stl, *C.PROFILE_ARGS, "--out", out)
    assert r.rc == 2, r.both[-1500:]
    err = [ln for ln in r.err.splitlines() if ln.startswith("error:")]
    assert len(err) == 1 and "> 2.0 min" in err[0] and "layers >" not in err[0], err
    assert not out.exists()
    # T-c (process rule, design rule; changed 2026-11-14): "the refusal took < 60 s" became the work it did — the
    # estimate timed at most its 20 sample layers and no pipeline stage ran (no "[load]" … "[done]" progress line)
    import re
    timed = re.search(r"timed (\d+) sample layer\(s\)", r.err)
    assert timed and 0 < int(timed.group(1)) <= 20, r.err[-1500:]
    assert not re.search(r"^\[(load|repair|scale|slice|classify|checks|support|overhang|report|done)\]", r.err, re.M), \
        r.err[-1500:]
    print(f"\n[r5] the refusal took {r.seconds:.1f} s (reported, not asserted)")


# 2026-11-30 (1.8.1): was `test_app_export_uses_every_layer_like_a_run_without_preview`, which drove the retired browser
# app (design rule item 2): it sliced in the app, swept the sampled layer slider and compared the app's download with a CLI
# run.  The slider sweep was the browser app's own; the part that still exists is kept here against its new home: the
# export bundle the desktop app writes (`services.helpers.build_exports`, called by `gui/export.py`) from a slice made
# the way the desktop app makes it (`services.helpers.run_pipeline`).  The assertions on the .lsp are unchanged.
def test_export_bundle_uses_every_layer_like_a_cli_run(tmp_path):
    """The two-band cylinder (150 layers): the .lsp the export bundle writes has as many entities as its header says,
    and the same as a CLI run of the same file."""
    from ajslice.services import helpers as H
    mesh, n, _ = C.cylinder_segments([(60, 90), (40, 30), (100, 90), (40, 30), (60, 90)])
    stl = C.write_mesh(mesh, tmp_path / "BT3_SYNTH_cyl_two_bands.stl")
    got = H.run_pipeline(stl, C.profile(), target_height_mm=None, passes=1, cal_box_mm=None)
    assert got.plan is not None and not got.errors, got.errors
    plan = got.plan
    ex = H.build_exports(plan, got.summary)
    assert ex.lsp and not ex.errors, ex.errors
    f = tmp_path / "app.lsp"
    f.write_bytes(ex.lsp)
    app_c = C.count_lsp(f)
    out = tmp_path / "cli"
    r = C.cli("slice", stl, *C.PROFILE_ARGS, "--out", out)
    assert r.rc in (0, 1), r.both[-1500:]
    cli_c = C.count_lsp(out / f"{stl.stem}.lsp")
    assert app_c.entities == app_c.header_predicted == plan.predicted_features() == n
    assert (cli_c.arcs, cli_c.polylines, cli_c.header_predicted) == (app_c.arcs, app_c.polylines, app_c.header_predicted)
    geo = lambda t: [ln for ln in t.splitlines() if "(entmake" in ln]        # noqa: E731
    assert geo(f.read_text()) == geo((out / f"{stl.stem}.lsp").read_text())


def test_workers_2_is_byte_identical_to_workers_1(tmp_path, capsys):
    # parent edit 2026-10-24 (v0.4): faster classify left the 300 µm bowl below the pool threshold; a taller bowl starts it
    case = C.bowl_wall(h1_um=500.0, h2_um=150.0)
    stl = C.write_mesh(case.mesh, tmp_path / "BT3_SYNTH_bowl_h650.stl")
    outs = {}
    for w in (1, 2):
        out = tmp_path / f"w{w}"
        r = C.cli("slice", stl, *C.PROFILE_ARGS, "--summary-json", "--workers", w, "--out", out)
        assert r.rc in (0, 1), r.both[-1500:]
        outs[w] = (out, C.summary(out, stl.stem), r.seconds)
    with capsys.disabled():
        print(f"\n[r5] workers 1: {outs[1][2]:.1f} s, workers 2: {outs[2][2]:.1f} s (CLI wall); "
              f"summary workers {outs[1][1]['workers']} / {outs[2][1]['workers']}; {C.loadavg()}")
    assert outs[2][1]["workers"] == 2, "the pool never started — the comparison would be serial vs serial"
    a = (outs[1][0] / f"{stl.stem}.lsp").read_bytes()
    b = (outs[2][0] / f"{stl.stem}.lsp").read_bytes()
    assert a == b
    for key in ("layers", "columns", "paths", "predicted_features", "failure_ranges", "layer_status_counts",
                "flag_counts"):
        assert outs[1][1][key] == outs[2][1][key], key
