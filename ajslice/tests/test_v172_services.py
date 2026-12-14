"""v1.7.2 services layer (`ajslice.services`), backward-compat `ajslice.ui` shims, and Streamlit retirement checks.

Includes all non-Streamlit unit tests salvaged from the retired `test_app.py` and `test_ui_theme.py`
(testing `_helpers` -> `services.helpers`, `jobs` -> `services.jobs`, `plain` -> `services.plain`,
and preview palette tokens).  Test meshes are built here (`SYNTH_*`, test fixtures, never data).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import io
import json
import logging
import re
import threading
import zipfile
from pathlib import Path

import numpy as np
import pytest
import trimesh

from ajslice import progress as P
from ajslice.generators import pillar_grid, wavy_wall
from ajslice.model import Flag, ProcessProfile, Severity
from ajslice.rules.constraints import run_all_checks
from ajslice.services import helpers as H
from ajslice.services import jobs as J
from ajslice.services import plain as PL

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _app_logging_is_local():
    """`jobs.configure_logging` adds one stderr handler to the `ajslice` logger; remove it after each test."""
    lg = logging.getLogger("ajslice")
    level = lg.level
    yield
    for h in [h for h in lg.handlers if getattr(h, "_ajslice_app", False)]:
        lg.removeHandler(h)
    lg.setLevel(level)


def _serial(fn) -> dict:
    """{"workers": 1} when the pipeline takes `workers`, else {} — tests slice serially."""
    return {"workers": 1} if H._accepts(fn, "workers") else {}


# --------------------------------------------------------------------------- #
# v1.7.2 retirement & shim contract
# --------------------------------------------------------------------------- #
def test_no_streamlit_files_or_packaging_remain():
    gone = [
        REPO / "ajslice" / "ui" / "app.py",
        REPO / "ajslice" / "ui" / "theme.py",
        REPO / "ajslice" / "ui" / "desktop.py",
        REPO / "ajslice" / "ui" / "launch.py",
        REPO / "ajslice" / "ui" / ".streamlit",
        REPO / ".streamlit",
        REPO / "ajslice" / "ui" / "static",
        REPO / "ajslice" / "tests" / "test_desktop.py",
        REPO / "ajslice" / "tests" / "test_app.py",
        REPO / "ajslice" / "tests" / "test_ui_theme.py",
    ]
    still_there = [str(p.relative_to(REPO)) for p in gone if p.exists()]
    assert not still_there, f"legacy Streamlit files still present: {still_there}"

    tomllib = pytest.importorskip("tomllib")
    pp = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    # 2026-11-30 (1.8.1): the running version, read (was the literal "1.8.0"); the literal pin is in test_v181_release.py
    # 2026-12-01 (1.8.2): the literal pin moved to test_v182_release.py; nothing checked here changed
    import ajslice
    assert pp["project"]["version"] == ajslice.__version__
    opt = pp["project"]["optional-dependencies"]
    assert "ui" not in opt and "gui" in opt
    scripts = pp["project"]["scripts"]
    assert "ajslice-app" not in scripts and "ajslice-desktop" not in scripts
    assert scripts["ajslice"] == "ajslice.cli:main"
    assert pp["project"]["gui-scripts"]["ajslice-gui"] == "ajslice.gui:main"
    pd = pp["tool"]["setuptools"]["package-data"]["ajslice"]
    assert not any(pat.startswith("ui/") for pat in pd), pd

    req = (REPO / "requirements.txt").read_text(encoding="utf-8")
    assert "streamlit" not in req.lower()


def test_services_and_ui_shims_match():
    from ajslice.ui import _helpers as ui_h
    from ajslice.ui import jobs as ui_j
    from ajslice.ui import plain as ui_p

    # All public and private symbols from services are re-exported on ui shims
    for sym in (
        *H.__all__,
        "_differs", "_coerce_mask", "_mask_from_normals", "_sev_str", "_accepts",
        "PREVIEW_MEMO_MAX", "clear_preview_memo", "preview_memo_sizes", "fit_for", "widen_lines",
    ):
        assert hasattr(H, sym) and hasattr(ui_h, sym), sym
        assert getattr(ui_h, sym) is getattr(H, sym), sym

    for sym in (*J.__all__, "_StderrHandler", "_DedupeFilter"):
        assert getattr(ui_j, sym) is getattr(J, sym), sym
    assert ui_j.RESULTS is J.RESULTS

    for sym in (*PL.__all__, "INFO_CODES", "CODE_ACTION" if hasattr(PL, "CODE_ACTION") else "OPT_ACTION"):
        assert getattr(ui_p, sym) is getattr(PL, sym), sym


# --------------------------------------------------------------------------- #
# helper layer (salvaged from test_app.py)
# --------------------------------------------------------------------------- #
def test_build_profile_records_only_changed_values():
    d = H.preset_defaults(300)
    vals = {f: d[f] for f in H.PROFILE_WIDGET_FIELDS}
    p = H.build_profile(300, vals)
    assert p.user_supplied == () and p.pillar_max_diam_um is None
    p = H.build_profile(300, {**vals, "arc_diameter_um": 25.0, "pillar_max_diam_um": 140.0})
    assert set(p.user_supplied) == {"arc_diameter_um", "pillar_max_diam_um"}
    assert p.arc_diameter_um == 25.0 and p.pillar_max_diam_mm == pytest.approx(0.14)
    p2 = H.build_profile(300, vals, confirmed=H.CRITICAL_USER_FIELDS)
    assert set(p2.user_supplied) == set(H.CRITICAL_USER_FIELDS) and p2.arc_diameter_um == d["arc_diameter_um"]
    assert H.profile_from_key(H.profile_key(p)) == p


def test_field_provenance_markers():
    p = H.build_profile(300, {"arc_diameter_um": 30.0})
    assert H.field_provenance(p, "critical_angle_deg")[0] == "marker"
    assert "[ASSUMED]" in H.field_provenance(p, "critical_angle_deg")[1]
    kind, text = H.field_provenance(p, "scan_speed_mm_s")
    assert kind == "marker" and "[VERIFY" in text
    # 2026-12-11 (1.9): the droplet is called the arc diameter wherever the user meets it
    assert "4 × arc diameter" in H.field_provenance(p, "pillar_max_diam_um")[1]
    p = H.build_profile(300, {"layer_height_um": 3.0})
    kind, text = H.field_provenance(p, "layer_height_um")
    assert kind == "user" and "[ASSUMED]" in text
    # 2026-12-11 (1.9): the droplet is called the arc diameter wherever the user meets it
    assert H.unconfirmed_critical(p) == ["arc diameter 30 µm", "critical angle 40°"]


def test_flags_table_renders_any_code_in_um():
    flags = [Flag(Severity.INFO, "SUBTRACE", "dropped", k=3),
             Flag(Severity.WARN, "CONVERGE", "collision course", k=12, xy_mm=(0.1234, -0.05),
                  feature_ids=("P1", "P2")),
             Flag(Severity.FAIL, "OVERHANG", "17 % below 40°", k=0, xy_mm=(0.0, 0.002)),
             Flag(Severity.WARN, "SOMETHING_NEW", "a code nobody knows yet")]
    rows = H.flags_table(flags)
    assert [r["severity"] for r in rows] == ["FAIL", "WARN", "WARN", "INFO"]
    conv = next(r for r in rows if r["code"] == "CONVERGE")
    assert conv["x_um"] == 123.4 and conv["y_um"] == -50.0 and conv["features"] == "P1, P2" and conv["k"] == 12
    assert [r["code"] for r in H.flags_table(flags, {"warn"})] == ["CONVERGE", "SOMETHING_NEW"]
    assert H.flags_table(flags, None, {"OVERHANG"})[0]["y_um"] == 2.0
    counts = H.flag_code_counts(flags)
    assert counts[0] == {"severity": "fail", "code": "OVERHANG", "count": 1}


def test_overhang_verdict_thresholds_follow_one_percent_rule():
    def s(frac):
        return {"overhang": {"fraction_below": frac, "fail_fraction": 0.01, "critical_deg": 40.0,
                             "worst_angle_deg": 12.0}}
    assert H.overhang_verdict(s(0.0))["severity"] == "ok"
    assert H.overhang_verdict(s(0.005))["severity"] == "warn"
    assert H.overhang_verdict(s(0.01))["severity"] == "warn"
    v = H.overhang_verdict(s(0.1734))
    assert v["severity"] == "fail" and "17.34%" in v["text"] and "exceeds" in v["text"]
    assert "flattest unsupported face: 12.0° from the substrate" in v["text"] and "steepest" not in v["text"]
    assert H.overhang_verdict({"overhang": None}) is None


def test_dedupe_lines_keeps_first_order():
    assert H.dedupe_lines(["a", None, "", "b", "a", " b ", "c"], exclude=["c"]) == ["a", "b"]


def test_subtrace_info_reads_counts_defensively():
    assert H.subtrace_info({}) == {"dropped": 0, "area_fraction": None, "closed_holes": None}
    s = H.subtrace_info({"dropped_subtrace": 25, "subtrace_area_fraction": 0.031, "closed_subtrace_holes": 0})
    assert s == {"dropped": 25, "area_fraction": 0.031, "closed_holes": 0}
    assert H.subtrace_info({"closed_subtrace_holes": {"count": 5}})["closed_holes"] == 5
    assert H.subtrace_info({"closed_subtrace_holes": [(3, 0.1, 0.2), (4, 0.1, 0.2)]})["closed_holes"] == 2


def test_default_library_category_follows_the_structure():
    prof = ProcessProfile.from_nozzle(300)
    assert H.default_category(wavy_wall(4.0, 2, prof)) == "walls"
    from ajslice.generators import pad_2d
    assert H.default_category(pad_2d(1.0, 1, prof)) == "pads"
    assert H.default_category(pillar_grid(prof, 5, 0.5, 1, col_angles_deg=[90.0])) == "pillars"
    p = pad_2d(1.0, 1, prof)
    p.source_stl = "part.stl"
    assert H.default_category(p) == "sliced"


def test_new_drawing_note_prefers_builder_constant(monkeypatch):
    import ajslice.lisp.emit as emit
    for attr in [a for a in vars(emit) if a.isupper() and isinstance(getattr(emit, a), str)
                 and "new, empty drawing" in getattr(emit, a).lower()]:
        monkeypatch.delattr(emit, attr)
    import ajslice.lisp.bands as bands
    import ajslice.lisp as lisp_pkg
    for mod in (bands, lisp_pkg):
        for attr in [a for a in vars(mod) if a.isupper() and isinstance(getattr(mod, a), str)
                     and "new, empty drawing" in getattr(mod, a).lower()]:
            monkeypatch.delattr(mod, attr)
    text, src = H.new_drawing_note()
    assert text == H.FALLBACK_NEW_DRAWING_NOTE and "fallback" in src and "[VERIFY in AutoCAD]" in text
    monkeypatch.setattr(emit, "NEW_DRAWING_NOTE", "Load each band file into a NEW, empty drawing (test).",
                        raising=False)
    text, src = H.new_drawing_note()
    assert src == "ajslice.lisp.emit.NEW_DRAWING_NOTE" and text.endswith("(test).")


def test_compact_note_reads_count_dict_or_notes():
    p = ProcessProfile.from_nozzle(300)
    assert H.compact_note({}) is None
    assert "120 µm" in H.compact_note({"compact_over_pillar_max": 3}, p)
    assert "raise" in H.compact_note({"compact_over_pillar_max": {"count": 2, "note": "raise --pillar-max"}})
    note = H.compact_note({"compact_over_pillar_max": 4,
                           "notes": ["4 compact contours > pillar max; raise --pillar-max", "other note"]}, p)
    assert note == ("4 compact contours > pillar max; raise --pillar-max. "
                    "In the app: sidebar → Advanced → Pillar max diameter.")


def test_lean_table_converts_mm_to_um_generically():
    rows = [{"id": "P1", "base_xy_mm": (0.1, -0.2), "radius_um": 15.0, "drift_um": 3.0, "min_lean_deg": 35.0,
             "min_lean_xy_mm": (0.15, 0.0), "min_lean_k": 7, "ok": False},
            {"id": "P2", "base_xy_mm": (0.5, 0.0), "radius_um": 15.0, "min_lean_deg": 90.0, "ok": True}]
    t = H.lean_table(rows, 40.0)
    assert t[0]["id"] == "P1" and t[0]["base_x_um"] == 100.0 and t[0]["base_y_um"] == -200.0
    assert t[0]["min_lean_x_um"] == 150.0 and t[0]["min_lean_k"] == 7 and t[0]["below_critical"] is True
    assert t[1]["below_critical"] is False


def test_band_checklist_prefers_builder2_constant(monkeypatch):
    text, src = H.band_checklist("Grid")
    assert "APPLOAD" in text and "VMTools" in text and "Grid" in text and "<name>" not in text
    assert H.band_checklist("Grid", 4)[0].startswith("B1 → B4 in order")
    import ajslice.lisp.bands as bands
    monkeypatch.setattr(bands, "BAND_CHECKLIST",
                        "For each band: APPLOAD <name>_Bi.lsp → VMTools extension → run.", raising=False)
    text, src = H.band_checklist("Grid")
    assert src == "ajslice.lisp.bands.BAND_CHECKLIST" and text.startswith("For each band: APPLOAD Grid_Bi.lsp")


def test_exports_bands_and_summary_json():
    prof = ProcessProfile.from_nozzle(300)
    wavy = wavy_wall(4.0, 20, prof)
    run_all_checks(wavy)
    summary, _ = H.plan_summary_for(wavy)
    b = H.build_exports(wavy, summary)
    assert b.lsp and b.lsp_name == f"{wavy.name}.lsp"
    assert b.predicted_features in (None, wavy.predicted_features())
    doc = json.loads(b.summary_json)
    assert doc["predicted_features"] == wavy.predicted_features() and f"{wavy.name}.lsp" in doc["files"]

    grid = pillar_grid(prof, 30, 0.5, 2, col_angles_deg=[90.0, 70.0, 55.0], name="Grid")
    run_all_checks(grid)
    summary, lean = H.plan_summary_for(grid)
    assert len(lean) == len(grid.columns) and "ASSUMED" in summary["lean"]["basis"]
    bb = H.build_bands(grid, summary, 3)
    if bb.zip_bytes is None:
        assert bb.errors
        return
    names = set(zipfile.ZipFile(io.BytesIO(bb.zip_bytes)).namelist())
    assert {f"Grid_B{i}.lsp" for i in (1, 2, 3)} <= names and "Grid_summary.json" in names
    assert any(n.endswith("runsheet.md") for n in names)
    sj = json.loads(zipfile.ZipFile(io.BytesIO(bb.zip_bytes)).read("Grid_summary.json"))
    assert [d["index"] for d in sj["bands"]] == [1, 2, 3]
    assert sum(d["predicted_features"] for d in sj["bands"]) == grid.predicted_features()
    lh = grid.profile.layer_height_um
    assert all(d["z_raise_um"] == pytest.approx(d["k_start"] * lh) for d in sj["bands"])


def test_run_pipeline_on_synthetic_tilted_cylinder(tmp_path):
    """TEST FIXTURE geometry: Ø60 µm × 400 µm cylinder, axis 30° from substrate."""
    tilt = trimesh.transformations.rotation_matrix(np.radians(60.0), [0.0, 1.0, 0.0])
    cyl = trimesh.creation.cylinder(radius=0.03, height=0.4, sections=48, transform=tilt)
    stl = tmp_path / "SYNTH_cyl_30deg.stl"
    cyl.export(str(stl))
    prof = ProcessProfile.from_nozzle(300)
    out = H.run_pipeline(stl, prof, target_height_mm=None, passes=1, cal_box_mm=None, name="SYNTH_cyl_30deg",
                         source_name="SYNTH_cyl_30deg.stl", workers=1)
    assert not out.errors and out.plan is not None
    from ajslice.pipeline import slice_stl
    ref = slice_stl(stl, prof, name="SYNTH_cyl_30deg", **_serial(slice_stl)).summary()
    for k in ("layers", "columns", "paths", "predicted_features", "dropped_subtrace"):
        assert out.summary[k] == ref[k]
    assert out.mesh is not None and out.mesh.face_mask.shape == (len(out.mesh.faces),)
    assert out.mesh.face_mask.any()
    assert out.summary["overhang"]["fraction_below"] == pytest.approx(out.mesh.overhang_fraction)


def test_save_to_library_stores_summary(tmp_path):
    from ajslice.library import StructureLibrary
    prof = ProcessProfile.from_nozzle(300)
    grid = pillar_grid(prof, 10, 0.5, 1, col_angles_deg=[90.0, 60.0], name="Pair")
    run_all_checks(grid)
    summary, _ = H.plan_summary_for(grid)
    vdir, errs = H.save_to_library(grid, summary, tmp_path / "lib", "pillars", "Pair", "note", b"\x89PNG")
    assert vdir is not None and vdir.name == "v01", errs
    assert {"Pair.lsp", "Pair_plan.json", "Pair_summary.json", "preview.png", "design.json",
            "SHA256SUMS.txt"} <= {p.name for p in vdir.iterdir()}
    d = StructureLibrary(tmp_path / "lib").get("pillars", "Pair")
    assert d["summary"]["predicted_features"] == grid.predicted_features() and d["provenance"]


def test_thumbnail_caption_names_the_stage_without_a_preview():
    job = J.SliceJob("k", "model → name", n_layers=100)
    job.on_event(P.ProgressEvent(stage="slice", k=40, n_layers=100, fraction=0.3, message="slicing layer 40/100",
                                 preview=[]))
    snap = job.snapshot()
    assert snap["preview_stage"] == "slice" and J.thumb_caption(snap).startswith("k=40: latest sliced layer (thumb")
    for k in (3, 4):
        job.on_event(P.ProgressEvent(stage="support", k=k, n_layers=100, fraction=0.7, message=f"support {k}"))
    s1 = J.thumb_caption(job.snapshot())
    assert s1 == ("k=40: latest sliced layer, from the slice stage — the support stage sends no thumbnail "
                  "(its progress is in the bar above)")
    job.on_event(P.ProgressEvent(stage="support", k=9, n_layers=100, fraction=0.8, message="support 9"))
    assert J.thumb_caption(job.snapshot()) == s1
    assert J.thumb_caption(dict(preview_k=None, preview_stage="", stage="load")).startswith("latest sliced layer")


def test_needs_confirmation_rule_and_the_fallback_estimate(monkeypatch):
    assert H.needs_confirmation(dict(n_layers=P.LAYER_CONFIRM, est_seconds=P.SECONDS_CONFIRM)) is False
    assert H.needs_confirmation(dict(n_layers=P.LAYER_CONFIRM + 1, est_seconds=1.0)) is True
    assert H.needs_confirmation(dict(n_layers=10, est_seconds=P.SECONDS_CONFIRM + 0.1)) is True
    assert H.needs_confirmation(dict(n_layers=10, est_seconds=None, needs_confirmation=True)) is True
    from ajslice import pipeline
    monkeypatch.delattr(pipeline, "estimate_slice", raising=False)
    box = trimesh.creation.box(extents=[1.0, 1.0, 10.0])
    est = H.estimate_for(box, ProcessProfile.from_nozzle(300))
    assert est["n_layers"] == 5000 and est["est_seconds"] is None and est["needs_confirmation"] is True
    assert est["source"].startswith("fallback")
    est = H.estimate_for(box, ProcessProfile.from_nozzle(300), target_height_mm=0.75)
    assert est["n_layers"] == 375 and est["scale"] == pytest.approx(0.075) and not est["needs_confirmation"]


def test_slice_job_reports_cancels_and_fails_without_streamlit():
    def ok(progress, cancel):
        for k in range(5):
            cancel.check()
            progress(P.ProgressEvent("slice", f"slicing layer {k + 1}/5", fraction=(k + 1) / 5, k=k, n_layers=5,
                                     eta_s=0.0, preview=[]))
        return H.AppSlice(plan=pillar_grid(ProcessProfile.from_nozzle(300), 5, 0.5, 1, col_angles_deg=[90.0]))

    job = J.start_slice_job(ok, "k", "ok-job", n_layers=5)
    job.thread.join(10)
    snap = job.snapshot()
    assert job.status == "done" and snap["fraction"] == 1.0 and snap["k"] == 4 and snap["stages"][0] == "slice"
    assert "slice · layer 5/5 · 100%" in J.progress_line(snap) and "slice ✓" in J.stage_track(snap)

    gate = threading.Event()

    def held(progress, cancel):
        gate.wait(10)
        cancel.check()
        return None

    job = J.start_slice_job(held, "k2", "held")
    job.cancel()
    gate.set()
    job.thread.join(10)
    assert job.status == "cancelled" and job.result is None

    def ignores_cancel(progress, cancel):
        gate.wait(10)
        return H.AppSlice(plan=None, errors=[])

    gate.clear()
    job = J.start_slice_job(ignores_cancel, "k3", "old", supports_progress=False)
    job.cancel()
    gate.set()
    job.thread.join(10)
    assert job.status == "cancelled" and job.result is None

    def boom(progress, cancel):
        raise RuntimeError("disk on fire")
    job = J.start_slice_job(boom, "k4", "boom")
    job.thread.join(10)
    assert job.status == "error" and "disk on fire" in job.error


def test_progress_lines_reach_the_terminal_once(capsys):
    h1 = J.configure_logging()
    h2 = J.configure_logging()
    assert h1 is h2 and sum(getattr(h, "_ajslice_app", False) for h in logging.getLogger("ajslice").handlers) == 1
    lg = logging.getLogger("ajslice.progress")
    lg.info("slice: slicing layer 42/100 (42 %%) | %.1f s", 3.0)
    lg.info("slice: slicing layer 42/100 (42 %%) | %.1f s", 3.0)
    job = J.SliceJob("k", "SYNTH_part.stl → SYNTH_part", n_layers=100)
    job.on_event(P.ProgressEvent("slice", "slicing layer 43/100 (43 %)", fraction=0.43))
    job.note("slice finished in 3.0 s")
    err = capsys.readouterr().err
    assert err.count("slicing layer 42/100") == 1
    assert "slicing layer 43/100" not in err and "slice finished in 3.0 s" in err


def test_layer_status_helpers_follow_the_contract():
    prof = ProcessProfile.from_nozzle(300)
    plan = pillar_grid(prof, 10, 0.5, 1, col_angles_deg=[90.0])
    plan.flags = [Flag(Severity.WARN, "CLEARANCE", "x", k=2), Flag(Severity.FAIL, "ANGLE", "x", k=3),
                  Flag(Severity.FAIL, "SUPPORT", "x", k=3), Flag(Severity.INFO, "LAYER", "x", k=5),
                  Flag(Severity.FAIL, "ANGLE", "x", k=7), Flag(Severity.WARN, "SUBTRACE", "no k")]
    sts = H.statuses_from_flags(plan)
    assert [s.severity for s in sts] == ["ok", "ok", "warn", "fail", "ok", "info", "ok", "fail", "ok", "ok"]
    assert sts[3].codes == ("ANGLE", "SUPPORT") and sts[3].n_flags == 2
    rg = H.ranges_from_statuses(sts)
    assert [(r.k0, r.k1, r.severity, r.codes, r.n_layers) for r in rg] == [
        (2, 3, "fail", ("CLEARANCE", "ANGLE", "SUPPORT"), 2), (7, 7, "fail", ("ANGLE",), 1)]
    assert H.status_counts(sts) == {"ok": 7, "warn": 1, "fail": 2}
    assert H.neighbour_failures(rg, 0) == (None, 2) and H.neighbour_failures(rg, 3) == (2, 7)
    assert H.neighbour_failures(rg, 9) == (7, None)
    lab = H.range_label(rg[0])
    assert lab.startswith("k 2–3 (2 layers)") and "fail · CLEARANCE, ANGLE, SUPPORT" in lab


def test_v04_explain_helpers():
    prof = ProcessProfile.from_nozzle(300)
    plan = pillar_grid(prof, 10, 0.5, 1, col_angles_deg=[90.0, 35.0])
    run_all_checks(plan)
    assert H.no_fail_start("FAIL ANGLE k=3") == "flag: FAIL ANGLE k=3" and H.no_fail_start("Layer 3") == "Layer 3"
    assert H.no_fail_start("FAIL OVERHANG: 100.0% of this layer") == "OVERHANG (FAIL): 100.0% of this layer"
    assert H.no_fail_start("WARN CLEARANCE: 40 µm gap") == "CLEARANCE (WARN): 40 µm gap"
    fl = H.layer_flags(plan, 3)
    assert fl and all(f.k == 3 and f.severity.value in ("warn", "fail") for f in fl)
    dep = H.deposits_for(plan, 3)
    assert len(dep["k"]) == 2 and len(dep["below"]) == 2 and H.deposits_for(plan, 0)["below"] == []
    ex = H.fallback_explain(plan, 3)
    assert ex.severity == "fail" and ex.section is None and ex.spots == [] and ex.other
    assert ex.allowed_step_um == pytest.approx(2.0 / np.tan(np.radians(40.0)))
    st_ = P.LayerStatus(k=3, z_mm=0.007, severity="fail", codes=("ANGLE",))
    from ajslice import pipeline
    if not hasattr(pipeline.SliceResult, "explain_layer"):
        out = H.explain_for(None, plan, 3, st_)
        assert out["source"].startswith("fallback") and out["agrees"] is True and "no SliceResult.explain_layer" in out["note"]

    class Boom:
        def explain_layer(self, k):
            raise RuntimeError("bad layer")
    out = H.explain_for(Boom(), plan, 3, st_)
    assert out["source"].startswith("fallback") and "bad layer" in out["note"]

    class Good:
        def explain_layer(self, k):
            from ajslice.explain import LayerExplain
            return LayerExplain(k=k, z_mm=0.007, severity="warn", codes=("ANGLE",), text="ok")
    out = H.explain_for(Good(), plan, 3, st_)
    assert out["source"] == H.EXPLAIN_SOURCE and out["agrees"] is False


def test_v04_print_time_and_suggestion_helpers():
    assert H.print_time_info({}) is None and H.print_time_info({"print_time": {"seconds": None}}) is None
    info = H.print_time_info({"print_time": {"seconds": 7200.0, "path_length_mm": 1800.0, "arc_length_mm": 0.0,
                                             "polyline_length_mm": 1800.0, "passes": 1, "scan_speed_mm_s": 0.25,
                                             "text": "~2.0 h of deposition (1,800.0 mm of path at 0.25 mm/s) [ASSUMED]",
                                             "basis": "path length / scan speed [ASSUMED] (ours)"}})
    assert info["value"].startswith("~") and "1,800.0 mm of path" in info["help"] and "[ASSUMED]" in info["line"]
    assert H.suggestion_rule_notes({"notes": ["a", "raised to one layer …", "above 12 h as loaded, so"]}) \
        == ["raised to one layer …", "above 12 h as loaded, so"]
    assert H.suggestion_rule_notes({}) == [] and H.suggestion_time_note({"notes": ["x"]}) is None


def test_v042_helpers_status_line_codes_and_the_size_curve():
    curve = [(0.001, 0.0), (0.004, 0.0), (0.0196, 0.5852), (0.0256, 0.6241), (0.04, 1.0)]
    assert H.fraction_at_scale(curve, 0.0005) == dict(lo=0.0, hi=0.0, approx=0.0, exact=False)
    f = H.fraction_at_scale(curve, 0.0133)
    assert (f["lo"], f["hi"]) == (0.0, 0.5852) and 0.0 < f["approx"] < 0.5852
    assert H.fmt_fraction(f) == "between 0 % and 59 %"
    assert H.fmt_fraction(H.fraction_at_scale(curve, 0.022)) == "≈ 60 %"
    assert H.fmt_fraction(H.fraction_at_scale(curve, 0.0196)) == "≈ 59 %"
    sug = dict(min_scale=0.0402, min_threshold=0.04, min_height_mm=0.6032, curve=curve, curve_min_trace_um=30.0)
    low = H.below_min_size(sug, 0.0133)
    assert low["text"] == ("Below the minimum printable size (×0.0402 → 603.2 µm): between 0 % and 59 % of the wall "
                           "area is at least the 30 µm min trace thick; thinner walls are not printed.")
    assert H.below_min_size(sug, 0.04) is None and H.below_min_size({}, 0.01) is None
    assert H.below_min_size(dict(sug, min_threshold=None), 0.0401) is not None
    prof = ProcessProfile.from_nozzle(300)
    plan = pillar_grid(prof, 10, 0.5, 1, col_angles_deg=[90.0, 35.0])
    run_all_checks(plan)
    sts = H.statuses_from_flags(plan)
    hd = H.verdict_headline(plan, sts)
    assert hd["kind"] == "fail" and hd["title"].endswith("of 10 layers fail") and "column lean (ANGLE) at k " in \
        hd["detail"]
    ok = pillar_grid(prof, 10, 0.5, 1, col_angles_deg=[90.0])
    run_all_checks(ok)
    assert H.verdict_headline(ok, H.statuses_from_flags(ok))["title"] == "Prints as is"
    ok.flags.append(Flag(Severity.FAIL, "OVERHANG", "mesh overhang 17 %"))
    assert H.verdict_headline(ok, H.statuses_from_flags(ok))["kind"] == "fail"
    ok.flags[-1] = Flag(Severity.WARN, "SHUTTER", "arc sweep 340°")
    assert H.verdict_headline(ok, H.statuses_from_flags(ok))["title"] == "Prints — check the warnings"
    for h in (hd, H.verdict_headline(ok, [])):
        assert not h["title"].startswith("FAIL ") and not h["detail"].startswith("FAIL ")
    sts2 = [P.LayerStatus(k=3, z_mm=0.007, severity="fail", codes=("SUPPORT", "OVERHANG")),
            P.LayerStatus(k=4, z_mm=0.009, severity="fail", codes=("ANGLE",))]
    fl2 = [Flag(Severity.FAIL, "SUPPORT", "x", k=3), Flag(Severity.FAIL, "OVERHANG", "model", k=3)]
    assert H.code_layers(sts2, "fail", fl2) == {"SUPPORT": [3], "ANGLE": [4]}
    assert H.code_layers(sts2, "fail") == {"SUPPORT": [3], "OVERHANG": [3], "ANGLE": [4]}
    assert H.code_legend(["SUPPORT", "NEW_CODE", "SUPPORT"]) == [f"SUPPORT — {H.CODE_INFO['SUPPORT'][1]}", "NEW_CODE"]
    assert H.code_short("SUPPORT") == "unsupported" and H.code_short("XYZ") == "XYZ"
    assert H.fillet_line({}) is None and H.fillet_line({"fillets": []}) is None
    line = H.fillet_line({"fillets": [{"kind": "bottom", "height_um": 10.0, "layers": [0, 1, 2, 3, 4]}]})
    assert line.startswith("1 3D edge fillet(s) squared off (bottom edge ≈10.0 µm tall on k 0–4)")
    assert H.dropped_layer_counts(plan) == {"fail": 0, "warn": 0}


# --------------------------------------------------------------------------- #
# preview palette tokens & display helpers (salvaged from test_ui_theme.py)
# --------------------------------------------------------------------------- #
def test_preview_palette_constants_are_the_tokens():
    from ajslice.preview import buildup, frames, mesh3d
    dark = {
        "bg": "#000000", "border": "#2E2E2E", "text_2": "#E0E0E0", "text_muted": "#8C8C8F",
        "brand": "#C41230", "layer_current": "#FFFFFF", "ok": "#009647", "warn": "#FDB515", "fail": "#EF3A47",
    }
    assert frames.BG == dark["bg"] and frames.TEXT == dark["text_2"] and frames.TICK == dark["text_muted"]
    assert frames.GRID == dark["border"]
    assert frames.STATUS_COLOR == {"ok": dark["ok"], "warn": dark["warn"], "fail": dark["fail"]}
    assert frames.STRIP_COLOR[0] == dark["ok"] and frames.STRIP_COLOR[2] == dark["fail"]
    assert mesh3d.OVERHANG == dark["fail"] and mesh3d.STEEL == dark["text_2"]
    assert buildup.CURRENT_COLOR == dark["layer_current"]
    used = [frames.BG, frames.GRID, frames.TICK, frames.TEXT, frames.GHOST, frames.GHOST_BELOW, frames.CAL_BOX,
            frames.SLICE_OUTLINE, frames.SLICE_RAW, frames.DROPPED, *frames.STATUS_COLOR.values(),
            *frames.PATH_COLOR.values(), *frames.STRIP_COLOR.values(), buildup.CURRENT_COLOR, buildup.OK_SWATCH,
            *[c for _, c in buildup.OK_SCALE], *buildup.BELOW_COLOR.values(), buildup.RULER_TRACK,
            buildup.GHOST_COLOR, mesh3d.STEEL, mesh3d.OVERHANG]
    assert dark["brand"].lower() not in {c.lower() for c in used}


def test_provenance_tags_follow_the_brief():
    p = ProcessProfile.from_nozzle(300)
    assert H.prov_tags(*H.field_provenance(p, "arc_diameter_um")) == [("preset", "")]
    assert H.prov_tags(*H.field_provenance(p, "layer_height_um")) == [("preset", ""), ("ASSUMED", "mark")]
    assert H.prov_tags(*H.field_provenance(p, "scan_speed_mm_s")) == [("preset", ""), ("VERIFY", "mark")]
    assert H.prov_tags(*H.field_provenance(p, "pillar_max_diam_um")) == [("ours", ""), ("ASSUMED", "mark")]
    html = H.prov_tags_html(p, "arc_diameter_um")
    assert 'class="aj-tag "' in html and "validated: colleague" in html and "src:" in html
    mine = ProcessProfile.from_nozzle(300, user_supplied=("arc_diameter_um", "layer_height_um"), arc_diameter_um=25.0)
    assert H.prov_tags_html(mine, "arc_diameter_um") == ""
    assert H.prov_tags(*H.field_provenance(mine, "layer_height_um")) == [("ASSUMED", "mark")]


def test_verdict_line_is_short_and_never_starts_with_fail():
    head = dict(kind="fail", title="824 of 941 layers fail",
                detail="unsupported (SUPPORT) at k 1–51, 53–55, 94–135 and 4 more ranges; faces below the critical "
                       "angle (OVERHANG) at k 1,200–1,234; too thin to print (DROPPED) at k 3.")
    line, bits = H.verdict_line(head, 30.0)
    assert line == "**824 of 941 layers fail** — unsupported (SUPPORT) at k 1–51 … · also OVERHANG, DROPPED."
    assert len(bits) == 3 and len(re.sub(r"\*\*", "", line).split()) <= 16
    assert H.verdict_line(dict(kind="empty", title="Nothing to print at this size",
                               detail="every contour is narrower than the 30 µm min trace, so …"), 30.0)[0] == \
        "**Nothing to print at this size** — contours thinner than the 30 µm min trace."
    assert H.verdict_line(dict(kind="ok", title="Prints as is", detail="no layer has a WARN or FAIL flag."), 30)[0] \
        == "**Prints as is** — no layer has a WARN or FAIL flag."
    assert not line.lstrip("*").startswith("FAIL ")
    one = dict(kind="fail", title="824 of 941 layers fail", detail="unsupported (SUPPORT) at k 1–51, 53–55 and 4 more "
                                                                    "ranges.")
    assert H.verdict_line(one, 30.0)[0] == "**824 of 941 layers fail** — unsupported (SUPPORT) at k 1–51 …"


def test_top_bar_and_status_bar():
    top = H.topbar_html({"Model": "done", "Size": "done", "Slice": "cur"}, None, ["part.stl", "300 µm nozzle"])
    assert top.count('class="aj-step done"') == 2 and 'aria-current="step"' in top and "<b>part.stl</b>" in top
    assert [m for m in re.findall(r'aj-step (\w+)"', top)] == ["done", "done", "cur", "todo", "todo"]
    assert "Parametric structures" in H.topbar_html(None, "Parametric structures", ["300 µm nozzle"])
    sb = H.statusbar_html({"fail": 4, "warn": 12, "ok": 1284}, 1505, "~6.4 h", "part", "idle")
    text = re.sub(r"<[^>]+>", " ", sb)
    assert "✕" in text and "▲" in text and "✓" in text and "1,284" in text and "1,505" in text
    assert "deposition (ours)" in text and not re.search(r"(^|\n)\s*FAIL ", text) and "layers " not in text
    assert "no model" in H.statusbar_html(None, None, None, None, "idle")
