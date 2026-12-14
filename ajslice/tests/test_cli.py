"""
CLI: every subcommand run in a temp dir through `main([...])`.

Meshes here are SYNTHETIC test fixtures built with trimesh at test time (a Ø60 µm × 40 µm
vertical cylinder, dimensions in mm) — never written to fixtures/, never presented as data.
`min-scale` is coded against the frozen COMMON signature of `ajslice.slicer.scale`: it is
tested with a stub of that signature (always) and with the real module when it exists.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import hashlib
import json
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import trimesh

import ajslice.pipeline as pipeline
from ajslice.cli import build_parser, main
from ajslice.lisp.bands import format_band_checklist
from ajslice.lisp.emit import CAL_BOX_LINE, LAB_ROUTE, header_predicted_features, to_ascii
from ajslice.model import NOZZLE_PRESETS

ROOT = Path(__file__).resolve().parents[2]
R15 = ROOT / "fixtures" / "reference_prg" / "Pillar_arrary_4mm_x_4_mm_R15.prg"
TYPED = ["--nozzle", "300", "--droplet", "30", "--layer", "2", "--crit", "40"]
FROZEN_SUMMARY_KEYS = {"name", "source_stl", "scale_note", "profile", "provenance", "layers", "columns",
                       "paths", "predicted_features", "predicted_features_with_cal_box", "dropped_subtrace",
                       "overhang", "lean", "flag_counts", "worst_flags", "repairs", "notes"}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


@pytest.fixture
def cwd(tmp_path, monkeypatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def pillar_stl(tmp_path) -> Path:
    """SYNTHETIC test mesh: vertical Ø60 µm × 40 µm cylinder (mm units)."""
    p = tmp_path / "SYNTH_pillar.stl"
    trimesh.creation.cylinder(radius=0.03, height=0.04, sections=48).export(str(p))
    return p


# --------------------------------------------------------------------------- params / presets
def test_params_announces_only_untyped_critical_values(cwd, capsys):
    assert main(["params"]) == 0
    err = capsys.readouterr().err.splitlines()
    assert err[0] == "critical angle 40° (default) — [ASSUMED]; pass --crit"
    # 2026-12-11 (1.9): the droplet is called the arc diameter wherever the user meets it (its flag --arc-diameter; --droplet still works)
    assert any(e.startswith("arc diameter 30 µm (preset") and e.endswith("pass --arc-diameter") for e in err)
    assert any(e.startswith("layer height 2 µm (preset") and "[ASSUMED]" in e and e.endswith("pass --layer")
               for e in err)
    assert len(err) == 3

    assert main(["params", "--droplet", "28", "--layer", "2", "--crit", "45",
                 "--pillar-max", "130", "--leaning-clearance", "400"]) == 0
    cap = capsys.readouterr()
    assert "pass --" not in cap.err
    d = json.loads(cap.out[: cap.out.rindex("}") + 1])
    assert d["user_supplied"] == ["droplet_um", "layer_height_um", "critical_angle_deg",
                                  "leaning_clearance_um", "pillar_max_diam_um"]
    assert d["pillar_max_diam_um"] == 130 and d["pillar_max_diam_mm"] == pytest.approx(0.13)
    assert d["leaning_clearance_um"] == 400 and d["critical_angle_deg"] == 45


def test_nozzle_choices_come_from_the_preset_table(cwd, capsys):
    for key in NOZZLE_PRESETS:
        assert main(["params", "--nozzle", str(key)]) == 0
        d = json.loads((out := capsys.readouterr().out)[: out.rindex("}") + 1])
        assert d["nozzle_um"] == key and d["preset_label"] == NOZZLE_PRESETS[key]["label"]
    with pytest.raises(SystemExit) as e:
        main(["params", "--nozzle", "999"])
    assert e.value.code == 2
    assert main(["params", "--crit", "120"]) == 2
    assert main(["params", "--droplet", "0"]) == 2


def test_parser_has_the_common_surface():
    h = build_parser().format_help()
    for cmd in ("params", "gen", "slice", "min-scale", "prg-check"):
        assert cmd in h
    sub = build_parser()._subparsers._group_actions[0].choices
    slice_help = sub["slice"].format_help()
    for flag in ("--nozzle", "--droplet", "--layer", "--crit", "--height", "--bands", "--sheet", "--summary-json",
                 "--plan-json", "--dxf", "--library", "--category", "--out", "--overwrite", "--pillar-max",
                 "--leaning-clearance", "--cal-box"):
        assert flag in slice_help, flag
    assert "--survive" in sub["min-scale"].format_help()
    assert "--cal-box-kept" in sub["prg-check"].format_help()


# --------------------------------------------------------------------------- gen
def test_gen_pad_header_summary_provenance(cwd, capsys):
    rc = main(["gen", "pad", "--dia", "4", "--passes", "8", "--out", "pad", "--summary-json", "--plan-json", *TYPED])
    assert rc == 0
    out = cwd / "pad"
    lsp = out / "Pad_2D_4mm_x8.lsp"
    text = lsp.read_text(encoding="ascii")
    assert header_predicted_features(text) == 16 and to_ascii(CAL_BOX_LINE) in text and to_ascii(LAB_ROUTE) in text
    s = _json(out / "Pad_2D_4mm_x8_summary.json")
    assert FROZEN_SUMMARY_KEYS <= set(s)
    assert s["predicted_features"] == 16 and s["predicted_features_with_cal_box"] == 17
    assert s["lab_route"] == LAB_ROUTE and s["cal_box_line"] == CAL_BOX_LINE and "bands" not in s
    assert set(s["files"]) == {"Pad_2D_4mm_x8.lsp", "Pad_2D_4mm_x8_plan.json", "Pad_2D_4mm_x8_summary.json",
                               "Pad_2D_4mm_x8.provenance.json"}
    prov = _json(out / "Pad_2D_4mm_x8.provenance.json")
    assert prov["subcommand"] == "gen pad" and prov["inputs"] == []
    assert prov["command"].startswith("python3 -m ajslice.cli gen pad --dia 4")
    assert prov["utc_time"].endswith("+00:00") and prov["ajslice_version"]
    assert {o["file"]: o["sha256"] for o in prov["outputs"]} == {
        f: _sha(out / f) for f in ("Pad_2D_4mm_x8.lsp", "Pad_2D_4mm_x8_plan.json", "Pad_2D_4mm_x8_summary.json")}
    assert prov["profile_user_supplied"] == ["droplet_um", "layer_height_um", "critical_angle_deg"]
    assert "numpy" in prov["packages"] and prov["python"]
    assert capsys.readouterr().out.rstrip().endswith("predicted features 16")


def test_refuses_non_empty_out_unless_overwrite(cwd, capsys):
    args = ["gen", "wavy", "--dia", "4", "--no-trim", "--out", "w", *TYPED]      # v1.0: the v0.x rows (460 features)
    assert main(args) == 0
    (cwd / "w" / "keep.txt").write_text("mine", encoding="utf-8")
    assert main(args) == 2
    assert "not empty" in capsys.readouterr().err
    assert main(args + ["--overwrite"]) == 0
    assert (cwd / "w" / "keep.txt").read_text(encoding="utf-8") == "mine"        # nothing deleted
    assert header_predicted_features((cwd / "w" / "WavyWall_4mm_x20.lsp").read_text()) == 460


def test_gen_grid_bands_summary_and_runsheet(cwd, capsys):
    rc = main(["gen", "grid", "--angles", "90,80,70,60,50", "--rows", "4", "--cell", "500", "--layers", "200",
               "--bands", "4", "--speeds", "0.15,0.2,0.25,0.3", "--droplets", "30,27,24,21",
               "--name", "CriticalAngle_Sweep", "--out", "g", "--summary-json", *TYPED])
    assert rc == 0
    s = _json(cwd / "g" / "CriticalAngle_Sweep_summary.json")
    assert [b["z_raise_um"] for b in s["bands"]] == [0, 100, 200, 300]
    assert [b["predicted_features"] for b in s["bands"]] == [1000] * 4 and s["predicted_features"] == 4000
    assert [b["file"] for b in s["bands"]] == [f"CriticalAngle_Sweep_B{i}.lsp" for i in range(1, 5)]
    assert [b["arc_r_mm"] for b in s["bands"]] == pytest.approx([0.015, 0.0135, 0.012, 0.0105])
    assert s["band_checklist"] == format_band_checklist("CriticalAngle_Sweep", 4)
    sheet = (cwd / "g" / "CriticalAngle_Sweep_runsheet.md").read_text(encoding="utf-8")
    assert s["band_checklist"] in sheet and "DXF" not in sheet.upper()
    assert s["flag_counts"].get("warn:CONVERGE", 0) == 0 and s["flag_counts"].get("warn:OVERLAP", 0) == 0
    for i in range(1, 5):
        assert (cwd / "g" / f"CriticalAngle_Sweep_B{i}.lsp").read_text().isascii()


def test_gen_input_errors_exit_2(cwd, capsys):
    base = ["gen", "grid", "--angles", "90,50", "--rows", "1", "--layers", "20", *TYPED]
    assert main(base + ["--out", "a", "--speeds", "0.1,0.2"]) == 2               # per-band value, no bands
    assert main(base + ["--out", "b", "--bands", "2", "--budget", "10"]) == 2     # two band modes
    assert main(base + ["--out", "c", "--bands", "2", "--speeds", "0.1"]) == 2    # wrong length → ValueError
    assert main(base + ["--out", "d", "--name", "2bad"]) == 2                     # leading digit
    assert main(["gen", "grid", "--rows", "1", "--out", "e", *TYPED]) == 2        # neither --angles nor --dx
    err = capsys.readouterr().err
    assert "per band" in err and "only one of" in err and "must not start with a digit" in err


def test_library_filing_without_out_stages_then_versions(cwd, capsys):
    args = ["gen", "wavy", "--dia", "4", "--library", "lib", "--category", "walls", "--summary-json", *TYPED]
    assert main(args) == 0 and main(args) == 0
    vers = sorted(p.name for p in (cwd / "lib" / "walls" / "WavyWall_4mm_x20").iterdir() if p.is_dir())
    assert vers == ["v01", "v02"]
    for v in vers:
        d = cwd / "lib" / "walls" / "WavyWall_4mm_x20" / v
        for f in ("WavyWall_4mm_x20.lsp", "WavyWall_4mm_x20_summary.json", "WavyWall_4mm_x20.provenance.json"):
            assert (d / f).is_file(), f
    assert not (cwd / "out").exists()                                             # staging, not ./out
    out = capsys.readouterr().out.replace("\\", "/")                           # Windows prints lib\walls\…
    assert "summary json: lib/walls/WavyWall_4mm_x20/v02/WavyWall_4mm_x20_summary.json" in out


# --------------------------------------------------------------------------- prg-check
def test_prg_check_cli(cwd, capsys):
    assert main(["prg-check", str(R15), "--expect", "2430"]) == 0
    assert main(["prg-check", str(R15), "--expect", "2429"]) == 1
    assert main(["prg-check", str(R15), "--expect", "2429", "--cal-box-kept"]) == 0
    assert main(["prg-check", str(R15), "--cal-box-kept"]) == 2                   # needs --expect
    assert main(["prg-check", str(cwd / "missing.prg"), "--expect", "1"]) == 2
    assert main(["prg-check", str(R15), "--expect", "2430", "--out", "st", "--name", "R15"]) == 0
    st = _json(cwd / "st" / "R15_prgstats.json")
    assert st["n_features"] == 2430 and st["n_pillars"] == 81
    assert st["arc_radii_mm"] == {"0.015": 2430} and st["arcs_per_feature"] == {"1": 2430}
    assert st["angles_rad"] == {"6.10865": 2430} and st["pillars"]["0.0,0.0"] == 30
    prov = _json(cwd / "st" / "R15.provenance.json")
    assert prov["inputs"][0]["sha256"] == _sha(R15) and prov["subcommand"] == "prg-check"
    assert main(["prg-check", str(R15), "--out", "st", "--name", "R15"]) == 2      # non-empty, no --overwrite
    out = capsys.readouterr().out
    assert "OK: PRG has 2430 features == predicted 2429 + 1 CALIB_BOX (the box prints) = 2430" in out


# --------------------------------------------------------------------------- slice
def test_slice_goes_through_pipeline_slice_stl(cwd, pillar_stl, monkeypatch, capsys):
    calls = []
    real = pipeline.slice_stl

    def spy(path, profile, **kw):
        calls.append((Path(path), profile, kw))
        return real(path, profile, **kw)

    monkeypatch.setattr(pipeline, "slice_stl", spy)
    rc = main(["slice", str(pillar_stl), *TYPED, "--height", "40", "--bands", "2", "--summary-json", "--sheet",
               "--out", "s"])
    assert rc == 0
    assert len(calls) == 1
    path, prof, kw = calls[0]
    assert path == pillar_stl and prof.user_supplied == ("arc_diameter_um", "layer_height_um", "critical_angle_deg")
    assert kw["target_height_mm"] == pytest.approx(0.04) and kw["passes"] == 1 and kw["cal_box_mm"] is None
    assert kw["center_xy"] is True and kw["fill"] == "auto" and kw["z0_mm"] is None and kw["scale"] is None
    cap = capsys.readouterr()
    assert "pass --" not in cap.err                                              # all three typed

    out = cwd / "s"
    s = _json(out / "SYNTH_pillar_summary.json")
    assert FROZEN_SUMMARY_KEYS <= set(s) and s["source_stl"] == "SYNTH_pillar.stl"
    assert s["columns"] == 1 and s["paths"] == 0
    assert s["predicted_features"] == s["layers"] == sum(b["predicted_features"] for b in s["bands"])
    assert sum(b["layers"] for b in s["bands"]) == s["layers"] and len(s["bands"]) == 2
    assert s["bands"][1]["z_raise_um"] == pytest.approx(s["bands"][1]["k_start"] * 2.0)
    assert {"SYNTH_pillar.lsp", "SYNTH_pillar_B1.lsp", "SYNTH_pillar_B2.lsp", "SYNTH_pillar_runsheet.md",
            "SYNTH_pillar_preview.png", "SYNTH_pillar_summary.json", "SYNTH_pillar.provenance.json"} == set(s["files"])
    for f in s["files"]:
        assert (out / f).is_file(), f
    whole = (out / "SYNTH_pillar.lsp").read_text(encoding="ascii")
    assert "source: SYNTH_pillar.stl" in whole and header_predicted_features(whole) == s["predicted_features"]
    prov = _json(out / "SYNTH_pillar.provenance.json")
    assert prov["inputs"][0]["sha256"] == _sha(pillar_stl) and prov["inputs"][0]["path"] == str(pillar_stl.resolve())
    assert prov["profile_user_supplied"] == ["droplet_um", "layer_height_um", "critical_angle_deg"]


def test_slice_errors(cwd, pillar_stl, capsys):
    assert main(["slice", str(pillar_stl), *TYPED, "--name", "2bad", "--out", "x"]) == 2
    assert main(["slice", str(cwd / "nope.stl"), *TYPED, "--out", "y"]) == 2
    assert not (cwd / "x").exists() and not (cwd / "y").exists()                  # nothing written on refusal


# --------------------------------------------------------------------------- min-scale
@dataclass
class _StubReport:                    # the frozen COMMON ScaleReport fields
    scale: float | None
    height_mm: float | None
    survive_fraction: float
    curve: list = field(default_factory=list)
    notes: list = field(default_factory=list)


def _stub_module(result: _StubReport, calls: list) -> types.ModuleType:
    mod = types.ModuleType("ajslice.slicer.scale")

    def min_printable_scale(mesh, profile, *, survive_fraction=0.95, n_probe_layers=40, scale_bounds=None):
        calls.append(dict(mesh=mesh, profile=profile, survive_fraction=survive_fraction,
                          n_probe_layers=n_probe_layers, scale_bounds=scale_bounds))
        return result

    mod.min_printable_scale = min_printable_scale
    mod.ScaleReport = _StubReport
    return mod


def test_min_scale_clean_error_when_module_absent(cwd, pillar_stl, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "ajslice.slicer.scale", None)        # import → ImportError
    assert main(["min-scale", str(pillar_stl), *TYPED]) == 2
    assert "ajslice.slicer.scale is not available" in capsys.readouterr().err


def test_min_scale_against_frozen_signature(cwd, pillar_stl, monkeypatch, capsys):
    calls: list = []
    rep = _StubReport(scale=2.5, height_mm=0.1, survive_fraction=0.9, curve=[(1.0, 0.4), (2.5, 0.92)],
                      notes=["stub note"])
    monkeypatch.setitem(sys.modules, "ajslice.slicer.scale", _stub_module(rep, calls))
    assert main(["min-scale", str(pillar_stl), *TYPED, "--survive", "0.9"]) == 0
    assert len(calls) == 1 and calls[0]["survive_fraction"] == 0.9
    assert calls[0]["profile"].user_supplied == ("arc_diameter_um", "layer_height_um", "critical_angle_deg")
    out = capsys.readouterr().out
    assert "scale 2.5 → height 100 µm" in out and "stub note" in out and "92.0%" in out
    rep.scale, rep.height_mm = None, None
    assert main(["min-scale", str(pillar_stl), *TYPED]) == 1
    assert main(["min-scale", str(pillar_stl), *TYPED, "--survive", "1.5"]) == 2


def test_min_scale_real_module_when_present(cwd, pillar_stl, capsys):
    pytest.importorskip("ajslice.slicer.scale")
    rc = main(["min-scale", str(pillar_stl), *TYPED])
    assert rc in (0, 1)
    assert "min-scale:" in capsys.readouterr().out


def test_unexpected_errors_are_one_line_unless_verbose(cwd, pillar_stl, monkeypatch, capsys):
    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(pipeline, "slice_stl", boom)
    assert main(["slice", str(pillar_stl), *TYPED, "--out", "z"]) == 2
    err = capsys.readouterr().err
    assert "error: RuntimeError: boom (add -v for the traceback)" in err and "Traceback" not in err
    with pytest.raises(RuntimeError):
        main(["slice", str(pillar_stl), *TYPED, "--out", "z2", "-v"])


# --------------------------------------------------------------------------- fix round (B5)
# Every input is validated BEFORE anything is written; pipeline ValueError / a broken preset table are one
# `error:` line with exit 2; the derived command name is announced; prog = 'ajslice' under the console script.
GRID = ["gen", "grid", "--angles", "90,60", "--rows", "1", "--layers", "20", *TYPED]


@pytest.mark.parametrize("extra, why", [
    (["--bands", "0"], "--bands must be ≥ 1"), (["--budget", "0"], "--budget must be ≥ 1"),
    (["--layers-per-band", "0"], "--layers-per-band must be ≥ 1"), (["--passes", "0"], "--passes must be ≥ 1"),
    (["--bands", "1000"], "the plan has 20 layer(s)"), (["--bands", "2", "--speeds", "0.1,x"], "'x' is not a number"),
    (["--bands", "2", "--droplets", "30"], "expected 2 values"), (["--bands", "2", "--droplets", "30,0"], "> 0"),
    (["--layers-per-band", "5", "--speeds", "0.1,0.2"], "expected 4 values")])
def test_band_input_errors_write_nothing(cwd, capsys, extra, why):
    assert main(GRID + ["--out", "o", *extra]) == 2
    assert why in capsys.readouterr().err
    assert not (cwd / "o").exists()                                              # not even the folder


def test_height_and_scale_checked_before_the_pipeline(cwd, pillar_stl, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(pipeline, "slice_stl", lambda *a, **k: calls.append(1))
    for extra, why in ((["--height", "-5"], "--height must be > 0"), (["--height", "0"], "--height must be > 0"),
                       (["--scale", "-1"], "--scale must be > 0"), (["--height", "40", "--scale", "2"], "not both")):
        assert main(["slice", str(pillar_stl), *TYPED, *extra, "--out", "o"]) == 2
        assert why in capsys.readouterr().err
    assert calls == [] and not (cwd / "o").exists()


def test_unreadable_mesh_is_one_error_line_and_writes_nothing(cwd, pillar_stl, monkeypatch, capsys):
    empty = cwd / "empty.stl"
    empty.write_bytes(b"")
    assert main(["slice", str(empty), *TYPED, "--out", "e"]) == 2
    assert "empty (0 bytes)" in capsys.readouterr().err and not (cwd / "e").exists()

    def bad(*a, **k):                     # the pipeline contract (fixer A): garbage / empty mesh → ValueError
        raise ValueError("BT_bad.stl: not a readable mesh\n(no faces)")

    monkeypatch.setattr(pipeline, "slice_stl", bad)
    assert main(["slice", str(pillar_stl), *TYPED, "--out", "g", "--library", "lib"]) == 2
    err = capsys.readouterr().err
    # v0.3: the estimate lines come first on stderr; the error is still ONE line, the last one
    assert err.strip().splitlines()[-1] == "error: BT_bad.stl: not a readable mesh (no faces)"
    assert err.count("error:") == 1 and "Traceback" not in err
    assert not (cwd / "g").exists() and not (cwd / "lib").exists()


def test_failure_while_writing_removes_this_runs_files(cwd, monkeypatch, capsys):
    import ajslice.lisp.bands as bands_mod

    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(bands_mod, "emit_bands", boom)
    assert main(GRID + ["--bands", "2", "--out", "o"]) == 2                       # whole .lsp already written
    assert not (cwd / "o").exists()
    (cwd / "k").mkdir()
    (cwd / "k" / "keep.txt").write_text("mine", encoding="utf-8")
    assert main(GRID + ["--bands", "2", "--out", "k", "--overwrite"]) == 2
    assert sorted(p.name for p in (cwd / "k").iterdir()) == ["keep.txt"]


def test_broken_preset_table_is_one_clean_line(tmp_path):
    import os
    import subprocess
    env = dict(os.environ, AJSLICE_NOZZLES=str(tmp_path / "missing.json"),
               PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    run = lambda *args: subprocess.run([sys.executable, "-m", "ajslice.cli", *args], capture_output=True, text=True,
                                       env=env, cwd=str(tmp_path))
    r = run("params", *TYPED[2:])
    assert r.returncode == 2 and "Traceback" not in r.stderr
    assert r.stderr.startswith("error: nozzle preset table could not be read") and len(r.stderr.splitlines()) == 1
    r = run("prg-check", str(R15), "--expect", "2430")                           # needs no preset
    assert r.returncode == 0, r.stderr


def test_derived_command_name_is_announced(cwd, capsys):
    stl = cwd / "2D part.stl"
    trimesh.creation.cylinder(radius=0.03, height=0.01, sections=24).export(str(stl))
    assert main(["slice", str(stl), *TYPED, "--out", "n"]) == 0
    out = capsys.readouterr().out
    assert "command name M_2D_part from file name '2D part.stl'" in out and (cwd / "n" / "M_2D_part.lsp").is_file()
    assert main(["slice", str(stl), *TYPED, "--name", "Typed_Name", "--out", "t"]) == 0
    assert "command name" not in capsys.readouterr().out


def test_prog_is_ajslice_under_the_console_script(monkeypatch):
    assert build_parser().prog == "python3 -m ajslice.cli"                      # python -m / tests
    monkeypatch.setattr(sys, "argv", ["/venv/bin/ajslice", "--help"])
    assert build_parser().format_usage().startswith("usage: ajslice ")
    monkeypatch.setattr(sys, "argv", [r"C:\venv\Scripts\ajslice.exe"])
    assert build_parser().prog == "ajslice"
    monkeypatch.setattr(sys, "argv", ["/repo/ajslice/cli.py"])                  # python3 -m ajslice.cli
    assert build_parser().prog == "python3 -m ajslice.cli"


def test_final_line_reports_dropped_subtrace(cwd, capsys):
    # SYNTHETIC: a 20 µm fin (below the 30 µm min trace) beside a Ø60 µm pillar, 50 µm tall (mm units)
    fin = trimesh.creation.box(extents=[0.5, 0.02, 0.05])
    fin.apply_translation([0.3, 0.0, 0.025])
    pil = trimesh.creation.cylinder(radius=0.03, height=0.05, sections=48)
    pil.apply_translation([0.0, 0.0, 0.025])
    stl = cwd / "SYNTH_fin.stl"
    trimesh.util.concatenate([fin, pil]).export(str(stl))
    assert main(["slice", str(stl), *TYPED, "--summary-json", "--thin", "drop", "--out", "f"]) == 0  # v0.6: the v0.5 drop mode (default now widens)
    last = capsys.readouterr().out.rstrip().splitlines()[-1]
    assert "| 25 sub-trace contour(s) dropped (" in last and last.endswith("predicted features 25")
    s = _json(cwd / "f" / "SYNTH_fin_summary.json")
    # v1.6 D1 with M1: the Ø60 µm pillar (48-gon, area-equivalent W ≈ 59.91 µm) draws
    # ArcR = droplet / 2 + (W − line) / 2 ≈ 17.46 µm, which prints stroke / 2 + ArcR − droplet / 2 ≈ 29.96 µm (was ArcR 30)
    assert "(ours)" in s["calculations_note"] and s["arc_r_mm_drawn"] == pytest.approx([0.017457, 0.017457], rel=2e-3)
    hdr = (cwd / "f" / "SYNTH_fin.lsp").read_text(encoding="ascii")
    assert "25 contour(s) narrower than the 30 um min trace were DROPPED" in hdr.replace("\n;     ", " ")


# --------------------------------------------------------------------------- v0.3 (P6)
# estimate first; above progress.LAYER_CONFIRM layers / SECONDS_CONFIRM s → exit 2 unless --yes; --auto-scale;
# --workers; `estimate` subcommand; summary.json gains failure_ranges / layer_status_counts / estimate.
def _tall_pillar(cwd: Path, h_mm: float) -> Path:
    """SYNTHETIC: Ø60 µm vertical cylinder, h_mm tall (mm units)."""
    p = cwd / "SYNTH_tall.stl"
    trimesh.creation.cylinder(radius=0.03, height=h_mm, sections=24).export(str(p))
    return p


def test_slice_prints_the_estimate_and_progress(cwd, pillar_stl, capsys):
    assert main(["slice", str(pillar_stl), *TYPED, "--summary-json", "--workers", "1", "--out", "s"]) == 0
    err = capsys.readouterr().err
    est = [ln for ln in err.splitlines() if ln.startswith("estimate:")]
    assert len(est) == 1 and "20 layers, height 40.0 µm, scale x1" in est[0] and "est. time ~" in est[0]
    assert err.index("estimate:") < err.index("[slice]")                    # the estimate comes first
    for stage in ("[load]", "[slice]", "[classify]", "[support]", "[done]"):
        assert stage in err
    s = _json(cwd / "s" / "SYNTH_pillar_summary.json")
    assert s["layer_status_counts"] == {"ok": 20, "info": 0, "warn": 0, "fail": 0} and s["failure_ranges"] == []
    assert s["workers"] == 1 and s["estimate"]["n_layers"] == 20 and s["estimate"]["actual_seconds"] > 0
    assert s["estimate"]["needs_confirmation"] is False


def test_slice_above_the_limit_stops_unless_yes(cwd, capsys):
    stl = _tall_pillar(cwd, 6.03)                                            # 3,015 layers > 3,000
    assert main(["slice", str(stl), *TYPED, "--summary-json", "--out", "big"]) == 2
    err = capsys.readouterr().err
    assert "NEEDS CONFIRMATION" in err and "3,015 layers > 3,000" in err and "--yes" in err
    assert err.strip().splitlines()[-1].startswith("error: this slice is above the confirmation limit")
    assert not (cwd / "big").exists()                                        # nothing sliced or written
    assert main(["slice", str(stl), *TYPED, "--summary-json", "--yes", "--out", "big"]) == 0
    s = _json(cwd / "big" / "SYNTH_tall_summary.json")
    assert s["layers"] == 3015 == s["predicted_features"] and s["estimate"]["needs_confirmation"] is True


def test_auto_scale_uses_the_suggestion(cwd, synth, capsys):
    from ajslice.pipeline import suggest_scale
    from ajslice.model import ProcessProfile
    stl = synth("SYNTH_minscale_two_prisms")
    sug = suggest_scale(trimesh.load(stl, force="mesh"), ProcessProfile.from_nozzle(300, arc_diameter_um=30.0,
                                                                                    layer_height_um=2.0,
                                                                                    critical_angle_deg=40.0))
    assert main(["slice", str(stl), *TYPED, "--auto-scale", "--summary-json", "--out", "a"]) in (0, 1)
    err = capsys.readouterr().err
    assert f"suggested scale: x{sug.scale:.6g}" in err and "method: min-printable-scale" in err
    s = _json(cwd / "a" / "SYNTH_minscale_two_prisms_summary.json")
    assert f"x{sug.scale:.6g}" in s["scale_note"] and s["estimate"]["auto_scale"]["scale"] == sug.scale
    assert s["layers"] == sug.n_layers
    assert main(["slice", str(stl), *TYPED, "--auto-scale", "--height", "200", "--out", "b"]) in (0, 1)
    assert "--auto-scale ignored" in capsys.readouterr().err


def test_workers_flag(cwd, pillar_stl, capsys):
    assert main(["slice", str(pillar_stl), *TYPED, "--workers", "0", "--out", "w0"]) == 2
    assert "--workers must be ≥ 1" in capsys.readouterr().err and not (cwd / "w0").exists()
    assert main(["slice", str(pillar_stl), *TYPED, "--workers", "2", "--out", "w2"]) == 0   # small: stays serial


def test_estimate_subcommand_prints_estimate_and_suggestion(cwd, synth, capsys):
    stl = synth("SYNTH_cyl_vertical_d60_h400")
    assert main(["estimate", str(stl), *TYPED, "--json"]) == 0
    out = capsys.readouterr().out
    assert "estimate as loaded (no scaling): 200 layers, height 400.0 µm, scale x1" in out
    # P-F3: a Ø60 µm pillar prints as loaded (200 layers ≤ 3,000) → the suggestion keeps it at x1
    assert "suggested scale: x1 (exact 1.0) → height 400.0 µm, 200 layers (--scale 1.0) — the model already prints" in out
    assert "method: as loaded (x1): the model already prints" in out and "min-printable-scale" in out
    assert "estimate at the suggested scale:" not in out and "| predicted features n/a" in out.splitlines()[-1]
    d = json.loads(out[out.index("{"):out.rindex("}") + 1])
    assert d["estimate"]["n_layers"] == 200 and d["suggestion"]["scale"] == 1.0
    assert d["estimate_at_suggested_scale"] == d["estimate"]                # the suggestion is the size estimated
    assert list(cwd.iterdir()) == []                                         # nothing written
    two = synth("SYNTH_minscale_two_prisms")                                 # needs scaling: x1.5075
    assert main(["estimate", str(two), *TYPED, "--json"]) == 0
    out = capsys.readouterr().out
    assert "estimate at the suggested scale:" in out
    d = json.loads(out[out.index("{"):out.rindex("}") + 1])
    assert d["estimate_at_suggested_scale"]["scale"] == d["suggestion"]["scale"] != 1.0
    assert main(["estimate", str(stl), *TYPED, "--height", "6030"]) == 0
    assert "3,015 layers" in capsys.readouterr().out
    assert main(["estimate", str(stl), *TYPED, "--height", "40", "--scale", "2"]) == 2



# --------------------------------------------------------------------------- v0.3 fix round (P-F2, P-F3)
def test_auto_scale_and_the_printed_scale_give_identical_lsp_bytes(cwd, synth, capsys):
    """P-F2: `estimate` / `--auto-scale` print the exact float (repr); pasting it as --scale reproduces the plan."""
    import re
    from ajslice.model import ProcessProfile
    from ajslice.pipeline import suggest_scale
    stl = synth("SYNTH_minscale_two_prisms")
    sug = suggest_scale(trimesh.load(stl, force="mesh"),
                        ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0))
    assert main(["estimate", str(stl), *TYPED]) == 0
    out = capsys.readouterr().out
    printed = re.search(r"\(--scale ([0-9.e+-]+)\)", out).group(1)
    assert printed == repr(sug.scale) and float(printed) == sug.scale and f"--scale {printed} …" in out
    assert main(["slice", str(stl), *TYPED, "--auto-scale", "--summary-json", "--out", "a"]) in (0, 1)
    err = capsys.readouterr().err
    assert f"(--scale {printed})" in err
    assert main(["slice", str(stl), *TYPED, "--scale", printed, "--summary-json", "--out", "b"]) in (0, 1)
    name = "SYNTH_minscale_two_prisms"
    assert (cwd / "a" / f"{name}.lsp").read_bytes() == (cwd / "b" / f"{name}.lsp").read_bytes()
    sa, sb = _json(cwd / "a" / f"{name}_summary.json"), _json(cwd / "b" / f"{name}_summary.json")
    assert (sa["layers"], sa["predicted_features"]) == (sb["layers"], sb["predicted_features"]) == \
        (sug.n_layers, sa["predicted_features"])


def test_auto_scale_keeps_a_model_that_already_prints(cwd, tmp_path, pillar_stl, capsys):
    """P-F3: a Ø60 µm × 200 µm pillar (100 layers, minutes of deposition) prints as loaded → --auto-scale slices it
    at x1.  v1.3 (dated edit): no 50-layer floor, so the Ø60 µm × 40 µm pillar (20 layers as
    loaded) is kept at x1 too.  Was (v0.4): scaled UP to x2.5 (100 µm, 50 layers), with a note."""
    tall = tmp_path / "SYNTH_pillar200.stl"
    trimesh.creation.cylinder(radius=0.03, height=0.2, sections=48).export(str(tall))
    assert main(["slice", str(tall), *TYPED, "--auto-scale", "--summary-json", "--out", "k"]) == 0
    err = capsys.readouterr().err
    assert "suggested scale: x1 (exact 1.0)" in err and "kept at x1" in err
    s = _json(cwd / "k" / "SYNTH_pillar200_summary.json")
    assert s["layers"] == 100 and "STL scaled x1 " in s["scale_note"] and s["estimate"]["auto_scale"]["scale"] == 1.0
    assert main(["slice", str(pillar_stl), *TYPED, "--auto-scale", "--summary-json", "--out", "f"]) == 0
    err = capsys.readouterr().err
    assert "suggested scale: x1 (exact 1.0)" in err and "kept at x1" in err and "50 layers" not in err
    s = _json(cwd / "f" / "SYNTH_pillar_summary.json")
    assert s["layers"] == 20 and s["estimate"]["auto_scale"]["scale"] == 1.0


# --------------------------------------------------------------------------- Windows Ctrl+Break (v0.5.4)
def test_break_cancels_like_ctrl_c_on_windows(monkeypatch):
    """cli._break_cancels: on Windows, SIGBREAK (Ctrl+Break / CTRL_BREAK_EVENT) raises KeyboardInterrupt — the same
    'cancelled, nothing was written' path as Ctrl+C. Simulated here with SIGUSR1 standing in for SIGBREAK."""
    import os
    import signal
    import sys

    from ajslice import cli
    if not hasattr(signal, "SIGUSR1"):
        pytest.skip("needs a POSIX signal to stand in for SIGBREAK")
    old = signal.getsignal(signal.SIGUSR1)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(signal, "SIGBREAK", signal.SIGUSR1, raising=False)
    try:
        cli._break_cancels()
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), signal.SIGUSR1)
            for _ in range(100):                     # the handler runs between bytecodes
                pass
    finally:
        signal.signal(signal.SIGUSR1, old)


def test_break_cancels_is_a_no_op_off_windows(monkeypatch):
    import signal
    import sys

    from ajslice import cli
    monkeypatch.setattr(sys, "platform", "linux")
    before = signal.getsignal(signal.SIGINT)
    cli._break_cancels()
    assert signal.getsignal(signal.SIGINT) is before
