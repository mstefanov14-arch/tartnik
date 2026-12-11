"""
Check 10 — robustness: non-watertight mesh, mesh below z = 0, tiny model (all sub-trace), huge layer
count, PLY / OBJ input, bad CLI input (missing file, unknown nozzle, non-empty --out without
--overwrite, …) → clean errors, no tracebacks for user errors, nothing lost silently.
"""
from __future__ import annotations

import numpy as np
import pytest
import trimesh

from . import _bt

U = ["--droplet", 30, "--layer", 2, "--crit", 40]


def _clean_error(r):
    assert r.rc == 2, f"rc={r.rc}\n{r.both}"
    assert "Traceback" not in r.both
    assert r.err.strip().splitlines()[-1].startswith(("error:", "usage:")) or "error:" in r.err


# ---------------------------------------------------------------- meshes
def test_small_hole_is_repaired_and_sliced(tmp_path):
    m = _bt.tilted_cylinder(90, h_um=40, sections=32)
    keep = np.ones(len(m.faces), bool)
    keep[0] = False                                           # one missing triangle
    stl = _bt.write_mesh(trimesh.Trimesh(m.vertices, m.faces[keep], process=False), tmp_path / "BT_SYNTH_hole1.stl")
    r = _bt.cli("slice", stl, *U, "--summary-json", "--out", tmp_path / "o")
    assert r.rc == 0 and "Traceback" not in r.both, r.both
    s = _bt.summary(tmp_path / "o", "BT_SYNTH_hole1")
    assert s["columns"] == 1 and s["predicted_features"] == 20, s["notes"]
    assert s["repairs"], "the repair must be reported"


def test_unrepairable_open_mesh_is_flagged_not_silent(tmp_path):
    """Six side triangles removed: the slices cannot close, the whole pillar disappears.  The user must be
    told by a flag (the warnings panel and the CLI's FAIL/WARN count read flags), not only by a note."""
    m = _bt.tilted_cylinder(90, h_um=100, sections=32)
    keep = np.ones(len(m.faces), bool)
    keep[:6] = False
    stl = _bt.write_mesh(trimesh.Trimesh(m.vertices, m.faces[keep], process=False), tmp_path / "BT_SYNTH_open.stl")
    r = _bt.cli("slice", stl, *U, "--summary-json", "--out", tmp_path / "o")
    assert "Traceback" not in r.both
    assert "not watertight" in r.err, "stderr must say the mesh is open"
    s = _bt.summary(tmp_path / "o", "BT_SYNTH_open")
    assert s["open_contours"] > 0 and any("not watertight" in n for n in s["notes"])
    warn_or_fail = {k: v for k, v in s["flag_counts"].items() if k.startswith(("warn:", "fail:"))}
    assert warn_or_fail, (f"0 features from a 100 µm pillar but FAIL 0 WARN 0 — open contours are only a note; "
                          f"CLI said: {r.out.strip().splitlines()[-1]}")


def test_mesh_below_z0_is_lifted_and_said(tmp_path):
    m = _bt.tilted_cylinder(90, h_um=100)
    m.apply_translation([0, 0, -0.05])
    stl = _bt.write_mesh(m, tmp_path / "BT_SYNTH_below.stl")
    r = _bt.cli("slice", stl, *U, "--summary-json", "--out", tmp_path / "o")
    assert r.rc == 0
    s = _bt.summary(tmp_path / "o", "BT_SYNTH_below")
    assert s["layers"] == 50 and s["columns"] == 1
    assert "below z=0" in s["scale_note"] and any("below z = 0" in n for n in s["notes"])
    assert "50.0 um below z=0" in (tmp_path / "o" / "BT_SYNTH_below.lsp").read_text()


def test_tiny_model_all_subtrace(tmp_path):
    stl = _bt.write_mesh(_bt.tilted_cylinder(90, d_um=10, h_um=40), tmp_path / "BT_SYNTH_tiny.stl")
    r = _bt.cli("slice", stl, *U, "--summary-json", "--thin", "drop", "--out", tmp_path / "o")  # v0.6: the v0.5 drop mode (default now widens, process rule)
    # parent edit (v0.4.2, 2026-10-25): a layer whose design is all narrower than the min trace is a DROPPED FAIL (process rule:
    # a plan that prints nothing must be loud) → exit 1 = FAIL flags present, outputs still written
    assert r.rc == 1 and "Traceback" not in r.both
    s = _bt.summary(tmp_path / "o", "BT_SYNTH_tiny")
    assert s["flag_counts"].get("fail:DROPPED") == 20
    assert s["predicted_features"] == 0 and s["dropped_subtrace"] == 20
    L = _bt.parse_lsp(tmp_path / "o" / "BT_SYNTH_tiny.lsp")
    assert L.header_predicted == 0 and _bt.paren_balance(L.text) == (0, 0)


def test_huge_layer_count(tmp_path):
    """Ø60 µm × 20 mm pillar at 2 µm → 10,000 layers, 4 bands."""
    stl = _bt.write_mesh(_bt.tilted_cylinder(90, h_um=20000, sections=24), tmp_path / "BT_SYNTH_tall.stl")
    # parent edit 2026-10-24 (v0.3): > 3,000 layers now needs confirmation (maintainer) -> without --yes the CLI stops, writes nothing
    r0 = _bt.cli("slice", stl, *U, "--bands", 4, "--summary-json", "--out", tmp_path / "o0", timeout=300)
    assert r0.rc == 2 and not list((tmp_path / "o0").glob("*.lsp")), r0.both
    r = _bt.cli("slice", stl, *U, "--bands", 4, "--summary-json", "--yes", "--out", tmp_path / "o", timeout=1500)
    assert r.rc == 0, r.both
    s = _bt.summary(tmp_path / "o", "BT_SYNTH_tall")
    assert s["layers"] == 10000 and s["predicted_features"] == 10000
    assert [b["z_raise_um"] for b in s["bands"]] == [0, 5000, 10000, 15000]
    L = _bt.parse_lsp(tmp_path / "o" / "BT_SYNTH_tall_B4.lsp")
    assert len(L.arcs) == 2500 and L.arcs[-1].k == 9999


@pytest.mark.parametrize("ext", ["ply", "obj"])
def test_ply_and_obj(tmp_path, ext):
    stl = _bt.write_mesh(_bt.tilted_cylinder(60, h_um=40), tmp_path / f"BT_SYNTH_m.{ext}")
    r = _bt.cli("slice", stl, *U, "--summary-json", "--out", tmp_path / "o")
    assert r.rc == 0, r.both
    s = _bt.summary(tmp_path / "o", "BT_SYNTH_m")
    assert s["columns"] == 1 and s["predicted_features"] == 20
    assert abs(s["lean"]["columns"][0]["min_lean_deg"] - 60) < 1


# ---------------------------------------------------------------- bad CLI input
def test_missing_file(tmp_path):
    _clean_error(_bt.cli("slice", tmp_path / "nope.stl", *U, "--out", tmp_path / "o"))
    _clean_error(_bt.cli("min-scale", tmp_path / "nope.stl", *U))
    _clean_error(_bt.cli("prg-check", tmp_path / "nope.prg", "--expect", 3))


def test_unknown_nozzle(tmp_path):
    stl = _bt.write_mesh(_bt.tilted_cylinder(90, h_um=10), tmp_path / "BT_SYNTH_x.stl")
    r = _bt.cli("slice", stl, "--nozzle", 200, *U, "--out", tmp_path / "o")
    _clean_error(r)
    assert "invalid choice" in r.err and "300" in r.err


def test_nonempty_out_needs_overwrite(tmp_path):
    stl = _bt.write_mesh(_bt.tilted_cylinder(90, h_um=10), tmp_path / "BT_SYNTH_x.stl")
    (tmp_path / "o").mkdir()
    (tmp_path / "o" / "keep.txt").write_text("mine")
    r = _bt.cli("slice", stl, *U, "--out", tmp_path / "o")
    _clean_error(r)
    assert "--overwrite" in r.err and sorted(p.name for p in (tmp_path / "o").iterdir()) == ["keep.txt"]
    r = _bt.cli("slice", stl, *U, "--out", tmp_path / "o", "--overwrite")
    assert r.rc == 0 and (tmp_path / "o" / "keep.txt").read_text() == "mine"


@pytest.mark.parametrize("args, why", [
    (["--layer", 0], "layer 0"), (["--crit", 0], "crit 0"), (["--crit", 120], "crit 120"),
    (["--droplet", -5], "negative droplet"), (["--bands", 2, "--speeds", "a,b"], "non-numeric speeds"),
    (["--speeds", "0.1,0.2"], "speeds without bands")])
def test_bad_values_rejected(tmp_path, args, why):
    stl = _bt.write_mesh(_bt.tilted_cylinder(90, h_um=10), tmp_path / "BT_SYNTH_x.stl")
    opts = {"--droplet": 30, "--layer": 2, "--crit": 40}
    opts.update(dict(zip(args[::2], args[1::2])))            # the bad value replaces / adds one option
    flat = [x for kv in opts.items() for x in kv]
    _clean_error(_bt.cli("slice", stl, *flat, "--out", tmp_path / "o"))


def test_negative_target_height_rejected(tmp_path):
    stl = _bt.write_mesh(_bt.tilted_cylinder(90, h_um=10), tmp_path / "BT_SYNTH_x.stl")
    r = _bt.cli("slice", stl, *U, "--height", -5, "--out", tmp_path / "o")
    assert r.rc == 2 and "error" in r.err.lower(), \
        f"--height -5 accepted: rc={r.rc}, wrote {sorted(p.name for p in (tmp_path / 'o').glob('*'))}\n{r.both}"


@pytest.mark.parametrize("content", [b"", b"\x00\x01garbage" * 300], ids=["empty", "garbage"])
def test_unreadable_mesh_file_is_an_error(tmp_path, content):
    f = tmp_path / "BT_bad.stl"
    f.write_bytes(content)
    r = _bt.cli("slice", f, *U, "--out", tmp_path / "o")
    assert "Traceback" not in r.both
    assert r.rc == 2 and "error" in r.err.lower(), \
        f"not a mesh, but rc={r.rc} and an empty .lsp: {sorted(p.name for p in (tmp_path / 'o').glob('*'))}\n{r.both}"


def test_bands_zero_rejected(tmp_path):
    stl = _bt.write_mesh(_bt.tilted_cylinder(90, h_um=10), tmp_path / "BT_SYNTH_x.stl")
    r = _bt.cli("slice", stl, *U, "--bands", 0, "--out", tmp_path / "o")
    assert r.rc == 2, f"--bands 0 silently ignored (rc={r.rc}; files {sorted(p.name for p in (tmp_path/'o').glob('*'))})"


def test_late_input_error_leaves_no_partial_output(tmp_path):
    """--bands 1000 on a 5-layer part is rejected — after the whole .lsp was already written, so the
    re-run with fixed input now needs --overwrite."""
    stl = _bt.write_mesh(_bt.tilted_cylinder(90, h_um=10), tmp_path / "BT_SYNTH_x.stl")
    r = _bt.cli("slice", stl, *U, "--bands", 1000, "--out", tmp_path / "o")
    _clean_error(r)
    left = sorted(p.name for p in (tmp_path / "o").glob("*")) if (tmp_path / "o").exists() else []
    assert not left, f"error exit left {left} in --out"


@pytest.mark.parametrize("content", [None, "{not json"], ids=["missing", "malformed"])
def test_bad_preset_table_env_is_a_clean_error(tmp_path, content):
    """README: 'AJSLICE_NOZZLES=/path/to/my_nozzles.json' — a typo in that path or in the JSON is a user error."""
    f = tmp_path / "my_nozzles.json"
    if content is not None:
        f.write_text(content)
    r = _bt.cli("params", "--droplet", 30, "--layer", 2, "--crit", 40, env={"AJSLICE_NOZZLES": str(f)})
    assert "Traceback" not in r.both and r.rc == 2, f"rc={r.rc}\n{r.err[-600:]}"
