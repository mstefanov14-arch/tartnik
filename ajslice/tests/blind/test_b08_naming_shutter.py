"""
Check 8 — AutoLISP syntax / naming (fact 9) and the shutter gap (fact 10): names with spaces or a
leading digit are rejected (typed --name) or sanitised (file stem) as documented; command name == file
stem in every emitted file; every Arc sweeps 350°; the start angle rotates 90° per layer.
"""
from __future__ import annotations

import math
import shutil

import pytest

from . import _bt


@pytest.mark.parametrize("bad", ["My Part", "2D_Pad", "Pad-2D", "pad.v2", "x" * 49])
def test_bad_typed_name_rejected_cleanly(tmp_path, bad):
    stl = _bt.write_mesh(_bt.tilted_cylinder(90, h_um=10), tmp_path / "BT_SYNTH_n.stl")
    r = _bt.cli("slice", stl, "--droplet", 30, "--layer", 2, "--crit", 40, "--name", bad, "--out", tmp_path / "o")
    assert r.rc == 2 and r.err.startswith("error:") and "Traceback" not in r.both
    assert not (tmp_path / "o").exists() or not any((tmp_path / "o").iterdir())
    g = _bt.cli("gen", "pad", "--dia", 1, "--passes", 1, "--droplet", 30, "--layer", 2, "--crit", 40,
                "--name", bad, "--out", tmp_path / "g")
    assert g.rc == 2 and "Traceback" not in g.both


@pytest.mark.parametrize("stem, expect", [("2D part", "M_2D_part"), ("my-part v2", "my_part_v2")])
def test_file_stem_sanitised(tmp_path, stem, expect):
    stl = _bt.write_mesh(_bt.tilted_cylinder(90, h_um=10), tmp_path / f"{stem}.stl")
    r = _bt.cli("slice", stl, "--droplet", 30, "--layer", 2, "--crit", 40, "--out", tmp_path / "o")
    assert r.rc == 0, r.both
    L = _bt.parse_lsp(tmp_path / "o" / f"{expect}.lsp")
    assert L.command == expect


def test_sanitising_is_documented():
    """The brief: 'rejected or sanitised AS DOCUMENTED'.  The stem → command-name rule (spaces → _,
    leading digit → 'M_' prefix) must be stated somewhere a user reads."""
    docs = "".join((_bt.REPO / p).read_text(encoding="utf-8") for p in ("README.md", "cowork/ajslice.md", "docs/SPEC.md") if (_bt.REPO / p).exists())
    import re
    assert re.search(r"(?<![A-Za-z])M_", docs) or "saniti" in docs.lower(), \
        "README / console doc / SPEC never say how a file stem like '2D part.stl' becomes the command name"


def test_non_ascii_stem_gives_a_legal_name(tmp_path):
    """'pièce.stl' (accented letter, common in French/German file names): the default name derived from
    the stem must be a legal command name, not an error about a name the user never typed."""
    stl = _bt.write_mesh(_bt.tilted_cylinder(90, h_um=10), tmp_path / "pièce.stl")
    r = _bt.cli("slice", stl, "--droplet", 30, "--layer", 2, "--crit", 40, "--out", tmp_path / "o")
    assert r.rc == 0 and list((tmp_path / "o").glob("*.lsp")), r.both


def test_command_name_equals_file_stem_everywhere(tmp_path):
    stl = _bt.write_mesh(_bt.tilted_cylinder(60, h_um=40), tmp_path / "BT_SYNTH_cmd.stl")
    r = _bt.cli("slice", stl, "--droplet", 30, "--layer", 2, "--crit", 40, "--bands", 3, "--name", "Strut_60",
                "--out", tmp_path / "o")
    assert r.rc == 0, r.both
    g = _bt.cli("gen", "grid", "--angles", "90,70", "--layers", 30, "--droplet", 30, "--layer", 2, "--crit", 40,
                "--bands", 2, "--out", tmp_path / "g")
    w = _bt.cli("gen", "wavy", "--dia", 1, "--passes", 2, "--droplet", 30, "--layer", 2, "--crit", 40,
                "--out", tmp_path / "w")
    assert g.rc == 0 and w.rc == 0
    files = list((tmp_path / "o").glob("*.lsp")) + list((tmp_path / "g").glob("*.lsp")) + list((tmp_path / "w").glob("*.lsp"))
    assert len(files) == 4 + 3 + 1
    for f in files:
        L = _bt.parse_lsp(f)
        assert L.command == f.stem, (f.name, L.command)
        assert L.text.count("(defun c:") == 1
        assert f"type {f.stem}" in L.text
        assert L.command[0].isalpha() and " " not in L.command


def test_350_sweep_and_90_rotation(tmp_path):
    stl = _bt.write_mesh(_bt.tilted_cylinder(75, h_um=60), tmp_path / "BT_SYNTH_sh.stl")
    r = _bt.cli("slice", stl, "--droplet", 30, "--layer", 2, "--crit", 40, "--out", tmp_path / "o")
    assert r.rc == 0
    L = _bt.parse_lsp(tmp_path / "o" / "BT_SYNTH_sh.lsp")
    assert len(L.arcs) == 30
    for a in L.arcs:
        assert math.degrees(a.a1 - a.a0) == pytest.approx(350.0, abs=1e-3)
        assert math.degrees(a.a0) == pytest.approx((a.k * 90) % 360, abs=1e-3)
    assert [round(math.degrees(a.a0)) for a in L.arcs[:5]] == [0, 90, 180, 270, 0]
    assert not [f for f in _bt.run_pipeline(_bt.tilted_cylinder(75, h_um=60)).plan.flags if f.code == "SHUTTER"]


def test_changed_sweep_is_warned(tmp_path):
    stl = _bt.write_mesh(_bt.tilted_cylinder(90, h_um=10), tmp_path / "BT_SYNTH_sw.stl")
    r = _bt.cli("slice", stl, "--droplet", 30, "--layer", 2, "--crit", 40, "--sweep", 360, "--summary-json",
                "--out", tmp_path / "o")
    s = _bt.summary(tmp_path / "o", "BT_SYNTH_sw")
    assert s["flag_counts"].get("warn:SHUTTER") == 1
    L = _bt.parse_lsp(tmp_path / "o" / "BT_SYNTH_sw.lsp")
    assert all(math.degrees(a.a1 - a.a0) == pytest.approx(360.0, abs=1e-3) for a in L.arcs)
