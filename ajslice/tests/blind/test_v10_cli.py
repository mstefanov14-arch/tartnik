"""
Blind QA (v1.0) — the new command-line entries: `optimize` (input checks before any work, the source never changed),
`coverage` (the per-layer coverage block, JSON and picture) and `gen joint-coupon` (test_v10_coupons covers its
files).  Never `--yes`.
"""
from __future__ import annotations

import hashlib
import json

import pytest

from ajslice.tests.blind.test_v10_common import FIX, OPT_FIX, cli

HULL = OPT_FIX / "SYNTH_hull.stl"


@pytest.mark.parametrize("args,needle", [
    (["--candidates", "5"], "candidates"),
    (["--height", "0"], "height"),
    (["--max-width", "-3"], "width"),
    (["--crit", "120"], "crit"),
])
def test_optimize_rejects_bad_input_before_working(tmp_path, args, needle):
    out = tmp_path / "o"
    r = cli("optimize", HULL, "--intent", "solid", "--out", out, *args, timeout=120)
    assert r.returncode == 2, (r.returncode, r.stderr[-400:])
    assert "error" in r.stderr.lower() and needle in r.stderr.lower()
    assert not out.exists() or not any(out.iterdir())


def test_optimize_refuses_a_non_empty_out_and_a_missing_mesh(tmp_path):
    out = tmp_path / "o"
    out.mkdir()
    (out / "x.txt").write_text("keep me")
    r = cli("optimize", HULL, "--intent", "solid", "--out", out, timeout=120)
    assert r.returncode == 2 and (out / "x.txt").read_text() == "keep me"
    r = cli("optimize", tmp_path / "nope.stl", "--intent", "solid", "--out", tmp_path / "o2", timeout=120)
    assert r.returncode == 2


def test_optimize_needs_an_intent(tmp_path):
    r = cli("optimize", HULL, "--out", tmp_path / "o", timeout=60)
    assert r.returncode == 2 and "intent" in r.stderr


def test_optimize_never_changes_the_source(tmp_path):
    src = tmp_path / "hull.stl"
    src.write_bytes(HULL.read_bytes())
    h0 = hashlib.sha256(src.read_bytes()).hexdigest()
    r = cli("optimize", src, "--intent", "solid", "--height", "150", "--candidates", "1", "--out", tmp_path / "o",
            timeout=1800)
    assert hashlib.sha256(src.read_bytes()).hexdigest() == h0
    assert r.returncode in (0, 1), r.stderr[-600:]
    s = json.loads((tmp_path / "o" / "optimize_summary.json").read_text())
    assert len(s["candidates"]) == 1
    lsp = next((tmp_path / "o").rglob("*.lsp")).read_text(errors="replace")
    assert "optimized:" in lsp                                   # PLAN §3 E: provenance "optimized: …"


def test_coverage_cli_prints_a_block_and_a_picture(tmp_path):
    png = tmp_path / "c.png"
    r = cli("coverage", HULL, "--nozzle", "300-LFP", "--height", "40", "--k", "0,5", "--json", "--png", png,
            timeout=600)
    assert r.returncode == 0, r.stderr[-600:]
    j, _end = json.JSONDecoder().raw_decode(r.stdout[r.stdout.index("{"):])
    cov = j["coverage"]
    assert [L["k"] for L in cov["layers"]] == [0, 5]
    for L in cov["layers"]:
        assert 0.0 <= L["coverage"] <= 1.0 and L["largest_gap_um"] >= 0.0
    assert png.read_bytes()[:4] == b"\x89PNG"


def test_coverage_cli_without_a_filled_layer_says_why(tmp_path):
    r = cli("coverage", FIX / "SYNTH_cyl_vertical_d60_h400.stl", "--nozzle", "300-LFP", "--height", "40", timeout=300)
    assert r.returncode in (0, 2)
    assert "no filled layer" in (r.stdout + r.stderr)
