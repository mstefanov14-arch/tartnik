"""
Check 9 — the lab route: the run sheet and every .lsp header describe AutoCAD → APPLOAD → command →
VMTools extension → .prg with NO DXF step; the band checklist is present (README wording).
"""
from __future__ import annotations

import re

import pytest

from . import _bt

ROUTE = ["AutoCAD", "APPLOAD", "VMTools extension", ".prg"]


@pytest.fixture(scope="module")
def out():
    d = _bt.SCRATCH / "b09"
    import shutil
    shutil.rmtree(d, ignore_errors=True)
    stl = _bt.write_mesh(_bt.tilted_cylinder(60, h_um=40), d / "BT_SYNTH_route.stl")
    r = _bt.cli("slice", stl, "--droplet", 30, "--layer", 2, "--crit", 40, "--bands", 3, "--dxf",
                "--summary-json", "--out", d / "o")
    assert r.rc == 0, r.both
    return d / "o"


def _in_order(text, words):
    pos = -1
    for w in words:
        i = text.find(w, pos + 1)
        if i < 0:
            return False
        pos = i
    return True


def test_headers_state_route_without_dxf(out):
    lsps = sorted(out.glob("*.lsp"))
    assert len(lsps) == 4
    for f in lsps:
        hdr = "\n".join(_bt.parse_lsp(f).header_lines)
        route = next(ln for ln in hdr.splitlines() if "LAB ROUTE" in ln)
        assert _in_order(route, ROUTE), route
        assert "dxf" not in hdr.lower(), f"{f.name}: the header mentions DXF"
        assert "dxf" not in f.read_text().lower()


def test_runsheet_route_checklist_no_dxf(out):
    sheet = (out / "BT_SYNTH_route_runsheet.md").read_text(encoding="utf-8")
    assert "dxf" not in sheet.lower(), "run sheet mentions DXF"
    route = next(ln for ln in sheet.splitlines() if ln.startswith("**Lab route:**"))
    assert _in_order(route, ["AutoCAD", "APPLOAD", "VMTools extension", ".prg"])
    # the README's checklist, word for word, with <name> and Bn filled in
    readme = (_bt.REPO / "README.md").read_text(encoding="utf-8")
    m = re.search(r"> (B1 → Bn in order;.*?)\n> (.*?)\n> (.*?run\.)", readme, re.S)
    want = " ".join(m.groups()).replace("`", "").replace("<name>", "BT_SYNTH_route").replace("B1 → Bn", "B1 → B3")
    assert want in sheet, f"run sheet checklist differs from README:\n{want}"
    for i in (1, 2, 3):
        block = sheet.split(f"### Band {i}")[1].split("###")[0]
        assert _in_order(block, ["APPLOAD", f"type `BT_SYNTH_route_B{i}`", "VMTools extension", ".prg",
                                 "confirm feature count", "set scan speed", "RAISE nozzle Z", "run"]), block


def test_band_headers_carry_checklist(out):
    for i in (1, 2, 3):
        hdr = "\n".join(_bt.parse_lsp(out / f"BT_SYNTH_route_B{i}.lsp").header_lines)
        flat = re.sub(r"\s*\n;\s*", " ", hdr)
        assert "BAND CHECKLIST:" in flat
        assert _in_order(flat.split("BAND CHECKLIST:")[1], ["APPLOAD", "VMTools extension", ".prg",
                                                           "confirm feature count", "set scan speed", "raise Z", "run"])


def test_summary_route_and_optional_dxf(out):
    s = _bt.summary(out, "BT_SYNTH_route")
    assert _in_order(s["lab_route"], ROUTE) and "dxf" not in s["lab_route"].lower()
    assert "dxf" not in s["band_checklist"].lower()
    assert (out / "BT_SYNTH_route.dxf").is_file()      # the archive copy exists only because --dxf was given


def test_console_and_readme_route_no_dxf_step():
    readme = (_bt.REPO / "README.md").read_text(encoding="utf-8")
    route = readme.split("## The lab route")[1].split("##")[0]
    assert _in_order(route, ["AutoCAD", "APPLOAD", "VMTools extension", ".prg"])
    assert "never appears in this route" in route
    cpath = _bt.REPO / "cowork" / "ajslice.md"
    if not cpath.exists():
        pytest.skip("Internal cowork/ajslice.md excluded from public repository")
    console = cpath.read_text(encoding="utf-8")
    assert "Never offer DXF as a route" in console
