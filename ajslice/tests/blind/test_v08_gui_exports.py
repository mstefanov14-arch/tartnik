"""
Blind QA (v0.8 desktop app) — every file the app writes, compared with what the CLI writes for the same inputs
(README *CLI quick start*, *Calibration coupon*; brief: "same bytes or same content").  Saves go through the Export
sheet's own buttons with the file dialogs stubbed.
"""
from __future__ import annotations

import csv
import io
import json
import re
import zipfile

import pytest

pytest.importorskip("PySide6")

from ajslice.tests.blind.test_v08_gui_common import (TILT30, cli, click_slice, load, pump, settle, type_into,  # noqa
                                                     wait, win)  # noqa: F401  (fixture)

#: (2026-11-14): one window for this module, reset
#: between tests, and the app's slices shared (test_v08_gui_common.win, ajslice/tests/test_v17_t4.py)
SHARED_WINDOW = True


@pytest.fixture(scope="module")
def _cli_runs(tmp_path_factory):
    """(2026-11-14): a CLI run with the same arguments is made once per file, into a folder of the
    module's; each test reads it (none writes there)."""
    runs = {}

    def run(*args):
        if args not in runs:
            out = tmp_path_factory.mktemp("cli")
            runs[args] = (cli(*args, "--out", out), out)
        return runs[args]
    return run


@pytest.fixture
def sliced(win, tmp_path, _cli_runs):
    """TILT30 at its suggestion (×1) through the app, and the CLI's `slice` with the same inputs."""
    load(win, TILT30)
    click_slice(win)
    win.open_export()
    sh = win._export_sheet
    assert wait(lambda: sh.bundle is not None and sh.bands is not None and sh.sheet_png is not None, 120)
    r, out = _cli_runs("slice", TILT30, "--nozzle", "300", "--droplet", "30", "--layer", "2", "--crit", "40",
                       "--scale", repr(float(win.ps.key[4])), "--bands", "4", "--sheet", "--summary-json",
                       "--plan-json", "--dxf", "--yes")
    assert r.returncode in (0, 1), r.stderr[-2000:]
    return win, sh, out


def _save(win, button):
    n = len(win.dialogs.saved)
    button.click()
    pump(0.05)
    assert len(win.dialogs.saved) == n + 1, "the button did not save a file"
    return win.dialogs.saved[-1]


def _entities(dxf: bytes) -> bytes:
    i = dxf.index(b"ENTITIES")
    return dxf[i:dxf.index(b"ENDSEC", i)]


def test_lsp_is_byte_identical_to_the_cli(sliced):
    win, sh, out = sliced
    p = _save(win, sh.r_lsp.btn)
    assert p.read_bytes() == (out / p.name).read_bytes()


def test_band_files_and_run_sheet_are_byte_identical_to_the_cli(sliced):
    win, sh, out = sliced
    z = _save(win, sh.b_zip)
    with zipfile.ZipFile(z) as zf:
        members = {n: zf.read(n) for n in zf.namelist()}
    for n, data in members.items():
        if n.endswith((".lsp", "_runsheet.md")):
            assert data == (out / n).read_bytes(), n
    rs = _save(win, sh.b_rs)
    assert rs.read_bytes() == (out / rs.name).read_bytes()


def test_dxf_has_the_cli_entities(sliced):
    win, sh, out = sliced
    p = _save(win, sh.r_dxf.btn)
    assert _entities(p.read_bytes()) == _entities((out / p.name).read_bytes())


def test_contact_sheet_is_the_layer_sweep_sheet(sliced):
    from ajslice.preview.frames import LayerSweep
    win, sh, out = sliced
    p = _save(win, sh.b_sheet)
    ps = win.ps
    assert p.read_bytes() == LayerSweep(ps.plan, layer_status=ps.statuses or None).contact_sheet(12)


def test_summary_json_is_the_cli_summary(sliced):
    """The Export sheet says: 'summary.json — SliceResult.summary() + the files — the CLI's <name>_summary.json.'"""
    win, sh, out = sliced
    p = _save(win, sh.r_sum.btn)
    mine = json.loads(p.read_text())
    theirs = json.loads((out / p.name).read_text())
    missing = sorted(set(theirs) - set(mine))
    assert not missing, f"keys of the CLI's summary.json missing from the app's: {missing}"


def test_band_saves_follow_the_band_inputs(sliced):
    """An invalid band count must not leave Save .zip / folder / run sheet saving the previous bands."""
    win, sh, out = sliced
    type_into(sh.n_bands, "0")
    pump(0.6)
    win.bg.wait_idle(30)
    assert not sh.n_bands.isValid()
    assert not sh.b_zip.isEnabled(), "Save .zip… still saves the previous 4-band zip after an invalid band count"


def test_per_band_speeds_and_droplets_reach_the_band_files(sliced):
    from ajslice.ui import _helpers as H
    win, sh, out = sliced
    type_into(sh.n_bands, "3")
    type_into(sh.speeds, "0.2, 0.25, 0.3")
    type_into(sh.drops, "30, 27, 24")
    pump(0.6)
    win.bg.wait_idle(60)
    pump(0.1)
    ref = H.build_bands(win.ps.plan, win.ps.summary, 3, "0.2, 0.25, 0.3", "30, 27, 24", True, with_dxf=False)
    assert sh.bands.rows == ref.rows
    assert [r["speed_mm_s"] for r in sh.bands.rows] == [0.2, 0.25, 0.3]
    with zipfile.ZipFile(_save(win, sh.b_zip)) as zf:
        b3 = zf.read(f"{win.ps.plan.name}_B3.lsp").decode()
    # 2026-12-11 (1.9): the droplet is called the arc diameter wherever the user meets it (the band file's header)
    assert "arc diameter 24.0 um" in b3


def test_layer_frames_are_written_where_chosen(sliced, tmp_path):
    win, sh, out = sliced
    folder = tmp_path / "frames"
    sh.frames_dir.setText(str(folder))
    type_into(sh.step, "50")
    sh._frames_label()
    assert sh.b_frames.text() == "Save 4 file(s)"
    sh.b_frames.click()
    assert wait(lambda: folder.is_dir() and len(list(folder.glob("*.png"))) == 4, 120)


def _generate(win, kind):
    win.set_source("param")
    win.struct_card.kind.set_current(kind)
    win.struct_card._kind_picked(kind)
    win.inspector.action.primary.click()
    pump(0.1)
    win.bg.wait_idle(300)
    settle(win)
    assert win.ps is not None and win.ps.kind == "param"


def test_coupon_files_and_fit_are_byte_identical_to_the_cli(win, tmp_path):
    win.settings.confirm.setChecked(True)                       # = --droplet 30 --layer 2 --crit 40
    settle(win)
    _generate(win, "coupon")
    sc = win.struct_card
    csvp = _save(win, sc.b_sheet)
    mapp = _save(win, sc.b_map)
    win.open_export()
    sh = win._export_sheet
    assert wait(lambda: sh.bundle is not None, 120)
    lsp = _save(win, sh.r_lsp.btn)
    sh.close_sheet()
    out = tmp_path / "cli"
    r = cli("gen", "coupon", "--nozzle", "300", "--droplet", "30", "--layer", "2", "--crit", "40", "--out", out)
    assert r.returncode == 0, r.stderr[-2000:]
    for p in (lsp, csvp, mapp):
        assert p.read_bytes() == (out / p.name).read_bytes(), p.name
    # the fit of a filled sheet (synthetic measurements, test_calibration's recipe) = calibrate-fit
    rows = list(csv.DictReader(io.StringIO(csvp.read_text())))
    for rr in rows:
        n, g, m = int(rr["n_layers"] or 0), rr["group"], rr["measure"]
        rr["measured"] = {("line", "width"): "52", ("wall", "width"): "58", ("pillar", "diameter"): "62",
                          ("wall", "height"): f"{1.5 + 2.4 * n}", ("pillar", "height"): f"{1.8 * n}",
                          ("pad", "thickness"): f"{3.1 * n}"}.get((g, m), "")
        if g == "gap":
            rr["measured"] = "yes" if float(rr["feature_id"][1:]) >= 60 else "no"
        if g == "angle" and m == "stands":
            rr["measured"] = "yes" if float(rr["feature_id"][1:]) >= 50 else "no"
    filled = tmp_path / "SYNTH_filled.csv"
    with open(filled, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    win.dialogs.opens.append(str(filled))
    sc.b_load.click()
    sc.pid.setText("300-QA-SYNTH")
    sc.ink.setText("SYNTH-INK")
    sc.b_fit.click()
    table = _save(win, sc.b_preset)
    r = cli("calibrate-fit", filled, "--base", "300", "--id", "300-QA-SYNTH", "--ink", "SYNTH-INK", "--out",
            tmp_path / "cli_nozzles.json")
    assert r.returncode == 0, r.stderr[-2000:]
    assert table.read_bytes() == (tmp_path / "cli_nozzles.json").read_bytes()


def test_pillar_grid_lsp_is_byte_identical_to_the_cli(win, tmp_path):
    _generate(win, "grid")                                       # defaults: 90,80,70,60,50 · 4 rows · 500 µm · 100
    win.open_export()
    sh = win._export_sheet
    assert wait(lambda: sh.bundle is not None, 120)
    p = _save(win, sh.r_lsp.btn)
    out = tmp_path / "cli"
    r = cli("gen", "grid", "--angles", "90,80,70,60,50", "--rows", "4", "--cell", "500", "--layers", "100",
            "--nozzle", "300", "--name", "CriticalAngle_Sweep", "--out", out)
    assert r.returncode == 0, r.stderr[-2000:]
    assert p.read_bytes() == (out / p.name).read_bytes()


def test_parametric_summary_json_counts_the_layers_the_app_shows(win):
    """Integrity: the exported summary.json and the UI must agree on how many layers fail (coupon: ANGLE FAILs)."""
    win.settings.confirm.setChecked(True)
    settle(win)
    _generate(win, "coupon")
    shown = int(re.match(r"([\d,]+) fail", win.statusbar_w.counts["fail"].text()).group(1).replace(",", ""))
    assert shown > 0
    win.open_export()
    sh = win._export_sheet
    assert wait(lambda: sh.bundle is not None, 120)
    summary = json.loads(_save(win, sh.r_sum.btn).read_text())
    assert summary.get("layer_status_counts", {}).get("fail") == shown, summary.get("layer_status_counts")
