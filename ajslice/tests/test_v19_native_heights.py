"""
Height data read on its own (1.9): a height export loaded with its own scale — the sample pitch and the z unit from
its header, or the pitch given — into a height map with no screenshot and no colours, registered on the design (the
features are the high points) and measured.  A pitch is never guessed.

SYNTHETIC exports written in the tests (small grids, and the coupon's pillar and wall ladders drawn with KNOWN
heights by `calib_images.synth.whole_coupon_image`).  The instrument's own format is not known yet: the test waiting
for a sample export skips until one is placed in the evidence folder (`AJSLICE_PRINT_EVIDENCE`/native_export/).
"""
from __future__ import annotations

import csv
import io
import os
from pathlib import Path

import numpy as np
import pytest

from ajslice import calibration as C
from ajslice import calib_images as ci
from ajslice.calib_images import heightdata as hd
from ajslice.calib_images import synth
from ajslice.calib_images.types import FeatureMap
from ajslice.model import ProcessProfile

PRESETS = [pytest.param("300-LFP", id="300-LFP"), pytest.param(300, id="300")]


def _write(p: Path, header: str, z, sep=",", fmt="{:.1f}"):
    p.write_text(header + "".join(sep.join(fmt.format(v) for v in r) + "\n" for r in np.asarray(z)), encoding="utf-8")
    return p


@pytest.mark.tier0
def test_an_export_with_a_header_pitch_and_z_in_nm_loads_to_um_heights_and_its_scale(tmp_path):
    z_um = np.arange(20 * 30, dtype=float).reshape(20, 30) / 4.0
    p = _write(tmp_path / "h.csv", '"Model","synthetic"\n"XY calibration","276.164","nm"\n"Unit","nm"\n', z_um * 1000)
    hm = hd.read_height_export(p)
    assert hm.source == "native" and hm.pitch_um == pytest.approx((0.276164, 0.276164))
    assert hm.z_um.shape == (20, 30) and np.allclose(hm.z_um, z_um, atol=1e-3)
    assert hm.map_box_px == (0.0, 0.0, 29.0, 19.0) and hm.colorbar_box_px == (0.0, 0.0, 0.0, 0.0)
    assert hm.z_range_um == pytest.approx((0.0, z_um.max()))
    assert "read on its own" in hm.notes[0] and "not from colours" in hm.notes[0] and "nm" in hm.notes[0]


@pytest.mark.tier0
def test_without_a_pitch_it_refuses_in_plain_words_unless_the_pitch_is_given(tmp_path):
    z = np.ones((12, 12))
    p = _write(tmp_path / "h.csv", "Height data\n", z)
    with pytest.raises(ValueError, match="gives no sample pitch .* give the pitch in µm per sample; a scale is never "
                                         "guessed"):
        hd.read_height_export(p)
    hm = hd.read_height_export(p, pitch_um=2.5)
    assert hm.pitch_um == (2.5, 2.5) and "(given)" in hm.notes[0]
    q = _write(tmp_path / "g.csv", "Pixel size: 2 um\n", z)
    hm2 = hd.read_height_export(q, pitch_um=2.5)                     # the given pitch wins, and the note says so
    assert hm2.pitch_um == (2.5, 2.5) and any("the file's header says 2 × 2 µm" in n for n in hm2.notes)
    with pytest.raises(ValueError, match="positive"):
        hd.read_height_export(p, pitch_um=0.0)


@pytest.mark.tier0
def test_header_keys_units_and_axes(tmp_path):
    f = hd.pitch_from_header
    assert f(["XY calibration [nm],276.164"])[0] == pytest.approx((0.276164, 0.276164))
    assert f(["Pitch x;0,5;um", "Pitch y;1,0;um"])[0] == (0.5, 1.0)
    assert f(["dx = 0.002 mm"])[0] == (2.0, 2.0)
    assert f(["pixel size: 1.5"])[0] == (1.5, 1.5) and "no unit named: µm [ASSUMED]" in f(["pixel size: 1.5"])[1]
    assert f(["Horizontal,1024", "Z calibration,1,nm"])[0] is None
    # an nm pitch line is not the z unit
    hdr = ['"XY calibration","276.164","nm"', "Height"]
    pitch, _, lines = f(hdr)
    assert hd.z_unit_from_header(hdr, skip=lines)[0] == 1.0
    assert hd.z_unit_from_header(["Z unit = mm"])[0] == 1e3 and hd.z_unit_from_header(["unit: nm"])[0] == 1e-3
    # different x and y pitches: resampled to square samples at the x pitch; a given z unit wins
    z = np.tile(np.arange(10.0), (10, 1))
    p = _write(tmp_path / "xy.csv", "Pitch x;0,5;um\nPitch y;1,0;um\nZ unit;mm\n", z, sep=";", fmt="{:.4f}")
    hm = hd.read_height_export(p)
    assert hm.pitch_um == (0.5, 0.5) and hm.z_um.shape == (20, 10) and np.nanmax(hm.z_um) == pytest.approx(9000.0)
    assert any("resampled to square samples" in n for n in hm.notes) and "10 × 10 samples" in hm.notes[0]
    hm_um = hd.read_height_export(p, z_unit="µm")
    assert np.nanmax(hm_um.z_um) == pytest.approx(9.0)


@pytest.mark.tier0
def test_the_screenshot_route_reads_a_grid_as_before(tmp_path):
    z = np.arange(12 * 16, dtype=float).reshape(12, 16) / 10.0
    p = tmp_path / "h.csv"
    synth.write_height_csv(p, z, header_lines=3)
    g, info = hd.read_height_grid(p)
    assert g.shape == (12, 16) and np.allclose(g, z, atol=1e-3)
    assert {k for k in info} == {"file", "rows", "cols", "unit_scale_to_um", "unit_note", "header", "n_invalid",
                                 "header_all"}
    assert info["header"] == info["header_all"][:6] and info["unit_scale_to_um"] == 1.0
    assert hd.read_instrument_export(p) is None                     # the instrument's format: not known yet


def _ladders(pre):
    prof = ProcessProfile.from_nozzle(pre)
    full = ci.coupon_map(prof)
    keep = [f for f in full.features if f.group in ("pillar", "wall", "mark") and not C.v16_row(f.id, f.group)]
    ids = {f.id for f in keep}
    return prof, FeatureMap("SYNTH_ladders", "synthetic subset of " + full.source, keep, full.kind,
                            full.layer_height_um, full.line_width_um, [],
                            [r for r in full.sheet_rows if r["feature_id"] in ids])


_EXPORTS: dict = {}


def _export(tmp_path_factory, pre):
    if pre not in _EXPORTS:
        prof, fm = _ladders(pre)
        _, _, tr = synth.whole_coupon_image(prof, um_per_px=5.0, fm=fm)
        d = tmp_path_factory.mktemp("export")
        p = _write(d / "SYNTH_height_export.csv", '"XY calibration","5000","nm"\n"Unit","nm"\n', tr["z_um"] * 1000.0)
        _EXPORTS[pre] = (p, fm, tr)
    return _EXPORTS[pre]


@pytest.mark.parametrize("pre", PRESETS)
def test_a_standalone_export_registers_on_the_design_and_its_heights_are_used(tmp_path_factory, pre):
    p, fm, tr = _export(tmp_path_factory, pre)
    out = tmp_path_factory.mktemp("proc")
    res = hd.calibrate_height_export(p, fm, out)
    assert res["registration"] is not None and res["height_map"].pitch_um == (5.0, 5.0)
    assert res["registration"].um_per_px == pytest.approx(5.0) and res["scale"].source == "native"
    n = 0
    for m in res["measurements"]:
        assert m.source == "native" and m.view == "height_map"
        t = tr["heights_um"].get(m.feature_id)
        if m.measure == "height" and m.value is not None and t is not None and t >= 5.0:
            assert m.is_accepted and abs(m.value / t - 1) <= 0.03, (m.feature_id, m.value, t)
            n += 1
    assert n >= 6, n
    rows = list(csv.DictReader(io.StringIO(Path(res["csv"]).read_text(encoding="utf-8"))))
    fit = C.fit(rows)
    assert fit.height_sources and set(fit.height_sources.values()) == {"native"}
    with pytest.raises(ValueError, match="inside the export's folder"):
        hd.calibrate_height_export(p, fm, p.parent / "out")


def test_the_command_line_reads_a_height_export_on_its_own(tmp_path_factory, capsys):
    from ajslice.cli import main
    p, fm, tr = _export(tmp_path_factory, "300-LFP")
    bare = p.parent / "SYNTH_no_pitch.csv"
    bare.write_text("\n".join(p.read_text(encoding="utf-8").splitlines()[2:]) + "\n", encoding="utf-8")
    out = tmp_path_factory.mktemp("cli")
    from ajslice.calib_images.design import feature_map_to_dict
    js = out / "SYNTH_ladders.json"                                 # the design drawn in the export
    js.write_text(__import__("json").dumps(feature_map_to_dict(fm)), encoding="utf-8")
    assert main(["calibrate-images", "--height-data", str(bare), "--coupon", str(js), "--out", str(out / "a")]) == 2
    assert "a scale is never guessed" in capsys.readouterr().err
    rc = main(["calibrate-images", "--height-data", str(p), "--coupon", str(js), "--out", str(out / "b")])
    text = capsys.readouterr().out
    assert rc == 0 and "5 µm per sample" in text and (out / "b" / "measurements.csv").is_file()
    assert "calibrate-fit" in text


@pytest.mark.tier0
def test_the_header_keys_and_the_drawing_of_the_map_are_registered():
    from ajslice import assumptions
    names = {a.name for a in assumptions.all_assumptions()}
    assert {"PITCH_KEYS", "HEIGHT_IMAGE_GAMMA"} <= names


def test_the_instrument_export_loads_with_its_own_scale():
    """Waiting for a sample export of the instrument ([MISSING]): place it in <evidence>/native_export/; its own reader
    (`heightdata.read_instrument_export`) must then recognise it and give its pitch."""
    root = os.environ.get("AJSLICE_PRINT_EVIDENCE")
    d = Path(root) / "native_export" if root else None
    files = sorted(x for x in d.iterdir() if x.is_file()) if d is not None and d.is_dir() else []
    if not files:
        pytest.skip("waiting for a sample export of the height instrument (its format is not known yet)")
    got = hd.read_instrument_export(files[0])
    assert got is not None, "the sample export is not recognised: plug its format into read_instrument_export"
    grid, info = got
    assert grid.ndim == 2 and len(info["pitch_um"]) == 2 and min(info["pitch_um"]) > 0
    hm = hd.read_height_export(files[0])
    assert hm.source == "native" and hm.pitch_um == tuple(map(float, info["pitch_um"]))
