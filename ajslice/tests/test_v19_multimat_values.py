"""1.9: the multi-material command and sheet take a critical angle, an arc diameter and a layer height.

* `ajslice multi` takes `--crit`, `--arc-diameter` (old name `--droplet`) and `--layer` (alias `--dz`) as `slice`
  does: each one given is every ink's value and is recorded as the user's; one not given is each ink's own preset
  value, and the recorded arguments and the files are as before.
* The multi-material sheet slices at the values the window's Settings show as confirmed (ticked "These are my values",
  or changed there), says them in one line, opens Settings to change them (no second copy of a value), and writes the
  files the command line writes when it is given the same values.
* Settings' *Reference pillar and wall* reaches the sheet as `multi --reference-set`: one reference set per file.

Geometry: the synthetic multi-body fixtures (SYNTH_mm_stack, SYNTH_mm_bar_posts); inks of presets 300 and 300-LFP.
The values below are test inputs, not process values."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import csv
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from ajslice import cli
from ajslice import multimat as MM
from ajslice.model import ProcessProfile, profile_asdict
from ajslice.services import multimat as MM_SVC

REPO = Path(__file__).resolve().parents[2]
FIX = REPO / "fixtures" / "synthetic_mm"
STACK = FIX / "SYNTH_mm_stack.stl"
BARS = FIX / "SYNTH_mm_bar_posts.stl"
SEGMENTS = "300:12,300-LFP:top"
BODIES = "1:300,2:300,3:300-LFP"
TYPED = {"critical_angle_deg": 47.5, "arc_diameter_um": 28.0, "layer_height_um": 2.5}     # test inputs
FLAGS = (("critical_angle_deg", "--crit"), ("arc_diameter_um", "--arc-diameter"), ("layer_height_um", "--layer"))


def _flags(values: dict) -> list[str]:
    out = []
    for key, flag in FLAGS:
        if key in values:
            out += [flag, MM_SVC._num_text(values[key])]
    return out


def _cli_files(tmp_path: Path, args: list[str], name: str) -> Path:
    out = tmp_path / f"cli_{name}"
    rc = cli.main(["multi", *args, "--name", name, "--out", str(out), "--workers", "1"])
    assert rc in (0, 1)
    return out


def _same_files(sheet_dir: Path, cli_dir: Path) -> list[str]:
    """Every file the sheet wrote equals the command line's file of that name; the command line adds only its
    provenance record."""
    mine = sorted(p.name for p in sheet_dir.iterdir())
    theirs = sorted(p.name for p in cli_dir.iterdir() if not p.name.endswith(".provenance.json"))
    assert mine and mine == theirs
    for n in mine:
        assert (sheet_dir / n).read_bytes() == (cli_dir / n).read_bytes(), n
    return mine


# --------------------------------------------------------------------------------------------- the command line
@pytest.mark.tier0
def test_multi_takes_the_three_values_like_slice():
    p = cli.build_parser()
    base = ["multi", str(STACK), "--segments", SEGMENTS]
    a = p.parse_args(base)
    assert not any(hasattr(a, k) for k in ("crit", "droplet", "layer"))       # not given: the arguments as before
    a = p.parse_args(base + ["--crit", "47.5", "--arc-diameter", "28", "--layer", "2.5"])
    assert (a.crit, a.droplet, a.layer) == (47.5, 28.0, 2.5)
    a = p.parse_args(base + ["--droplet", "28", "--dz", "2.5"])              # the old name and the alias
    assert (a.droplet, a.layer) == (28.0, 2.5)
    assert cli._multi_values(p.parse_args(base)) == {}
    assert cli._multi_values(p.parse_args(base + ["--crit", "47.5"])) == {"critical_angle_deg": 47.5}
    for bad in (["--crit", "0"], ["--crit", "95"], ["--arc-diameter", "-1"], ["--layer", "0"]):
        with pytest.raises(cli.CliError):
            cli._multi_values(p.parse_args(base + bad))


@pytest.mark.tier0
@pytest.mark.parametrize("preset", [pytest.param("300", id="p300"), pytest.param("300-LFP", id="p300LFP")])
def test_each_ink_gets_the_profile_slice_builds(preset):
    """`multi --crit … --arc-diameter … --layer …` gives each ink the profile `slice --nozzle <ink>` builds with the
    same flags; none given: the preset's own profile, as before."""
    a = cli.build_parser().parse_args(["slice", str(STACK), "--nozzle", preset, "--crit", "47.5",
                                       "--arc-diameter", "28", "--layer", "2.5"])
    want = cli.profile_from_args(a, announce=False)
    got = MM.resolve_profile(preset, TYPED)[0]
    assert profile_asdict(got) == profile_asdict(want)
    assert set(got.user_supplied) == set(TYPED)
    key = int(preset) if preset.isdigit() else preset
    assert profile_asdict(MM.resolve_profile(preset)[0]) == profile_asdict(ProcessProfile.from_nozzle(key))
    assert profile_asdict(MM.resolve_profile(preset, {})[0]) == profile_asdict(MM.resolve_profile(preset)[0])
    # one value: that one is the user's, the other two the preset's
    one = MM.resolve_profile(preset, {"layer_height_um": 2.5})[0]
    assert one.user_supplied == ("layer_height_um",) and one.arc_diameter_um == ProcessProfile.from_nozzle(key).arc_diameter_um


@pytest.mark.tier0
def test_a_given_angle_is_no_gap_and_the_notice_names_a_flag_multi_has():
    assert [g.field for g in MM_SVC.check_preset_values(["300"])] == ["critical_angle_deg"]
    assert MM_SVC.check_preset_values(["300"], {"critical_angle_deg": 47.5}) == []
    MM_SVC.require_preset_values(["300", "300-LFP"], (), {"critical_angle_deg": 47.5})
    multi = cli.build_parser().parse_args(["multi", str(STACK), "--segments", SEGMENTS, "--crit", "47.5"])
    assert multi.crit == 47.5
    lines = cli.preset_notices(MM.resolve_profile("300")[0], "multi")
    assert lines and all("pass --crit " in ln or "pass --arc-diameter " in ln or "pass --layer " in ln for ln in lines)
    assert MM_SVC.build_multi_cli_command("height", "m.stl", segments=SEGMENTS, values=TYPED, reference_set=True) \
        .endswith("--crit 47.5 --arc-diameter 28 --layer 2.5 --reference-set")
    assert MM_SVC._num_text(0.1 + 0.2) == repr(0.1 + 0.2)          # every digit when the short form is not exact


# --------------------------------------------------------------------------------------------- the sheet
@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


class _Window:
    """The parts of the main window the sheet reads: the real Settings panel, and *review values*."""

    def __init__(self, nozzle):
        from ajslice.gui.settings import SettingsPanel
        self.settings = SettingsPanel(nozzle=nozzle)
        self.model = None
        self.dialogs = None
        self.reviews = 0

    def toast(self, *_a, **_k):
        pass

    def review_values(self):
        self.reviews += 1


def _sheet(window):
    from PySide6.QtWidgets import QWidget

    from ajslice.gui.multimat_sheet import MultiMaterialSheet
    host = QWidget()
    host.resize(960, 760)
    host.show()
    sheet = MultiMaterialSheet(host, app=window)
    sheet.open_sheet()
    return host, sheet


def _slice_height(sheet, name):
    sheet.set_mode("height")
    sheet.set_stl_path(STACK)
    sheet.set_segments_text(SEGMENTS)
    sheet.name_edit.setText(name)
    sheet._outcome = None
    sheet.start_slice()
    assert sheet.wait_idle(timeout_s=120.0) and sheet._outcome is not None, sheet.run_banner._text.text()


def _slice_body(sheet, name):
    sheet.set_mode("body")
    sheet.set_stl_path(BARS)
    sheet.inspect_bodies()
    for b, ref in ((1, "300"), (2, "300"), (3, "300-LFP")):
        sheet.set_body_profile(b, ref)
    sheet.name_edit.setText(name)
    sheet._update_cli_command()
    sheet._outcome = None
    sheet.start_slice()
    assert sheet.wait_idle(timeout_s=120.0) and sheet._outcome is not None, sheet.run_banner._text.text()
    assert sheet._outcome.mode == "body"


@pytest.mark.parametrize("window_preset, how", [
    pytest.param(300, "changed", id="window300-changed"),
    pytest.param("300-LFP", "confirmed", id="window300LFP-confirmed"),
])
def test_sheet_and_cli_files_are_equal_at_the_confirmed_values(qapp, tmp_path, monkeypatch, window_preset, how):
    monkeypatch.chdir(tmp_path)
    w = _Window(window_preset)
    if how == "changed":
        w.settings.set_values(TYPED)
        want = dict(TYPED)
    else:
        w.settings.confirm.setChecked(True)
        prof = w.settings.state().prof
        want = {k: float(getattr(prof, k)) for k, _f in FLAGS}
    host, sheet = _sheet(w)
    try:
        assert sheet._window_values() == want
        line = sheet.process_lbl.text()
        assert line.startswith("Every ink is sliced at your values: ") and len(line) <= 100 and "preset" not in line
        assert f"critical angle {want['critical_angle_deg']:g}°" in line and f"layer height {want['layer_height_um']:g}" \
            in line
        assert "Settings" in sheet.process_lbl.toolTip()
        assert sheet.assume_chk.isHidden()                      # the window gives preset 300 its angle: nothing assumed
        _slice_height(sheet, "VH")
        sheet.export_folder(tmp_path / "sheet_h")
        assert " ".join(_flags(want)) in sheet.cli_edit.text() and "--reference-set" not in sheet.cli_edit.text()
        names = _same_files(tmp_path / "sheet_h",
                            _cli_files(tmp_path, [str(STACK), "--segments", SEGMENTS, *_flags(want)], "VH"))
        assert not any(n.endswith("_reference.csv") for n in names)
        assert "user-supplied values: droplet_um, layer_height_um, critical_angle_deg" in \
            (tmp_path / "sheet_h" / "VH_S1.lsp").read_text(encoding="utf-8")        # as `slice` records them
        _slice_body(sheet, "VB")
        sheet.export_folder(tmp_path / "sheet_b")
        _same_files(tmp_path / "sheet_b", _cli_files(tmp_path, [str(BARS), "--bodies", BODIES, *_flags(want)], "VB"))
    finally:
        sheet.close()
        host.close()
        w.settings.close()


def _ref_ids(csv_path: Path) -> dict[str, set]:
    """file name → the reference feature ids the sheet lists for it."""
    out: dict[str, set] = {}
    with csv_path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            fname = next(t for t in row["design"].replace(",", " ").split() if t.endswith(".lsp"))
            out.setdefault(fname, set()).add(row["feature_id"])
    return out


def test_the_reference_set_follows_the_toggle_once_per_ink_file(qapp, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    w = _Window(300)
    w.settings.set_values({"critical_angle_deg": TYPED["critical_angle_deg"]})
    w.settings.toggles()["reference_set"].box.setChecked(True)
    want = {"critical_angle_deg": TYPED["critical_angle_deg"]}
    host, sheet = _sheet(w)
    try:
        assert sheet._reference_set() and sheet._window_values() == want
        assert "critical angle 47.5°; arc diameter, layer height from each ink's preset" in sheet.process_lbl.text()
        for mode, stl, args, name in (("height", STACK, ["--segments", SEGMENTS], "RH"),
                                      ("body", BARS, ["--bodies", BODIES], "RB")):
            (_slice_height if mode == "height" else _slice_body)(sheet, name)
            out = tmp_path / f"sheet_{name}"
            sheet.export_folder(out)
            assert "--reference-set" in sheet.cli_edit.text()
            names = _same_files(out, _cli_files(tmp_path, [str(stl), *args, *_flags(want), "--reference-set"], name))
            lsps = [n for n in names if n.endswith(".lsp")]
            assert len(lsps) == 2 and f"{name}_reference.csv" in names
            ids = _ref_ids(out / f"{name}_reference.csv")
            assert sorted(ids) == sorted(lsps)
            for n in lsps:                                   # one pillar and one wall per file, its own
                text = (out / n).read_text(encoding="utf-8")
                assert text.count("REFERENCE SET on layer REF_SET") == 1, n
                assert len([i for i in ids[n] if i.startswith("P_REF")]) == 1
                assert len([i for i in ids[n] if i.startswith("W_REF")]) == 1
            assert len(set().union(*ids.values())) == 2 * len(lsps)
        # the toggle off: no reference set, the command line's files without --reference-set
        w.settings.toggles()["reference_set"].box.setChecked(False)
        _slice_height(sheet, "NH")
        sheet.export_folder(tmp_path / "sheet_NH")
        assert "--reference-set" not in sheet.cli_edit.text()
        names = _same_files(tmp_path / "sheet_NH",
                            _cli_files(tmp_path, [str(STACK), "--segments", SEGMENTS, *_flags(want)], "NH"))
        assert not any("REF_SET" in (tmp_path / "sheet_NH" / n).read_text(encoding="utf-8")
                       for n in names if n.endswith(".lsp"))
    finally:
        sheet.close()
        host.close()
        w.settings.close()


def test_the_line_follows_settings_and_opens_them(qapp):
    w = _Window("300-LFP")
    host, sheet = _sheet(w)
    try:
        sheet.set_stl_path(STACK)
        sheet.set_segments_text(SEGMENTS)
        assert sheet._window_values() == {}
        assert sheet.process_lbl.text().startswith("Process values: each ink's own preset")
        assert not any(f in sheet.cli_edit.text() for _k, f in FLAGS)
        assert [r["layer_height_um"] for r in sheet.height_preview_model.rows()] == [2.0, 2.0]   # the presets'
        w.settings.set_values({"layer_height_um": 2.5})            # Settings' changed signal reaches the open sheet
        assert sheet._window_values() == {"layer_height_um": 2.5}
        assert "layer height 2.5 µm; critical angle, arc diameter from each ink's preset" in sheet.process_lbl.text()
        assert "own preset value" in sheet.process_lbl.toolTip()
        assert "--layer 2.5" in sheet.cli_edit.text() and "--crit" not in sheet.cli_edit.text()
        assert [r["layer_height_um"] for r in sheet.height_preview_model.rows()] == [2.5, 2.5]   # the preview too
        # Change in Settings… : the sheet closes and the window opens Settings at the three values
        assert sheet.settings_btn.isVisibleTo(sheet) and "Settings" in sheet.settings_btn.text()
        sheet.settings_btn.click()
        assert w.reviews == 1
    finally:
        sheet.close()
        host.close()
        w.settings.close()
    # a sheet without a window shows no Settings button and slices at each ink's preset
    from PySide6.QtWidgets import QWidget

    from ajslice.gui.multimat_sheet import MultiMaterialSheet
    host = QWidget()
    sheet = MultiMaterialSheet(host)
    try:
        assert not sheet.settings_btn.isVisibleTo(sheet) and sheet._window_values() == {}
    finally:
        sheet.close()
        host.close()


def test_in_the_window_the_sheet_reads_settings_and_opens_them(tmp_path, monkeypatch):
    """The real window: the sheet reads the values and the reference set toggle of the window's Settings, and *Change
    in Settings…* closes it and shows Settings."""
    from PySide6.QtCore import QCoreApplication, QEvent, QSettings
    from PySide6.QtWidgets import QApplication

    from .test_gui_app import StubDialogs, _ws_class, pump
    QApplication.instance() or QApplication([])
    monkeypatch.setenv("AJSLICE_LIBRARY", str(tmp_path / "lib"))
    from ajslice.gui.window import MainWindow, Prefs
    prefs = Prefs(QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat))
    w = MainWindow(theme="dark", library=str(tmp_path / "lib"), prefs=prefs, workspace_factory=_ws_class(monkeypatch))
    w.dialogs = StubDialogs(tmp_path)
    w.resize(1600, 960)
    w.show()
    pump(0.1)
    try:
        w.settings.set_values({"critical_angle_deg": 47.5})
        sheet = w.open_multi()
        assert sheet.isVisible() and sheet._window_values() == {"critical_angle_deg": 47.5}
        assert "critical angle 47.5°" in sheet.process_lbl.text() and "--crit 47.5" in sheet.cli_edit.text()
        assert "--reference-set" not in sheet.cli_edit.text()
        w.settings.toggles()["reference_set"].box.setChecked(True)
        assert sheet._reference_set() and "--reference-set" in sheet.cli_edit.text()
        w.set_panel("left", False)
        assert sheet.settings_btn.isVisibleTo(sheet)
        sheet.settings_btn.click()
        pump(0.05)
        assert not sheet.isVisible() and w.settings.isVisible()
        w.settings.set_values({"critical_angle_deg": 50.0})          # changed while the sheet is closed
        assert w.open_multi() is sheet and "critical angle 50°" in sheet.process_lbl.text()
        assert "--crit 50" in sheet.cli_edit.text()
    finally:
        w.dialogs.ask = lambda *a, **k: "discard"
        w.close()
        w.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        pump(0.05)


def _chamfered_block(path: Path) -> Path:
    """SYNTH: a 300 µm square block, 60 µm tall, whose bottom 2 µm widens by 30 µm per side (a bottom chamfer, which
    the fillet rule squares off unless fillets are kept)."""
    import numpy as np
    import trimesh
    pts = []
    for half, z in ((0.12, 0.0), (0.15, 0.002), (0.15, 0.06)):
        pts += [(-half, -half, z), (half, -half, z), (half, half, z), (-half, half, z)]
    trimesh.convex.convex_hull(np.asarray(pts)).export(path)
    return path


def test_each_settings_switch_reaches_the_sheets_files_as_the_cli_takes_it(qapp, tmp_path, monkeypatch):
    """2026-12-12 (1.9): the sheet read fields the window's settings do not have (so the calibration square, fillets
    kept and outlines only never reached it) and passed neither start switch. Each now changes the sheet's files,
    which equal the command line's given the same switch."""
    monkeypatch.chdir(tmp_path)
    stl = _chamfered_block(tmp_path / "SYNTH_chamfer.stl")
    segs = "300:10,300-LFP:top"
    w = _Window(300)
    w.settings.set_values({"critical_angle_deg": TYPED["critical_angle_deg"]})
    crit = ["--crit", MM_SVC._num_text(TYPED["critical_angle_deg"])]
    host, sheet = _sheet(w)

    def sliced(tag):
        sheet.set_stl_path(stl)
        sheet.set_segments_text(segs)
        sheet.name_edit.setText("SW")
        sheet._outcome = None
        sheet.start_slice()
        assert sheet.wait_idle(timeout_s=120.0) and sheet._outcome is not None, sheet.run_banner._text.text()
        out = tmp_path / f"sheet_{tag}"
        sheet.export_folder(out)
        return out

    try:
        off = sliced("off")
        cases = (("cal_box", True, "--cal-box", ["--cal-box"]),
                 ("square_fillets", False, "--keep-fillets", ["--keep-fillets"]),
                 ("outline_only", True, "--fill none", ["--fill", "none"]),
                 ("alternate_starts", True, "--alternate-starts", ["--alternate-starts"]),
                 ("lead_in", True, "--lead-in", ["--lead-in"]))
        for key, on, words, flag in cases:
            box = w.settings.toggles()[key].box
            box.setChecked(on)
            out = sliced(key)
            assert words in sheet.cli_edit.text(), key
            assert (out / "SW_S1.lsp").read_bytes() != (off / "SW_S1.lsp").read_bytes(), key   # it reaches the file
            _same_files(out, _cli_files(tmp_path / key, [str(stl), "--segments", segs, *crit, *flag], "SW"))
            box.setChecked(not on)
        _same_files(off, _cli_files(tmp_path / "off", [str(stl), "--segments", segs, *crit], "SW"))
    finally:
        sheet.close()
        host.close()
        w.settings.close()
