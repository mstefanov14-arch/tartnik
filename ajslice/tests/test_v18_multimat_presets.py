"""1.8.1: the multi-material sheet puts no typical value in place of a missing one, starts at the window's preset,
and names its two methods in plain words.

- `services.multimat.available_presets()` gives `None` for a value the preset table does not hold (the sheet shows
  "—"; was: 40° and 30 µm filled in).
- 2026-11-30 (1.8.1, follow-up K2): a missing critical angle (presets 300 and 150) is sliced at the value `ajslice multi`
  uses (40°, which the CLI marks [ASSUMED]) once the user ticks "Use the assumed critical angle of 40°"; without the
  tick the slice is refused with a plain message; the files equal the CLI's bytes. Any other missing value (a made-up
  preset without a droplet) is still refused. (The first 1.8.1 build refused presets 300 and 150 outright: a
  regression against 1.8.0, where the sheet sliced them.)
- `default_preset_ref(current)`: the main window's preset, else the first preset of the table (was: 300-LFP first).
- The method tabs say "By height" and "By body" (was "By-Height (--segments)" / "By-Body (--bodies)"); the flags stay
  in the *Copy CLI* line.
Synthetic fixtures only; presets 300 and 300-LFP both appear.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from ajslice.model import NOZZLE_PRESETS
from ajslice.multimat import SegmentError
from ajslice.services import multimat as MM_SVC

REPO = Path(__file__).resolve().parents[2]
FIX = REPO / "fixtures" / "synthetic_mm"
# 2026-11-30 (1.8.1, follow-up K2): the made-up preset now lacks a droplet (was: a critical angle, which may now be
# assumed after the user's yes); a missing droplet is still refused
SYNTH_ID = "SYNTH-no-droplet"                     # a made-up preset: no droplet in its table entry


def _stl(key: str) -> Path:
    return FIX / f"SYNTH_mm_{key}.stl"


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def made_up(monkeypatch):
    """A made-up preset with a critical angle and a layer height but no droplet, added to the loaded table."""
    base = dict(NOZZLE_PRESETS["300-LFP"])
    base.pop("arc_diameter_um", None)
    base["label"] = "SYNTH made-up preset without a droplet"
    monkeypatch.setitem(NOZZLE_PRESETS, SYNTH_ID, base)
    return SYNTH_ID


# --------------------------------------------------------------------------------------------- no typical value
def test_a_missing_value_is_none_and_shown_as_a_dash(made_up):
    rows = {p["id"]: p for p in MM_SVC.available_presets()}
    row = rows[made_up]
    # 2026-11-30 (follow-up K2): the made-up preset lacks the droplet now (was the critical angle)
    assert row["arc_diameter_um"] is None
    assert row["critical_angle_deg"] == pytest.approx(float(NOZZLE_PRESETS["300-LFP"]["critical_angle_deg"]))
    # 2026-12-11 (1.9): the droplet is called the arc diameter wherever the user meets it
    assert "arc diameter —" in MM_SVC.preset_values_text(row)
    assert MM_SVC.missing_preset_values(made_up) == ["arc diameter"]
    assert "critical angle —" in MM_SVC.preset_values_text({"id": "300", **{k: None for k, _ in MM_SVC.PRESET_VALUES}})
    # the table's own presets: whatever the table lacks is None, never 40° or 30 µm
    for pid in ("300", "300-LFP"):
        entry = NOZZLE_PRESETS[int(pid) if pid.isdigit() else pid]
        for key in ("critical_angle_deg", "arc_diameter_um", "layer_height_um"):
            want = entry.get(key)
            assert rows[pid][key] == (None if want is None else pytest.approx(float(want))), (pid, key)
    assert MM_SVC.missing_preset_values("300-LFP") == []


def test_a_preset_lacking_a_droplet_is_refused_by_height_and_by_body_even_with_the_yes(made_up):
    # 2026-11-30 (follow-up K2): a missing droplet (was: critical angle) — refused even with the assumed-angle yes
    # 2026-12-11 (1.9): the droplet is called the arc diameter wherever the user meets it
    for accept in ((), MM_SVC.ASSUMABLE):
        with pytest.raises(SegmentError, match=r"no arc diameter in the preset table") as e:
            MM_SVC.slice_by_height(_stl("stack"), f"300-LFP:20,{made_up}:top", name="NoDrop", workers=1,
                                   accept_assumed=accept)
        assert made_up in str(e.value) and "typical" in str(e.value)
        with pytest.raises(SegmentError, match=r"no arc diameter in the preset table"):
            MM_SVC.slice_by_body(_stl("bar_posts"), None, made_up, name="NoDropBody", workers=1,
                                 accept_assumed=accept)


@pytest.mark.parametrize("preset", ["300", "300-LFP"])
def test_each_table_preset_reports_what_it_lacks_and_needs_the_yes_for_it(preset):
    # 2026-11-30 (follow-up K2): `check_preset_values` reports the gaps (it raised); `require_preset_values` refuses
    # without the yes and passes with it; the assumed value is the one the command line slices with
    from ajslice import multimat as MM
    entry = NOZZLE_PRESETS[int(preset) if preset.isdigit() else preset]
    lacks = [w for k, w in MM_SVC.PRESET_VALUES if entry.get(k) is None]
    assert MM_SVC.missing_preset_values(preset) == lacks
    gaps = MM_SVC.check_preset_values([preset])
    assert [g.words for g in gaps] == lacks
    cli_prof = MM.resolve_profile(preset)[0]
    for g in gaps:
        assert g.field in MM_SVC.ASSUMABLE and g.assumed == float(getattr(cli_prof, g.field))
    if lacks:
        with pytest.raises(SegmentError, match=r"tick \"Use the assumed critical angle of 40°\""):
            MM_SVC.require_preset_values([preset])
    MM_SVC.require_preset_values([preset], MM_SVC.ASSUMABLE)


# --------------------------------------------------------------------------------------------- the default preset
def test_the_default_is_the_window_preset_else_the_first_of_the_table(monkeypatch):
    first = str(next(iter(NOZZLE_PRESETS)))
    assert MM_SVC.default_preset_ref() == first
    assert MM_SVC.default_preset_ref(None) == first and MM_SVC.default_preset_ref("not-a-preset") == first
    for pid in NOZZLE_PRESETS:
        assert MM_SVC.default_preset_ref(pid) == str(pid)
        assert MM_SVC.default_preset_ref(str(pid)) == str(pid)
    # the first of the table is the table's own order, not one ink picked by name
    monkeypatch.setattr(MM_SVC, "NOZZLE_PRESETS", {150: NOZZLE_PRESETS[150], "300-LFP": NOZZLE_PRESETS["300-LFP"]})
    assert MM_SVC.default_preset_ref() == "150"


@pytest.mark.parametrize("window_preset", [300, "300-LFP"])
def test_the_sheet_starts_at_the_window_preset_and_shows_the_values(qapp, window_preset):
    from PySide6.QtWidgets import QComboBox, QWidget

    from ajslice.gui.multimat_sheet import MultiMaterialSheet
    app = SimpleNamespace(model=None, settings=SimpleNamespace(nozzle=lambda: window_preset), dialogs=None,
                          toast=lambda *_a, **_k: None)
    host = QWidget()
    sheet = MultiMaterialSheet(host, app=app)
    try:
        assert sheet._default_preset == str(window_preset)
        assert sheet.segments_edit.text().startswith(f"{window_preset}:10,")
        cb = sheet.segments_table.cellWidget(0, 1)
        assert isinstance(cb, QComboBox) and cb.currentText() == str(window_preset)
        tips = {cb.itemText(i): cb.itemData(i, Qt.ItemDataRole.ToolTipRole) for i in range(cb.count())}
        rows = {p["id"]: p for p in MM_SVC.available_presets()}
        for pid, tip in tips.items():
            assert tip == MM_SVC.preset_values_text(rows[pid])
            if rows[pid]["critical_angle_deg"] is None:
                assert "critical angle —" in tip
    finally:
        sheet.close()
        host.close()


def test_the_sheet_without_a_window_starts_at_the_first_preset_and_refuses_a_missing_value(qapp, made_up):
    from PySide6.QtWidgets import QWidget

    from ajslice.gui.multimat_sheet import MultiMaterialSheet
    host = QWidget()
    host.resize(960, 760)
    host.show()
    sheet = MultiMaterialSheet(host)
    try:
        assert sheet._default_preset == str(next(iter(NOZZLE_PRESETS)))
        sheet.open_sheet()
        sheet.set_stl_path(_stl("stack"))
        sheet.set_segments_text(f"300-LFP:20,{made_up}:top")
        sheet.start_slice()
        assert sheet.wait_idle(timeout_s=60.0)
        assert sheet._outcome is None and sheet.run_banner.property("status") == "fail"
        assert sheet.files_model.rowCount() == 0
    finally:
        sheet.close()
        host.close()


# --------------------------------------------------------------------------------------------- plain words
def test_the_method_tabs_say_by_height_and_by_body_and_the_cli_line_keeps_the_flags(qapp):
    from PySide6.QtWidgets import QWidget

    from ajslice.gui.multimat_sheet import MultiMaterialSheet
    host = QWidget()
    sheet = MultiMaterialSheet(host)
    try:
        texts = {k: b.text() for k, b in sheet.mode_ctrl._buttons.items()}
        assert texts == {"height": "By height", "body": "By body"}
        assert "--segments" in sheet.cli_edit.text()
        sheet.set_mode("body")
        sheet.default_profile_combo.setCurrentText("300-LFP")
        assert "--default 300-LFP" in sheet.cli_edit.text() and "--segments" not in sheet.cli_edit.text()
    finally:
        sheet.close()
        host.close()


# --------------------------------------------------------------------------------------------- 300 slices again (K2)
def _cli_files(tmp_path, args, name):
    from ajslice import cli
    out = tmp_path / f"cli_{name}"
    rc = cli.main(["multi", *args, "--name", name, "--out", str(out), "--workers", "1"])
    assert rc in (0, 1)
    return out


def _same_bytes(a: Path, b: Path):
    names = sorted(p.name for p in a.glob("*.lsp"))
    assert names and names == sorted(p.name for p in b.glob("*.lsp"))
    for n in names + [p.name for p in a.glob("*_runsheet.md")]:
        assert (a / n).read_bytes() == (b / n).read_bytes(), n


def test_preset_300_slices_by_height_and_by_body_after_the_yes_with_the_cli_bytes(tmp_path, monkeypatch):
    """2026-11-30 (follow-up K2): the service at preset 300 with the yes = `ajslice multi`, byte for byte."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SegmentError, match="tick"):
        MM_SVC.slice_by_height(_stl("stack"), "300:20,300-LFP:top", name="S300", workers=1)
    o = MM_SVC.slice_by_height(_stl("stack"), "300:20,300-LFP:top", name="S300", workers=1,
                               accept_assumed=MM_SVC.ASSUMABLE)
    MM_SVC.export_multimat_folder(o, tmp_path / "svc_h")
    _same_bytes(tmp_path / "svc_h", _cli_files(tmp_path, [str(_stl("stack")), "--segments", "300:20,300-LFP:top"],
                                               "S300"))
    with pytest.raises(SegmentError, match="tick"):
        MM_SVC.slice_by_body(_stl("bar_posts"), "3:300-LFP", "300", name="B300", workers=1)
    o = MM_SVC.slice_by_body(_stl("bar_posts"), "3:300-LFP", "300", name="B300", workers=1,
                             accept_assumed=MM_SVC.ASSUMABLE)
    MM_SVC.export_multimat_folder(o, tmp_path / "svc_b")
    _same_bytes(tmp_path / "svc_b", _cli_files(tmp_path, [str(_stl("bar_posts")), "--bodies", "3:300-LFP",
                                                          "--default", "300"], "B300"))


def _confirmed_window(nozzle, crit):
    prof = SimpleNamespace(critical_angle_deg=crit)
    st = SimpleNamespace(confirmed=True, nozzle=nozzle, prof=prof)
    return SimpleNamespace(model=None, dialogs=None, toast=lambda *_a, **_k: None,
                           settings=SimpleNamespace(nozzle=lambda: nozzle, state=lambda: st))


@pytest.mark.parametrize("window", [None, "confirmed"])
def test_the_sheet_asks_once_then_slices_preset_300_as_the_cli_does(qapp, tmp_path, monkeypatch, window):
    """By height and by body at preset 300: the sheet says where the 40° comes from; Slice is refused until the box is
    ticked; the files equal the CLI's bytes.
    2026-12-12 (1.9): with the window's confirmed critical angle the sheet slices at it (the command line now takes
    --crit), asks for no assumed angle, and its files equal the CLI's with --crit at that value (was: the confirmed
    value could not be used, and the sheet asked for the assumed 40°)."""
    from PySide6.QtWidgets import QWidget

    from ajslice.gui.multimat_sheet import MultiMaterialSheet
    monkeypatch.chdir(tmp_path)
    app = _confirmed_window(300, 45.0) if window else None
    crit = ["--crit", "45"] if window else []
    host = QWidget()
    host.resize(960, 760)
    host.show()
    sheet = MultiMaterialSheet(host, app=app) if app else MultiMaterialSheet(host)
    try:
        sheet.open_sheet()
        sheet.set_stl_path(_stl("stack"))
        sheet.set_segments_text("300:20,300-LFP:top")
        sheet.name_edit.setText("S300")
        if window:
            assert sheet.values_banner.isHidden() and sheet.assume_chk.isHidden()
            assert "critical angle 45°" in sheet.process_lbl.text()
        else:
            assert not sheet.values_banner.isHidden() and not sheet.assume_chk.isHidden()
            assert sheet.assume_chk.text() == "Use the assumed critical angle of 40° (preset 300)"
            assert not sheet.assume_chk.isChecked()
            texts = sheet.values_banner._text.text()
            assert "40° is used, assumed" in texts and "yours, from the main window" not in texts
            sheet.start_slice()                                        # no tick: refused, nothing started
            assert sheet.wait_idle(timeout_s=60.0) and sheet._outcome is None
            assert sheet.run_banner.property("status") == "fail"
            sheet.assume_chk.setChecked(True)
        sheet.start_slice()
        assert sheet.wait_idle(timeout_s=120.0) and sheet._outcome is not None
        sheet.export_folder(tmp_path / "sheet_h")
        _same_bytes(tmp_path / "sheet_h", _cli_files(tmp_path, [str(_stl("stack")), "--segments",
                                                                "300:20,300-LFP:top", *crit], "S300"))
        assert "--segments 300:20,300-LFP:top" in sheet.cli_edit.text()
        assert ("--crit 45" in sheet.cli_edit.text()) == bool(window)
        # by body: the yes is asked again for the new inputs
        sheet.set_mode("body")
        sheet.set_stl_path(_stl("bar_posts"))
        sheet.inspect_bodies()
        for b in (1, 2):
            sheet.set_body_profile(b, "300")
        sheet.set_body_profile(3, "300-LFP")
        sheet.name_edit.setText("B300")
        sheet._update_cli_command()
        sheet._outcome = None
        if not window and not sheet.assume_chk.isChecked():
            sheet.start_slice()
            assert sheet.wait_idle(timeout_s=60.0) and sheet._outcome is None
            sheet.assume_chk.setChecked(True)
        sheet.start_slice()
        assert sheet.wait_idle(timeout_s=120.0) and sheet._outcome is not None and sheet._outcome.mode == "body"
        sheet.export_folder(tmp_path / "sheet_b")
        _same_bytes(tmp_path / "sheet_b", _cli_files(tmp_path, [str(_stl("bar_posts")), "--bodies",
                                                                "1:300,2:300,3:300-LFP", *crit], "B300"))
    finally:
        sheet.close()
        host.close()
