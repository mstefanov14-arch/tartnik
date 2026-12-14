"""v1.8.0 Multi-Material service & GUI tests (By-Height and By-Body)."""
from __future__ import annotations

import ast
import io
import os
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from ajslice import cli
from ajslice.multimat import SegmentError
from ajslice.multimat_bodies import BodyError
from ajslice.services import multimat as MM_SVC

REPO = Path(__file__).resolve().parents[2]
FIX = REPO / "fixtures" / "synthetic_mm"


def _stl(key: str) -> Path:
    return FIX / f"SYNTH_mm_{key}.stl"


@pytest.fixture
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


# --------------------------------------------------------------------------- #
# Pure-Python boundary & CLI parity
# --------------------------------------------------------------------------- #
def test_services_multimat_has_no_qt_imports():
    src_path = REPO / "ajslice" / "services" / "multimat.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    qt_hits = [m for m in imported if "pyside" in m.lower() or "pyqt" in m.lower() or m.startswith("PySide")]
    assert not qt_hits, f"services/multimat.py must not import Qt/PySide6: {qt_hits}"


def test_cli_parity_by_height_stack(tmp_path, monkeypatch):
    stl = _stl("stack")
    cli_out = tmp_path / "cli_h"
    svc_out = tmp_path / "svc_h"
    monkeypatch.chdir(tmp_path)

    rc = cli.main([
        "multi",
        str(stl),
        "--segments",
        "300-LFP:20,300-NMC:top",
        "--name",
        "StackH",
        "--out",
        str(cli_out),
        "--workers",
        "1",
    ])
    assert rc in (0, 1)

    outcome = MM_SVC.slice_by_height(
        stl,
        "300-LFP:20,300-NMC:top",
        name="StackH",
        workers=1,
    )
    MM_SVC.export_multimat_folder(outcome, svc_out)

    cli_lsps = sorted(p.name for p in cli_out.glob("*.lsp"))
    svc_lsps = sorted(p.name for p in svc_out.glob("*.lsp"))
    assert cli_lsps == ["StackH_S1.lsp", "StackH_S2.lsp"]
    assert svc_lsps == cli_lsps
    for fname in cli_lsps:
        assert (svc_out / fname).read_bytes() == (cli_out / fname).read_bytes(), fname
    assert (svc_out / "StackH_multimat_runsheet.md").read_text(encoding="utf-8") == (
        cli_out / "StackH_multimat_runsheet.md"
    ).read_text(encoding="utf-8")


def test_cli_parity_by_body_bar_posts(tmp_path, monkeypatch):
    stl = _stl("bar_posts")
    cli_out = tmp_path / "cli_b"
    svc_out = tmp_path / "svc_b"
    monkeypatch.chdir(tmp_path)

    rc = cli.main([
        "multi",
        str(stl),
        "--bodies",
        "3:300-NMC",
        "--default",
        "300-LFP",
        "--name",
        "BarPosts",
        "--out",
        str(cli_out),
        "--workers",
        "1",
    ])
    assert rc in (0, 1)

    outcome = MM_SVC.slice_by_body(
        stl,
        "3:300-NMC",
        default_profile="300-LFP",
        name="BarPosts",
        workers=1,
    )
    MM_SVC.export_multimat_folder(outcome, svc_out)

    cli_lsps = sorted(p.name for p in cli_out.glob("*.lsp"))
    svc_lsps = sorted(p.name for p in svc_out.glob("*.lsp"))
    assert cli_lsps == ["BarPosts_R1.lsp", "BarPosts_R2.lsp"]
    assert svc_lsps == cli_lsps
    for fname in cli_lsps:
        assert (svc_out / fname).read_bytes() == (cli_out / fname).read_bytes(), fname
    assert (svc_out / "BarPosts_multimat_runsheet.md").read_text(encoding="utf-8") == (
        cli_out / "BarPosts_multimat_runsheet.md"
    ).read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# Refusals, cancellation, ZIP export, CLI developer
# --------------------------------------------------------------------------- #
def test_refusals_invalid_segments_and_bodies():
    stack = _stl("stack")
    prep = MM_SVC.load_prepared_model(stack)

    # Non-slicing live preview surfaces errors without raising when raise_on_error=False
    bad_prev = MM_SVC.plan_height_preview("300-LFP:top,300-NMC:5", prep.height_um)
    assert not bad_prev.valid and bad_prev.error

    # Strict refusals propagate SegmentError
    with pytest.raises(SegmentError):
        MM_SVC.slice_by_height(stack, "300-LFP", name="BadSeg", workers=1)
    with pytest.raises(SegmentError):
        MM_SVC.slice_by_height(stack, "999-UNKNOWN:top", name="BadProf", workers=1)
    with pytest.raises(SegmentError):
        MM_SVC.slice_by_height(stack, "300-LFP:99999", name="TooTall", workers=1)

    # Illegal command stem
    with pytest.raises(ValueError):
        MM_SVC.slice_by_height(stack, "300-LFP:top", name="1illegal", workers=1)

    # Missing body profile
    with pytest.raises(BodyError):
        MM_SVC.slice_by_body(_stl("gap"), None, None, name="MissingProf", workers=1)

    # Invalid move syntax
    with pytest.raises(BodyError):
        MM_SVC.slice_by_body(_stl("gap"), None, "300-LFP", moves=["2:not_a_number"], name="BadMove", workers=1)

    # Interlocking hooks must be refused
    with pytest.raises(BodyError):
        MM_SVC.slice_by_body(_stl("hooks"), "1:300-LFP,2:300-NMC", name="Hooks", workers=1)


def test_cooperative_cancellation_raises_job_cancelled():
    from ajslice.gui.tasks import CancelToken, JobCancelled

    tok1 = CancelToken()

    def cancel_on_progress(_ev):
        tok1.cancel()

    with pytest.raises(JobCancelled):
        MM_SVC.slice_by_height(
            _stl("stack"),
            "300-LFP:20,300-NMC:top",
            name="CancelH",
            workers=1,
            progress=cancel_on_progress,
            cancel_token=tok1,
        )

    tok2 = CancelToken()

    def cancel_body_progress(_ev):
        tok2.cancel()

    with pytest.raises(JobCancelled):
        MM_SVC.slice_by_body(
            _stl("bar_posts"),
            "3:300-NMC",
            default_profile="300-LFP",
            name="CancelB",
            workers=1,
            progress=cancel_body_progress,
            cancel_token=tok2,
        )


def test_export_zip_and_cli_command_builder(tmp_path):
    outcome = MM_SVC.slice_by_height(
        _stl("stack"),
        "300-LFP:20,300-NMC:top",
        name="ZipStack",
        workers=1,
    )
    zip_path = tmp_path / "ZipStack_multimat.zip"
    raw = MM_SVC.write_multimat_zip(outcome, zip_path)
    assert zip_path.is_file() and zip_path.read_bytes() == raw

    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        names = set(zf.namelist())
        assert {"ZipStack_S1.lsp", "ZipStack_S2.lsp", "ZipStack_multimat_runsheet.md", "multimat_summary.json"} <= names
        for gf in outcome.files:
            assert zf.read(gf.name) == gf.data

    cmd_h = MM_SVC.build_multi_cli_command(
        "height",
        _stl("stack"),
        name="ZipStack",
        target_height_mm=0.1,
        center_xy=False,
        segments="300-LFP:20,300-NMC:top",
        settings={"cal_box_mm": 10.0, "fill": "raster"},
    )
    assert "ajslice multi" in cmd_h
    assert "--segments 300-LFP:20,300-NMC:top" in cmd_h
    assert "--height 100" in cmd_h
    assert "--no-center" in cmd_h
    assert "--cal-box" in cmd_h
    assert "--fill raster" in cmd_h

    cmd_b = MM_SVC.build_multi_cli_command(
        "body",
        _stl("bar_posts"),
        name="BarPosts",
        bodies="3:300-NMC",
        default_profile="300-LFP",
        moves=["2:150,0"],
    )
    assert "--bodies 3:300-NMC" in cmd_b
    assert "--default 300-LFP" in cmd_b
    assert "--move 2:150,0" in cmd_b


# --------------------------------------------------------------------------- #
# Headless PySide6 GUI tests
# --------------------------------------------------------------------------- #
def test_gui_multimat_sheet_themes_and_workflows(qapp, tmp_path):
    from PySide6.QtWidgets import QWidget

    from ajslice.gui import style as S
    from ajslice.gui.multimat_sheet import MultiMaterialSheet
    from ajslice.tests import test_v12_ui_strings as ui_str

    # Verify multimat_sheet.py itself passes UI string rules
    sheet_src = REPO / "ajslice" / "gui" / "multimat_sheet.py"
    strict_hits = [f"{ln}: {s}" for ln, s, _ in ui_str._strings(sheet_src) if ui_str.STRICT.search(s)]
    ours_hits = [f"{ln}: {s}" for ln, s, _ in ui_str._strings(sheet_src) if ui_str.OURS.search(s)]
    assert not strict_hits, strict_hits
    assert not ours_hits, ours_hits

    help_calls: list[str] = []
    fake_app = SimpleNamespace(
        model=SimpleNamespace(path=_stl("stack")),
        settings=None,
        dialogs=None,
        toast=lambda *_a, **_kw: None,
        open_help=lambda topic: help_calls.append(topic),
    )

    host = QWidget()
    host.resize(1100, 820)
    host.show()
    sheet = MultiMaterialSheet(host, app=fake_app)
    try:
        sheet.open_sheet()
        qapp.processEvents()
        assert sheet.isVisible()

        # Dark & light theme transitions
        S.apply(qapp, "dark")
        sheet.retheme("dark")
        S.apply(qapp, "light")
        sheet.retheme("light")

        # Model loaded from app.model
        assert Path(sheet.stl_edit.text()) == _stl("stack")
        assert sheet.height_preview_model.rowCount() >= 1

        # Live By-Height preview & invalid segment handling
        sheet.set_segments_text("300-LFP:20,300-NMC:top")
        assert sheet.height_preview_model.rowCount() == 2
        assert sheet.height_status_banner.property("status") == "ok"

        sheet.set_segments_text("300-LFP:99999")
        assert sheet.height_preview_model.rowCount() == 0
        assert sheet.height_status_banner.property("status") == "fail"

        # Valid By-Height async slice execution
        sheet.set_segments_text("300-LFP:20,300-NMC:top")
        sheet.name_edit.setText("GuiStack")
        sheet.start_slice()
        assert sheet.wait_idle(timeout_s=60.0)
        assert sheet._outcome is not None
        assert sheet.files_model.rowCount() == 4
        rs_text = sheet.runsheet_edit.toPlainText()
        assert "GuiStack_S1.lsp" in rs_text and "(ours)" not in rs_text
        assert sheet.export_folder_btn.isEnabled() and sheet.export_zip_btn.isEnabled()

        # Export Folder & ZIP from sheet
        exp_dir = tmp_path / "gui_out_h"
        sheet.export_folder(exp_dir)
        assert (exp_dir / "GuiStack_S1.lsp").is_file() and (exp_dir / "GuiStack_S2.lsp").is_file()
        exp_zip = tmp_path / "gui_out_h.zip"
        sheet.export_zip(exp_zip)
        assert exp_zip.is_file()
        with zipfile.ZipFile(exp_zip) as zf:
            assert {"GuiStack_S1.lsp", "GuiStack_S2.lsp", "GuiStack_multimat_runsheet.md"} <= set(zf.namelist())

        # Switch to By-Body with bar_posts.stl
        sheet.set_mode("body")
        assert sheet.current_mode() == "body"
        sheet.set_stl_path(_stl("bar_posts"))
        sheet.inspect_bodies()
        assert sheet.bodies_table.rowCount() == 3
        sheet.set_body_profile(1, "300-LFP")
        sheet.set_body_profile(2, "300-LFP")
        sheet.set_body_profile(3, "300-NMC")
        sheet.set_body_move(1, 0.0, 0.0)
        sheet.name_edit.setText("GuiBar")
        assert "--bodies" in sheet.cli_edit.text()

        sheet.start_slice()
        assert sheet.wait_idle(timeout_s=60.0)
        assert sheet._outcome is not None and sheet._outcome.mode == "body"
        assert "GuiBar_R1.lsp" in sheet.runsheet_edit.toPlainText()
        assert "(ours)" not in sheet.runsheet_edit.toPlainText()

        # Help button hook
        sheet.help_btn.click()
        assert help_calls == ["multi"]
    finally:
        sheet.close()
        host.close()


def test_gui_multimat_sheet_bare_host_and_cancel(qapp):
    from PySide6.QtWidgets import QWidget

    from ajslice.gui.multimat_sheet import MultiMaterialSheet

    host = QWidget()
    host.resize(960, 760)
    host.show()
    sheet = MultiMaterialSheet(host)
    try:
        sheet.open_sheet()
        qapp.processEvents()
        assert sheet.isVisible()
        sheet.set_stl_path(_stl("stack"))
        sheet.set_segments_text("300-LFP:20,300-NMC:top")
        sheet.start_slice()
        sheet.cancel_slice()
        sheet.wait_idle(timeout_s=30.0)
        assert not sheet._running
        assert sheet.run_btn.isEnabled() and not sheet.cancel_btn.isEnabled()
    finally:
        sheet.close()
        host.close()
